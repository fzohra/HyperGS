"""
HyperGS post-training compression (PTQ + entropy coding) for predicted
per-frame 2D Gaussian splatting parameters.

Provides exact, byte-accurate serialization of the predicted Gaussians
following the GaussianImage [Zhang et al. 2024] protocol. Concretely, per frame
we encode:

    xyz (pre-tanh, 2 ch)          -- FP16 raw
    scaling (pre-activation, 2 ch) -- per-channel uniform `n_bits`
                                       (PTQ min-max calib) + ANS coded
                                       indices via `constriction`
    rotation (post-sigmoid, 1 ch) -- per-channel uniform `n_bits`
                                       (PTQ calib) + ANS coded indices
    features_dc (post-sigmoid RGB, 3 ch)
                                  -- Residual-VQ (codebook_size=8,
                                       num_quantizers=2) fit at inference
                                       time + ANS coded indices
    opacity                       -- constant 1.0, not stored

The reported bpp counts the *actual* serialized payload bytes, including:
  - ANS payload                (`compressed.nbytes * 8`)
  - ANS frequency table        (`unique_counts.nbytes * 8`)
  - ANS symbol-value table     (`unique.nbytes * 8`)
  - Quantizer side info        (scale & beta in FP16, or VQ codebook FP16)
  - A small fixed-size header  (N, n_bits, etc.)

The hypernetwork weights are *not* counted in bpp -- they are the shared
codec analogous to a video codec's reference implementation, identical
to how GaussianImage does not include the rasterizer in its bpp.

Example
-------
    from utils.hyper2dgs_compression import (
        Hyper2DGSCodec, build_codec_from_name)

    codec = build_codec_from_name('gaussianimage')   # 6-bit, RVQ colors
    bitstream, info = codec.encode(params_per_frame)
    decoded = codec.decode(bitstream, info)
    # Use `decoded` directly with the rasterizer (already activated).

The Vecchia covariate evaluation driver lives in `eval_quant_vecchia.py`.
"""

from __future__ import annotations

import io
import math
import struct
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Heavy deps imported lazily so the module can be imported on a CPU node.
try:
    import constriction  # noqa: F401
    _HAS_CONSTRICTION = True
except ImportError:
    _HAS_CONSTRICTION = False

try:
    from vector_quantize_pytorch import ResidualVQ
    _HAS_VQ = True
except ImportError:
    _HAS_VQ = False


# ---------------------------------------------------------------------------
# Bit-accounting primitives
# ---------------------------------------------------------------------------

@dataclass
class AttrBits:
    """Per-attribute bit accounting."""
    payload: int = 0           # ANS-coded indices / FP16 floats
    freq_table: int = 0        # ANS frequency table
    symbol_table: int = 0      # ANS unique symbol values
    side_info: int = 0         # quantizer scale/beta or VQ codebook
    header: int = 0            # constant header (N, bits, etc.)

    @property
    def total(self) -> int:
        return (self.payload + self.freq_table + self.symbol_table
                + self.side_info + self.header)

    def merge(self, other: "AttrBits") -> "AttrBits":
        return AttrBits(
            payload=self.payload + other.payload,
            freq_table=self.freq_table + other.freq_table,
            symbol_table=self.symbol_table + other.symbol_table,
            side_info=self.side_info + other.side_info,
            header=self.header + other.header,
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            'payload_bits': self.payload,
            'freq_table_bits': self.freq_table,
            'symbol_table_bits': self.symbol_table,
            'side_info_bits': self.side_info,
            'header_bits': self.header,
            'total_bits': self.total,
        }


def _np_size_bits(arr: np.ndarray) -> int:
    return int(arr.size) * int(arr.itemsize) * 8


# ---------------------------------------------------------------------------
# ANS (Asymmetric Numeral Systems) coding via `constriction`
# ---------------------------------------------------------------------------
# This is identical in spirit to GaussianImage's
# `compress_matrix_flatten_categorical`, but exposed as a clean function pair
# so we can decode-then-render and assert round-trip correctness.

def _judge_int_dtype(min_value: int, max_value: int) -> np.dtype:
    if min_value >= 0:
        if max_value <= 255:
            return np.uint8
        if max_value <= 65535:
            return np.uint16
        return np.uint32
    if -128 <= min_value and max_value < 128:
        return np.int8
    if -32768 <= min_value and max_value < 32768:
        return np.int16
    return np.int32


def ans_encode_categorical(symbols: np.ndarray
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ANS-encode an integer symbol stream with empirical Categorical model.

    Returns (compressed, unique_counts, unique_values). Mirrors
    GaussianImage's `compress_matrix_flatten_categorical` byte-for-byte for
    non-degenerate inputs.

    Degenerate-input handling (added for the residual codec, which can
    produce all-zero / single-value streams when a clip has no motion):

      - Empty input: returns empty bitstream.
      - Single unique symbol: returns empty bitstream + the unique value
        in the symbol table. The decoder reconstructs by replicating
        `unique_values[0]` `num_symbols` times. We must NOT call
        `constriction.Categorical([1.0], ...)` -- that crashed in our
        QAT experiments with "non-normalizable probability distribution"
        on some constriction versions.
    """
    if not _HAS_CONSTRICTION:
        raise ImportError(
            'constriction is required for ANS entropy coding. '
            'Install with `pip install constriction`.')

    flat = np.asarray(symbols).flatten()

    # Empty stream: nothing to encode. Return zero-length payload + a
    # placeholder unique table so `measure_ans_bits` returns total=0.
    if flat.size == 0:
        return (np.zeros(0, dtype=np.uint32),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int8))

    unique, unique_inverse, unique_counts = np.unique(
        flat, return_inverse=True, return_counts=True)

    unique = unique.astype(_judge_int_dtype(int(unique.min()),
                                            int(unique.max())))

    # Tighten the freq-table dtype. `np.unique` returns int64 counts
    # by default, but counts are bounded by `flat.size` and are always
    # non-negative. uint16 (2 bytes) covers up to 65535 -- enough for any
    # plausible per-frame Gaussian count. uint32 covers >4B for the rare
    # corner case of huge per-frame symbol streams. This is a 4x byte
    # win for the entire codec (both anchor and residual flavours), so
    # all reported bpp numbers improve with no quality change.
    max_count = int(unique_counts.max()) if unique_counts.size else 0
    if max_count <= 65535:
        unique_counts = unique_counts.astype(np.uint16)
    elif max_count <= 4294967295:
        unique_counts = unique_counts.astype(np.uint32)
    # else leave as int64 (will only happen for streams with >4B symbols)

    # Single unique symbol: no entropy. Encode as zero-length stream;
    # the decoder reads `num_symbols` from the side info and replicates.
    if unique.size < 2:
        return (np.zeros(0, dtype=np.uint32), unique_counts, unique)

    message = unique_inverse.astype(np.int32)
    probs = unique_counts.astype(np.float64) / float(unique_counts.sum())

    # `perfect=True` reproduces GaussianImage exactly; the alternative
    # (`perfect=False`) is faster but gives a slightly different bitstream.
    model = constriction.stream.model.Categorical(probs, perfect=True)
    encoder = constriction.stream.stack.AnsCoder()
    encoder.encode_reverse(message, model)
    compressed = encoder.get_compressed()
    return compressed, unique_counts, unique


def ans_decode_categorical(compressed: np.ndarray,
                           unique_counts: np.ndarray,
                           unique_values: np.ndarray,
                           num_symbols: int) -> np.ndarray:
    """Inverse of `ans_encode_categorical`. Returns 1D array of symbols.

    Mirrors the same degenerate-input handling as the encoder: empty
    payload + 0/1 unique values reconstructs trivially without invoking
    constriction.
    """
    if num_symbols == 0:
        return np.zeros(0, dtype=unique_values.dtype if unique_values.size
                        else np.int8)
    if unique_values.size < 2 or compressed.size == 0:
        # Constant stream -- replicate the single unique value.
        if unique_values.size == 0:
            raise ValueError('ans_decode_categorical: empty unique_values '
                             f'but num_symbols={num_symbols}')
        return np.full(num_symbols, unique_values[0],
                       dtype=unique_values.dtype)
    if not _HAS_CONSTRICTION:
        raise ImportError('constriction is required for ANS entropy coding.')
    probs = unique_counts.astype(np.float64) / float(unique_counts.sum())
    model = constriction.stream.model.Categorical(probs, perfect=True)
    decoder = constriction.stream.stack.AnsCoder(compressed)
    decoded_idx = decoder.decode(model, num_symbols)
    return unique_values[decoded_idx]


def measure_ans_bits(compressed: np.ndarray, unique_counts: np.ndarray,
                     unique_values: np.ndarray) -> AttrBits:
    """Bit cost of an ANS-coded symbol stream INCLUDING all side info."""
    return AttrBits(
        payload=_np_size_bits(compressed),
        freq_table=_np_size_bits(unique_counts),
        symbol_table=_np_size_bits(unique_values),
    )


# ---------------------------------------------------------------------------
# Conditional ANS coding with a parameterized QuantizedGaussian model
# ---------------------------------------------------------------------------
# Unlike `ans_encode_categorical` (empirical marginal model + transmitted
# frequency/symbol tables), these functions code each symbol under its OWN
# Gaussian predictive distribution supplied by a learned context model.
# The distribution parameters are recomputed by the decoder from previously
# decoded data, so NO tables and NO side info are transmitted -- the payload
# is the only cost.

# Guard rails on the per-symbol std expressed in SYMBOL units. The lower
# bound prevents a miscalibrated (e.g. undertrained) context model from
# assigning astronomically expensive leaky-tail probabilities to symbols a
# few steps away from the predicted mean; the upper bound keeps the
# distribution well-formed for constriction.
_GAUSS_STD_SYM_MIN = 1e-2
_GAUSS_STD_SYM_MAX = 1e6


def ans_encode_gaussian(symbols: np.ndarray, means: np.ndarray,
                        stds: np.ndarray, qmax: int) -> np.ndarray:
    """ANS-encode `symbols` in [0, qmax] under per-symbol QuantizedGaussian
    models with the given means/stds (all 1D arrays, symbol units)."""
    if not _HAS_CONSTRICTION:
        raise ImportError(
            'constriction is required for ANS entropy coding. '
            'Install with `pip install constriction`.')
    if symbols.size == 0:
        return np.zeros(0, dtype=np.uint32)
    model = constriction.stream.model.QuantizedGaussian(0, int(qmax))
    encoder = constriction.stream.stack.AnsCoder()
    encoder.encode_reverse(
        symbols.astype(np.int32),
        model,
        means.astype(np.float64),
        np.clip(stds.astype(np.float64),
                _GAUSS_STD_SYM_MIN, _GAUSS_STD_SYM_MAX))
    return encoder.get_compressed()


def ans_decode_gaussian(compressed: np.ndarray, means: np.ndarray,
                        stds: np.ndarray, qmax: int) -> np.ndarray:
    """Inverse of `ans_encode_gaussian`."""
    if means.size == 0:
        return np.zeros(0, dtype=np.int32)
    if not _HAS_CONSTRICTION:
        raise ImportError('constriction is required for ANS entropy coding.')
    model = constriction.stream.model.QuantizedGaussian(0, int(qmax))
    decoder = constriction.stream.stack.AnsCoder(compressed)
    return decoder.decode(
        model,
        means.astype(np.float64),
        np.clip(stds.astype(np.float64),
                _GAUSS_STD_SYM_MIN, _GAUSS_STD_SYM_MAX))


# ---------------------------------------------------------------------------
# Per-attribute codecs
# ---------------------------------------------------------------------------

class FP16Codec:
    """Trivial FP16 storage. Used for `xyz` and as a fallback for everything.

    Codecs expose `is_post_activation` so `Hyper2DGSCodec` knows whether to
    apply the attribute's activation function after decode. FP16Codec stores
    *raw* (pre-activation) values, so decode must be followed by activation
    -- hence `False`.
    """

    is_post_activation = False

    def __init__(self):
        self.name = 'fp16'

    def encode(self, x: torch.Tensor) -> Tuple[Dict, AttrBits]:
        arr = x.detach().cpu().to(torch.float16).numpy()
        return ({'fp16': arr}, AttrBits(payload=_np_size_bits(arr),
                                        header=64))  # 2x int32 for shape

    def decode(self, payload: Dict, device='cuda') -> torch.Tensor:
        return torch.from_numpy(payload['fp16']).to(device).float()


class UniformScalarCodec:
    """Per-channel (or per-tensor) uniform `n_bits` quantizer with min-max
    PTQ calibration. Optionally entropy-codes the integer indices with ANS.

    Matches GaussianImage's `UniformQuantizer` semantics, except scale/beta
    are *calibrated at inference* from the data (PTQ) rather than learned.

    Codes live in [0, 2^n - 1] -- min-max calibration handles centering
    automatically, so a "signed" mode would just half-clip the data and
    isn't supported.

    Parameters
    ----------
    n_bits : int
        Number of bits per code in [1, 16].
    use_ans : bool, default True
        If True, entropy-code the codes with ANS (Categorical model fit at
        inference). If False, store codes RAW at exactly n_bits each --
        useful when the per-frame symbol count is small enough that ANS'
        frequency-table side info would dominate (typically n_bits >= 8).
        This is the FastNeRV-style accounting (their Eq. 2 + Huffman) but
        without the Huffman step.
    per_tensor : bool, default False
        If True, calibrate one (min, max) for the entire tensor (FastNeRV
        style). If False (default), one per channel of the last dim
        (GaussianImage style). For our small per-attribute tensors the
        difference is sub-0.001 bpp.
    signed : bool, deprecated
        Accepted for back-compat but ignored. The min-max calibrated
        codec is already optimal (it uses 2^n levels covering the actual
        data range whether or not the data is centered).
    """

    is_post_activation = False    # operates in pre-activation space

    def __init__(self, n_bits: int, signed: bool = False,
                 use_ans: bool = True, per_tensor: bool = False):
        assert 1 <= n_bits <= 16, 'n_bits must be in [1, 16]'
        if signed:
            warnings.warn(
                'UniformScalarCodec(signed=True) is deprecated and ignored: '
                'min-max calibration with non-negative codes already uses '
                '2^n levels over the actual data range.', DeprecationWarning)
        self.n_bits = n_bits
        self.signed = False
        self.use_ans = use_ans
        self.per_tensor = per_tensor
        self.qmin, self.qmax = 0, 2 ** n_bits - 1
        suffix = '' if use_ans else '_raw'
        scope = '_pt' if per_tensor else ''
        self.name = f'uniform_{n_bits}bit{suffix}{scope}'

    def _calibrate(self, x_np: np.ndarray):
        """Return per-channel (or per-tensor) (beta, scale) numpy arrays."""
        flat = x_np.reshape(-1, x_np.shape[-1])
        if self.per_tensor:
            beta_scalar = flat.min()
            scale_scalar = (flat.max() - beta_scalar) / max(self.qmax - self.qmin, 1)
            if scale_scalar == 0:
                scale_scalar = 1.0
            beta = np.full(flat.shape[-1], beta_scalar, dtype=np.float32)
            scale = np.full(flat.shape[-1], scale_scalar, dtype=np.float32)
        else:
            beta = flat.min(axis=0)
            scale = (flat.max(axis=0) - beta) / max(self.qmax - self.qmin, 1)
            scale = np.where(scale == 0, 1.0, scale)
        return beta, scale

    def encode(self, x: torch.Tensor) -> Tuple[Dict, AttrBits]:
        """x: (..., C) tensor on any device, any dtype."""
        x_np = x.detach().cpu().float().numpy()
        beta, scale = self._calibrate(x_np)
        flat = x_np.reshape(-1, x_np.shape[-1])
        codes = np.round((flat - beta) / scale).astype(np.int64)
        codes = np.clip(codes, self.qmin, self.qmax)

        # Side info: per-tensor stores 1 scale + 1 beta as fp16;
        # per-channel stores C of each. Plus a tiny header.
        side_info_bits = (
            (1 + 1) * 16 if self.per_tensor
            else (scale.size + beta.size) * 16
        )

        if self.use_ans:
            compressed, freq_table, symbol_table = ans_encode_categorical(codes)
            bits = measure_ans_bits(compressed, freq_table, symbol_table)
            bits.side_info = side_info_bits
            bits.header = 64
            payload = {
                'mode': 'ans',
                'compressed': compressed,
                'freq_table': freq_table,
                'symbol_table': symbol_table,
                'scale': scale.astype(np.float16),
                'beta': beta.astype(np.float16),
                'shape': tuple(x_np.shape),
                'n_bits': self.n_bits,
                'signed': self.signed,
            }
        else:
            # Raw: every code costs exactly n_bits, no entropy coding.
            bits = AttrBits(
                payload=int(codes.size) * self.n_bits,
                side_info=side_info_bits,
                header=64,
            )
            payload = {
                'mode': 'raw',
                'codes': codes.astype(np.int32),
                'scale': scale.astype(np.float16),
                'beta': beta.astype(np.float16),
                'shape': tuple(x_np.shape),
                'n_bits': self.n_bits,
                'signed': self.signed,
            }
        return payload, bits

    def decode(self, payload: Dict, device='cuda') -> torch.Tensor:
        if payload['mode'] == 'ans':
            codes = ans_decode_categorical(
                payload['compressed'], payload['freq_table'],
                payload['symbol_table'],
                num_symbols=int(np.prod(payload['shape'])))
        else:
            codes = payload['codes']
        codes = codes.reshape(payload['shape']).astype(np.float32)
        flat = codes.reshape(-1, payload['shape'][-1])
        scale = payload['scale'].astype(np.float32)
        beta = payload['beta'].astype(np.float32)
        x_rec = flat * scale + beta
        x_rec = x_rec.reshape(payload['shape'])
        return torch.from_numpy(x_rec).to(device)


class XYZUniformCodec:
    """xyz quantizer that operates in the [-1, 1] post-tanh activation space.

    Use this in place of FP16Codec to compress xyz at sub-fp16 precision
    with bounded error in the visually meaningful range. With n_bits=10
    the spatial precision is ~1/1024 of image width = sub-pixel for any
    image up to 1024x1024. With n_bits=8 it's exactly 1/256.

    The codec receives the *pre-tanh* xyz tensor (the convention used
    throughout `Hyper2DGSCodec`), tanh's it internally, then quantizes.
    `is_post_activation = True` so `Hyper2DGSCodec.decode` skips the
    redundant tanh that it applies for FP16Codec-stored xyz.
    """

    is_post_activation = True

    def __init__(self, n_bits: int = 10, use_ans: bool = True,
                 per_tensor: bool = False):
        self.n_bits = n_bits
        self.use_ans = use_ans
        self.per_tensor = per_tensor
        self.inner = UniformScalarCodec(
            n_bits=n_bits, use_ans=use_ans, per_tensor=per_tensor)
        suffix = ('_raw' if not use_ans else '') + ('_pt' if per_tensor else '')
        self.name = f'xyz_unif{n_bits}{suffix}'

    def encode(self, x: torch.Tensor) -> Tuple[Dict, AttrBits]:
        return self.inner.encode(torch.tanh(x))

    def decode(self, payload: Dict, device='cuda') -> torch.Tensor:
        return self.inner.decode(payload, device=device)


class ResidualVQColorCodec:
    """Residual-VQ over per-frame RGB triplets, fit at inference time.

    Matches GaussianImage_RS `features_dc_quantizer` config: codebook_size=8,
    num_quantizers=2, codebook_dim=3, vector_type='vector', kmeans_init=True.
    The RVQ is freshly fit *per-frame* by running a few k-means iterations
    over that frame's predicted colors -- standard PTQ for VQ.

    The bitstream stores: integer indices for each Gaussian and each VQ
    layer (optionally ANS-coded; otherwise raw at ceil(log2(K)) bits),
    plus the codebook itself in FP16.

    `use_ans=False` is the FastNeRV-style raw accounting -- useful as an
    ablation to show what entropy coding actually buys us.
    """

    is_post_activation = True       # operates in post-sigmoid [0, 1] space

    def __init__(self, codebook_size: int = 8, num_quantizers: int = 2,
                 kmeans_iters: int = 10, ema_iters: int = 50,
                 commitment_weight: float = 1.0, use_ans: bool = True):
        if not _HAS_VQ:
            raise ImportError(
                'vector_quantize_pytorch is required for VQ codec. '
                'Install with `pip install vector_quantize_pytorch`.')
        self.codebook_size = codebook_size
        self.num_quantizers = num_quantizers
        self.kmeans_iters = kmeans_iters
        self.use_ans = use_ans
        # After the initial k-means init we run `ema_iters` train-mode
        # forward passes to let the EMA codebook converge. The default
        # ResidualVQ uses EMA updates (decay=0.8) -- there are no
        # gradient-trained parameters, so an SGD loop would crash with
        # "empty parameter list". This matches the GaussianImage setup,
        # which never optimises the VQ with Adam either.
        self.ema_iters = ema_iters
        self.commitment_weight = commitment_weight
        suffix = '' if use_ans else '_raw'
        self.name = f'rvq_{codebook_size}x{num_quantizers}{suffix}'

    def _fit(self, x: torch.Tensor) -> ResidualVQ:
        device = x.device
        vq = ResidualVQ(
            dim=x.shape[-1],
            codebook_size=self.codebook_size,
            num_quantizers=self.num_quantizers,
            decay=0.8,
            commitment_weight=self.commitment_weight,
            kmeans_init=True,
            kmeans_iters=self.kmeans_iters,
        ).to(device)
        # k-means init runs on first forward pass; subsequent passes refine
        # the codebook via EMA updates. No Adam optimiser needed.
        x_in = x.unsqueeze(0)  # (1, N, 3) -- VQ expects batched
        vq.train()
        with torch.no_grad():
            for _ in range(max(1, self.ema_iters)):
                vq(x_in)
        return vq

    def encode(self, x: torch.Tensor) -> Tuple[Dict, AttrBits]:
        """x: (N, 3) RGB tensor in [0, 1] (post-sigmoid)."""
        assert x.dim() == 2 and x.shape[-1] == 3, f'expected (N, 3), got {x.shape}'
        x = x.detach().float()
        with torch.enable_grad():
            vq = self._fit(x)
        vq.eval()
        with torch.no_grad():
            x_in = x.unsqueeze(0)
            _, embed_indices, _ = vq(x_in)
            # embed_indices: (1, N, num_quantizers) int64
            indices_np = embed_indices.squeeze(0).cpu().numpy().astype(np.int64)
        # Codebook
        codebooks = []
        for layer in vq.layers:
            cb = layer._codebook.embed.detach().cpu().float().numpy()
            # cb has shape (1, codebook_size, dim) for the standard VQ layer.
            codebooks.append(cb.reshape(self.codebook_size, x.shape[-1]))
        codebook_arr = np.stack(codebooks, axis=0)             # (L, K, 3)
        codebook_bits = codebook_arr.size * 16                 # FP16 codebook

        if self.use_ans:
            compressed, freq_table, symbol_table = ans_encode_categorical(
                indices_np.flatten())
            bits = measure_ans_bits(compressed, freq_table, symbol_table)
            bits.side_info = codebook_bits
            bits.header = 64
            payload = {
                'mode': 'ans',
                'compressed': compressed,
                'freq_table': freq_table,
                'symbol_table': symbol_table,
                'codebook': codebook_arr.astype(np.float16),
                'shape': tuple(indices_np.shape),              # (N, L)
                'codebook_size': self.codebook_size,
                'num_quantizers': self.num_quantizers,
            }
        else:
            # Raw: every index costs ceil(log2(K)) bits.
            bits_per_idx = int(math.ceil(math.log2(max(self.codebook_size, 2))))
            bits = AttrBits(
                payload=int(indices_np.size) * bits_per_idx,
                side_info=codebook_bits,
                header=64,
            )
            payload = {
                'mode': 'raw',
                'indices': indices_np.astype(np.int32),
                'codebook': codebook_arr.astype(np.float16),
                'shape': tuple(indices_np.shape),
                'codebook_size': self.codebook_size,
                'num_quantizers': self.num_quantizers,
            }
        return payload, bits

    def decode(self, payload: Dict, device='cuda') -> torch.Tensor:
        if payload['mode'] == 'ans':
            flat = ans_decode_categorical(
                payload['compressed'], payload['freq_table'],
                payload['symbol_table'],
                num_symbols=int(np.prod(payload['shape'])))
        else:
            flat = payload['indices']
        idx = flat.reshape(payload['shape']).astype(np.int64)  # (N, L)
        codebook = payload['codebook'].astype(np.float32)       # (L, K, 3)
        # Sum codebook entries across layers (residual reconstruction).
        recon = np.zeros((idx.shape[0], codebook.shape[-1]), dtype=np.float32)
        for layer_idx in range(idx.shape[1]):
            recon += codebook[layer_idx, idx[:, layer_idx], :]
        return torch.from_numpy(recon).to(device)


# ---------------------------------------------------------------------------
# Top-level Hyper-2DGS codec (a frame = one set of Gaussians)
# ---------------------------------------------------------------------------

@dataclass
class Hyper2DGSCodec:
    """End-to-end PTQ codec for one video's predicted per-frame Gaussians.

    All encode/decode methods operate on a *single frame*'s parameter dict:
        params = {
            'xyz':         (N, 2),  pre-tanh, ℝ
            'scaling':     (N, 2),  pre-activation, ℝ
            'rotation':    (N, 1),  pre-sigmoid, ℝ      (we sigmoid before
                                                          quantizing)
            'features_dc': (N, 3),  pre-sigmoid, ℝ      (we sigmoid before
                                                          VQ, so the decoded
                                                          tensor is already
                                                          in [0, 1] RGB)
        }

    The decoded dict returned by `decode` is *post-activation* and ready to
    feed straight into the gsplat rasterizer (see `render_decoded` below).
    """

    xyz_codec: object
    scaling_codec: object
    rotation_codec: object
    color_codec: object
    name: str = 'custom'

    # ----- Encode -----
    def encode(self, params: Dict[str, torch.Tensor]
               ) -> Tuple[Dict, Dict[str, AttrBits]]:
        bytes_dict, bits_dict = {}, {}

        # xyz: pre-tanh raw values are passed in. If the codec quantizes
        # in post-tanh space (XYZUniformCodec), it will tanh internally;
        # otherwise FP16Codec stores the raw pre-tanh values.
        bytes_dict['xyz'], bits_dict['xyz'] = self.xyz_codec.encode(
            params['xyz'])

        # scaling: pre-activation, uniform PTQ
        bytes_dict['scaling'], bits_dict['scaling'] = self.scaling_codec.encode(
            params['scaling'])

        # rotation: post-sigmoid in [0, 2π], uniform PTQ
        rot_post = torch.sigmoid(params['rotation']) * 2 * math.pi
        bytes_dict['rotation'], bits_dict['rotation'] = (
            self.rotation_codec.encode(rot_post))

        # features_dc: post-sigmoid in [0, 1], VQ
        rgb_post = torch.sigmoid(params['features_dc'])
        bytes_dict['features_dc'], bits_dict['features_dc'] = (
            self.color_codec.encode(rgb_post))

        return bytes_dict, bits_dict

    # ----- Decode -----
    def decode(self, bytes_dict: Dict, device='cuda'
               ) -> Dict[str, torch.Tensor]:
        # xyz: skip tanh if the codec already operated in post-tanh space.
        xyz_decoded = self.xyz_codec.decode(bytes_dict['xyz'], device=device)
        if getattr(self.xyz_codec, 'is_post_activation', False):
            xyz_act = xyz_decoded
        else:
            xyz_act = torch.tanh(xyz_decoded)

        # scaling: |.| + 0.5 unless codec is already post-activation
        scaling_decoded = self.scaling_codec.decode(bytes_dict['scaling'],
                                                    device=device)
        if getattr(self.scaling_codec, 'is_post_activation', False):
            scaling_act = scaling_decoded
        else:
            scaling_act = torch.abs(scaling_decoded) + 0.5

        # rotation: already in [0, 2π] (encoder applied sigmoid * 2π)
        rotation_act = self.rotation_codec.decode(bytes_dict['rotation'],
                                                  device=device)

        # features_dc: already in [0, 1] (encoder applied sigmoid)
        features_act = self.color_codec.decode(bytes_dict['features_dc'],
                                               device=device)

        return {
            'xyz_act': xyz_act,                # (N, 2) in (-1, 1)
            'scaling_act': scaling_act,        # (N, 2) > 0
            'rotation_act': rotation_act,      # (N, 1) in [0, 2π]
            'features_act': features_act,      # (N, 3) in [0, 1]
        }


# ---------------------------------------------------------------------------
# Cross-frame residual codec
# ---------------------------------------------------------------------------
# Insight: Hyper-2DGS predicts a per-frame Gaussian set, but the *i-th*
# wtoken predicts the *i-th* Gaussian for every frame in the T-frame clip
# (see `Hypernet_gaussian.forward`: wtokens are repeated across B*T frames).
# So Gaussian #i has a natural temporal trajectory across the clip, and the
# frame-to-frame deltas of its post-activation parameters are small.
#
# This is a much stronger correspondence than TeCoNeRV's NeRV-weight residual
# (which treats the whole network as one anonymous tensor) -- we get a
# per-Gaussian P-frame structure essentially for free.
#
# Codec structure (one clip = T per-frame Gaussian sets):
#   t=0 (anchor / I-frame):  encode with the configured `anchor` codec
#                            (e.g. `gaussianimage`). Decode it to obtain the
#                            POST-activation reference.
#   t=1..T-1 (P-frames):     compute residual = post_act_t - reference_post,
#                            encode each attribute with a `UniformScalarCodec`
#                            (per-channel min-max + ANS) at `residual_n_bits`.
#                            Closed-loop: the encoder uses the *quantized*
#                            decoded reference, identical to what the decoder
#                            sees, so there is no encoder/decoder drift.
#
# Why post-activation deltas:
#   - xyz post-tanh lives in [-1, 1] (visually meaningful pixel space).
#     Pre-tanh deltas explode near tanh saturation (|x|>3) and quantize badly.
#   - scaling post-(|.|+0.5) is non-negative; deltas are well-behaved.
#   - rotation post-(sigmoid*2pi) is in [0, 2pi]; deltas are small for
#     consecutive frames of the same wtoken (sigmoid is smooth, no wrap).
#   - features_dc post-sigmoid is in [0, 1]; deltas dominated by lighting
#     changes (typically < 0.1).
#
# For RGB on residuals we use UniformScalarCodec instead of RVQ: a tiny
# residual range (often < 0.05) makes the 8-entry codebook overkill, and
# uniform quant gives a tighter rate-distortion point.

class ResidualHyper2DGSCodec:
    """Clip-level residual codec for Hyper-2DGS (P-frame style).

    The encode/decode interface is *clip-level* (a list of T per-frame param
    dicts), unlike `Hyper2DGSCodec` which is per-frame. The driver code in
    `encode_video` / `decode_video` dispatches on codec type so the rest of
    the eval pipeline doesn't need to know which one is in use.

    Parameters
    ----------
    anchor : Hyper2DGSCodec
        Full PTQ codec used for the I-frame (frame 0 of every clip). All
        existing presets (`gaussianimage`, `extreme`, etc.) are valid.
    residual_n_bits : Dict[str, int]
        Per-attribute uniform-quant bit depth for the P-frame residuals.
        Keys: 'xyz', 'scaling', 'rotation', 'features_dc'.
    use_ans : bool, default True
        ANS-encode the residual indices. ANS strictly dominates here because
        the residual distribution is very peaked (most Gaussians barely move
        between consecutive frames).
    per_tensor : bool, default False
        Per-tensor calibration of residual scales (FastNeRV style). Default
        per-channel is slightly better but uses 4 more bytes of side info.
    """

    def __init__(self, anchor: Hyper2DGSCodec,
                 residual_n_bits: Optional[Dict[str, int]] = None,
                 use_ans: bool = True, per_tensor: bool = False,
                 residual_codecs: Optional[Dict[str, object]] = None,
                 name: str = 'residual'):
        if residual_n_bits is None:
            residual_n_bits = {
                'xyz': 8, 'scaling': 6, 'rotation': 6, 'features_dc': 6,
            }
        self.anchor = anchor
        self.residual_n_bits = residual_n_bits
        if residual_codecs is not None:
            # Custom per-attribute residual codecs
            # -- must expose the same .encode/.decode contract as
            # UniformScalarCodec.
            assert set(residual_codecs) == {'xyz', 'scaling', 'rotation',
                                            'features_dc'}
            self.residual_codecs = residual_codecs
        else:
            self.residual_codecs = {
                k: UniformScalarCodec(n_bits=v, use_ans=use_ans,
                                      per_tensor=per_tensor)
                for k, v in residual_n_bits.items()
            }
        self.name = name
        # Marker so `encode_video` / `decode_video` dispatch correctly.
        self.is_clip_level = True

    @staticmethod
    def _activate(params_pre: Dict[str, torch.Tensor]
                  ) -> Dict[str, torch.Tensor]:
        """Apply the same activations as `Hyper2DGSCodec.decode` returns.

        Mirrors the activation contract of `Hyper2DGSCodec`:
            xyz_act     = tanh(xyz_pre)                         in (-1, 1)
            scaling_act = |scaling_pre| + 0.5                   > 0
            rotation_act= sigmoid(rotation_pre) * 2pi           in [0, 2pi]
            features_act= sigmoid(features_dc_pre)              in [0, 1]
        """
        return {
            'xyz':         torch.tanh(params_pre['xyz']),
            'scaling':     torch.abs(params_pre['scaling']) + 0.5,
            'rotation':    torch.sigmoid(params_pre['rotation']) * 2 * math.pi,
            'features_dc': torch.sigmoid(params_pre['features_dc']),
        }

    def encode_clip(self, params_per_frame: List[Dict[str, torch.Tensor]]
                    ) -> Tuple[List[Dict], Dict[str, AttrBits]]:
        """Encode a T-frame clip. Returns (bytes_per_frame, total_bits_per_attr).

        Frame 0 carries an `is_anchor=True` payload; frames 1..T-1 carry
        `is_anchor=False` and reference the previous decoded frame.
        """
        T = len(params_per_frame)
        bytes_per_frame: List[Dict] = []
        bits_total = {k: AttrBits() for k in
                      ('xyz', 'scaling', 'rotation', 'features_dc')}

        # ---- Frame 0: anchor (I-frame) ----
        anchor_bytes, anchor_bits = self.anchor.encode(params_per_frame[0])
        anchor_bytes['_is_anchor'] = True
        bytes_per_frame.append(anchor_bytes)
        for k, v in anchor_bits.items():
            bits_total[k] = bits_total[k].merge(v)

        # Skip the closed-loop reference construction when there are no
        # P-frames to encode (T=1 case is just the anchor).
        if T <= 1:
            return bytes_per_frame, bits_total

        # Decode anchor to obtain the closed-loop reference (post-activation).
        # This is what the decoder will reconstruct, so encoder and decoder
        # see identical reference state -- no drift.
        ref_post = self.anchor.decode(anchor_bytes,
                                      device=params_per_frame[0]['xyz'].device)
        # Re-key from `<attr>_act` to `<attr>` to match `_activate` keys.
        ref = {
            'xyz':         ref_post['xyz_act'],
            'scaling':     ref_post['scaling_act'],
            'rotation':    ref_post['rotation_act'],
            'features_dc': ref_post['features_act'],
        }

        # ---- Frames 1..T-1: P-frames (residuals) ----
        for t in range(1, T):
            cur_post = self._activate(params_per_frame[t])
            frame_bytes: Dict = {'_is_anchor': False}
            for k in ('xyz', 'scaling', 'rotation', 'features_dc'):
                residual = cur_post[k] - ref[k]
                payload, bits = self.residual_codecs[k].encode(residual)
                frame_bytes[k] = payload
                bits_total[k] = bits_total[k].merge(bits)

                # Closed-loop: dequantize the residual we just encoded and
                # update the reference. Encoder and decoder are now bit-exact
                # in agreement on what frame t looks like.
                residual_q = self.residual_codecs[k].decode(
                    payload, device=ref[k].device)
                ref[k] = ref[k] + residual_q
            bytes_per_frame.append(frame_bytes)

        return bytes_per_frame, bits_total

    def decode_clip(self, bytes_per_frame: List[Dict], device='cuda'
                    ) -> List[Dict[str, torch.Tensor]]:
        """Decode a T-frame clip. Returns list of post-activation dicts in the
        same format as `Hyper2DGSCodec.decode` (`<attr>_act` keys).
        """
        decoded: List[Dict[str, torch.Tensor]] = []
        # Anchor frame
        assert bytes_per_frame[0].get('_is_anchor', False), (
            'first clip frame must be an anchor (I-frame)')
        anchor_bytes = {k: v for k, v in bytes_per_frame[0].items()
                        if k != '_is_anchor'}
        anchor_post = self.anchor.decode(anchor_bytes, device=device)
        decoded.append(anchor_post)

        ref = {
            'xyz':         anchor_post['xyz_act'],
            'scaling':     anchor_post['scaling_act'],
            'rotation':    anchor_post['rotation_act'],
            'features_dc': anchor_post['features_act'],
        }

        for t in range(1, len(bytes_per_frame)):
            assert not bytes_per_frame[t].get('_is_anchor', False), (
                f'frame {t} should be a P-frame (residual), not anchor')
            new_ref: Dict[str, torch.Tensor] = {}
            for k in ('xyz', 'scaling', 'rotation', 'features_dc'):
                residual_q = self.residual_codecs[k].decode(
                    bytes_per_frame[t][k], device=device)
                new_ref[k] = ref[k] + residual_q
            decoded.append({
                'xyz_act':      new_ref['xyz'],
                'scaling_act':  new_ref['scaling'],
                'rotation_act': new_ref['rotation'],
                'features_act': new_ref['features_dc'],
            })
            ref = new_ref
        return decoded



# ---------------------------------------------------------------------------
# Preset factory (anchor + residual quantizers used with Vecchia coding)
# ---------------------------------------------------------------------------

def build_codec_from_name(name: str):
    """Build an anchor (`Hyper2DGSCodec`) or residual (`ResidualHyper2DGSCodec`)
    codec used as the quantizer for Vecchia covariate entropy coding.
    """
    name = name.lower()

    if name == 'fp16':
        return Hyper2DGSCodec(
            xyz_codec=FP16Codec(),
            scaling_codec=FP16Codec(),
            rotation_codec=FP16Codec(),
            color_codec=FP16Codec(),
            name='fp16',
        )

    if name == 'gaussianimage':
        return Hyper2DGSCodec(
            xyz_codec=FP16Codec(),
            scaling_codec=UniformScalarCodec(n_bits=6),
            rotation_codec=UniformScalarCodec(n_bits=6),
            color_codec=ResidualVQColorCodec(codebook_size=8, num_quantizers=2),
            name='gaussianimage',
        )

    if name == 'gaussianimage_8bit':
        return Hyper2DGSCodec(
            xyz_codec=FP16Codec(),
            scaling_codec=UniformScalarCodec(n_bits=8),
            rotation_codec=UniformScalarCodec(n_bits=8),
            color_codec=ResidualVQColorCodec(codebook_size=16, num_quantizers=2),
            name='gaussianimage_8bit',
        )

    if name == 'gaussianimage_4bit':
        return Hyper2DGSCodec(
            xyz_codec=FP16Codec(),
            scaling_codec=UniformScalarCodec(n_bits=4),
            rotation_codec=UniformScalarCodec(n_bits=4),
            color_codec=ResidualVQColorCodec(codebook_size=4, num_quantizers=2),
            name='gaussianimage_4bit',
        )

    if name == 'gaussianimage_xyz10':
        return Hyper2DGSCodec(
            xyz_codec=XYZUniformCodec(n_bits=10),
            scaling_codec=UniformScalarCodec(n_bits=6),
            rotation_codec=UniformScalarCodec(n_bits=6),
            color_codec=ResidualVQColorCodec(codebook_size=8, num_quantizers=2),
            name='gaussianimage_xyz10',
        )

    if name == 'extreme':
        return Hyper2DGSCodec(
            xyz_codec=XYZUniformCodec(n_bits=8),
            scaling_codec=UniformScalarCodec(n_bits=4),
            rotation_codec=UniformScalarCodec(n_bits=4),
            color_codec=ResidualVQColorCodec(codebook_size=4, num_quantizers=2),
            name='extreme',
        )

    if name == 'gaussianimage_residual':
        return ResidualHyper2DGSCodec(
            anchor=build_codec_from_name('gaussianimage'),
            residual_n_bits={'xyz': 8, 'scaling': 6, 'rotation': 6,
                             'features_dc': 6},
            name='gaussianimage_residual',
        )

    if name == 'gaussianimage_residual_8bit':
        return ResidualHyper2DGSCodec(
            anchor=build_codec_from_name('gaussianimage'),
            residual_n_bits={'xyz': 10, 'scaling': 8, 'rotation': 8,
                             'features_dc': 8},
            name='gaussianimage_residual_8bit',
        )

    if name == 'gaussianimage_residual_lite':
        return ResidualHyper2DGSCodec(
            anchor=build_codec_from_name('gaussianimage'),
            residual_n_bits={'xyz': 6, 'scaling': 4, 'rotation': 4,
                             'features_dc': 4},
            name='gaussianimage_residual_lite',
        )

    if name == 'gaussianimage_residual_ultra':
        return ResidualHyper2DGSCodec(
            anchor=build_codec_from_name('gaussianimage'),
            residual_n_bits={'xyz': 4, 'scaling': 2, 'rotation': 2,
                             'features_dc': 2},
            name='gaussianimage_residual_ultra',
        )

    if name == 'extreme_residual':
        return ResidualHyper2DGSCodec(
            anchor=build_codec_from_name('extreme'),
            residual_n_bits={'xyz': 6, 'scaling': 4, 'rotation': 4,
                             'features_dc': 4},
            name='extreme_residual',
        )

    if name == 'gaussianimage_xyz10_residual':
        return ResidualHyper2DGSCodec(
            anchor=build_codec_from_name('gaussianimage_xyz10'),
            residual_n_bits={'xyz': 8, 'scaling': 6, 'rotation': 6,
                             'features_dc': 6},
            name='gaussianimage_xyz10_residual',
        )

    raise ValueError(
        f'Unknown quantization preset: {name!r}. '
        'Valid: fp16, gaussianimage, gaussianimage_8bit, gaussianimage_4bit, '
        'gaussianimage_xyz10, extreme, gaussianimage_residual, '
        'gaussianimage_residual_8bit, gaussianimage_residual_lite, '
        'gaussianimage_residual_ultra, extreme_residual, '
        'gaussianimage_xyz10_residual')


# ---------------------------------------------------------------------------
# Helpers for the eval driver
# ---------------------------------------------------------------------------

def encode_video(codec,
                 params_per_frame: List[Dict[str, torch.Tensor]]
                 ) -> Tuple[List[Dict], Dict[str, AttrBits], int]:
    """Encode a video = list of T per-frame param dicts.

    Dispatches on codec type:
      - `Hyper2DGSCodec` (per-frame I-frame codec): each frame independently
        encoded.
      - `ResidualHyper2DGSCodec` (clip-level P-frame codec): the whole clip
        is encoded as anchor + residuals, exploiting the wtoken-induced
        per-Gaussian temporal correspondence. Bits-per-attribute are still
        summed across frames so the bpp accounting is identical from the
        caller's POV.
      - `ClipHyper2DGSCodec` (clip-level I-frame codec, May 2026): the
        whole clip is encoded with shared quantizer side info (one
        scale/beta + one RVQ codebook + one ANS frequency/symbol table
        per clip instead of T times).

    Returns:
        bytes_per_frame:  for per-frame codecs, list of length T of
                          per-attribute byte payloads. For clip-level
                          codecs the payload is opaque (a single dict
                          or a list -- depends on codec) and is passed
                          through to `decode_video` without inspection.
        bits_total:       per-attribute AttrBits, summed across frames
        total_bits:       int -- grand total, sum of all per-attribute bits
    """
    if getattr(codec, 'is_clip_level', False):
        # Clip-level (residual) codec.
        bytes_per_frame, bits_total = codec.encode_clip(params_per_frame)
        grand_total = sum(b.total for b in bits_total.values())
        return bytes_per_frame, bits_total, grand_total

    # Per-frame (I-frame only) codec.
    bytes_per_frame = []
    bits_total = {k: AttrBits() for k in
                  ('xyz', 'scaling', 'rotation', 'features_dc')}
    for params in params_per_frame:
        bytes_dict, bits_dict = codec.encode(params)
        bytes_per_frame.append(bytes_dict)
        for k, v in bits_dict.items():
            bits_total[k] = bits_total[k].merge(v)
    grand_total = sum(b.total for b in bits_total.values())
    return bytes_per_frame, bits_total, grand_total


def decode_video(codec, bytes_per_frame: List[Dict],
                 device='cuda') -> List[Dict[str, torch.Tensor]]:
    if getattr(codec, 'is_clip_level', False):
        return codec.decode_clip(bytes_per_frame, device=device)
    return [codec.decode(b, device=device) for b in bytes_per_frame]


def render_decoded(decoded: Dict[str, torch.Tensor], H: int, W: int,
                   block_h: int = 16, block_w: int = 16
                   ) -> torch.Tensor:
    """Render one frame from already-activated tensors via gsplat directly.

    `decoded` keys: xyz_act, scaling_act, rotation_act, features_act.
    Returns (1, 3, H, W) in [0, 1].
    """
    # Imported lazily because gsplat needs CUDA.
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', 'custom_gsplat', 'gsplat'))
    from gsplat import (project_gaussians_2d_scale_rot_batched,
                        rasterize_gaussians_sum_batched)

    xyz = decoded['xyz_act'].unsqueeze(0)              # (1, N, 2)
    scaling = decoded['scaling_act'].unsqueeze(0)       # (1, N, 2)
    rotation = decoded['rotation_act'].unsqueeze(0)     # (1, N, 1)
    features = decoded['features_act'].unsqueeze(0)     # (1, N, 3)
    B, N, _ = xyz.shape
    device = xyz.device

    tile_bounds = (
        (W + block_w - 1) // block_w,
        (H + block_h - 1) // block_h,
        1,
    )
    background = torch.ones(3, device=device)
    opacity = torch.ones(B, N, 1, device=device)

    xys, depths, radii, conics, num_tiles_hit = (
        project_gaussians_2d_scale_rot_batched(
            means2d=xyz, scales2d=scaling, rotation=rotation,
            img_height=H, img_width=W, tile_bounds=tile_bounds,
            clip_thresh=0.01,
        ))
    out_imgs = rasterize_gaussians_sum_batched(
        xys=xys, depths=depths, radii=radii, conics=conics,
        num_tiles_hit=num_tiles_hit, colors=features, opacity=opacity,
        img_height=H, img_width=W, BLOCK_H=block_h, BLOCK_W=block_w,
        background=background, return_alpha=False,
    )
    out_imgs = torch.clamp(out_imgs, 0, 1)
    out_imgs = out_imgs.permute(0, 3, 1, 2).contiguous()    # (1, 3, H, W)
    return out_imgs


# ---------------------------------------------------------------------------
# Round-trip self-test (used by the eval driver to sanity-check the codec)
# ---------------------------------------------------------------------------

@torch.no_grad()
def assert_roundtrip(codec,
                     params: Dict[str, torch.Tensor],
                     atol: float = 0.3,
                     verbose: bool = False) -> Dict[str, float]:
    """Encode + decode + compare to the post-activation reference.

    Returns max per-attribute absolute error after activation. Raises
    AssertionError if any error exceeds `atol`.

    For clip-level (residual) codecs, builds a synthetic 4-frame clip from
    the single `params` dict by adding small per-frame noise to exercise
    the residual code path.

    Note on tolerance: VQ on RGB with codebook_size=8 partitions the unit
    cube into 8 cells, so the worst-case per-channel error is ~0.15
    even for a perfectly-fit codebook. Default atol=0.3 catches genuinely
    broken codecs without flagging legitimate VQ quantization noise.
    """
    if getattr(codec, 'is_clip_level', False):
        # Build a synthetic 4-frame clip with a tiny smooth perturbation.
        # This is a sanity check, not a benchmark -- the perturbation
        # magnitude is chosen to be representative of frame-to-frame drift.
        T_test = 4
        torch.manual_seed(0)
        clip = []
        for t in range(T_test):
            scale = 0.02 * t  # smooth growing perturbation
            clip.append({
                k: v + scale * torch.randn_like(v)
                for k, v in params.items()
            })
        bytes_per_frame, _ = codec.encode_clip(clip)
        decoded_list = codec.decode_clip(bytes_per_frame,
                                         device=params['xyz'].device)
        # Compare last frame -- accumulated drift is worst there.
        last_pre = clip[-1]
        ref = {
            'xyz_act':      torch.tanh(last_pre['xyz']),
            'scaling_act':  torch.abs(last_pre['scaling']) + 0.5,
            'rotation_act': torch.sigmoid(last_pre['rotation']) * 2 * math.pi,
            'features_act': torch.sigmoid(last_pre['features_dc']),
        }
        decoded = decoded_list[-1]
    else:
        bytes_dict, _ = codec.encode(params)
        decoded = codec.decode(bytes_dict, device=params['xyz'].device)
        ref = {
            'xyz_act':      torch.tanh(params['xyz']),
            'scaling_act':  torch.abs(params['scaling']) + 0.5,
            'rotation_act': torch.sigmoid(params['rotation']) * 2 * math.pi,
            'features_act': torch.sigmoid(params['features_dc']),
        }

    errors = {}
    for k in ref:
        diff = (decoded[k] - ref[k]).abs().max().item()
        errors[k] = diff
        if verbose:
            print(f'  {k:14s}  max|err| = {diff:.4f}')
    bad = {k: e for k, e in errors.items() if e > atol}
    if bad:
        raise AssertionError(
            f'Round-trip exceeds tolerance {atol}: {bad}. '
            'This usually means the quantizer is mis-configured.')
    return errors
