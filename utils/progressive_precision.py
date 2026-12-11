"""
Progressive Precision Quantization (PPQ) for Gaussian parameter compression.

Gradually reduces the precision of predicted Gaussian parameters during training
using fake quantization with straight-through estimator (STE). The hypernetwork
learns to produce parameters robust to quantization noise at each precision level,
so the final parameters can be stored directly in low precision without quality loss.

Schedule: fp32 -> fp16 -> fp8 (E4M3) -> 4-bit uniform

Usage:
    In config YAML:
        progressive_precision:
          enabled: true
          fp16_start: 0.0
          fp8_start: 0.25
          fp4_start: 0.5
          target_precision: fp4
          per_channel: true
          transition_length: 0.05
"""

import torch
import torch.nn as nn


class _StraightThroughQuantize(torch.autograd.Function):
    """Quantize in forward, pass gradients straight through in backward."""

    @staticmethod
    def forward(ctx, x, x_quantized):
        return x_quantized

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def _ste(x, x_quantized):
    return _StraightThroughQuantize.apply(x, x_quantized)


# ---------------------------------------------------------------------------
# Fake quantization functions (simulate precision loss, keep fp32 tensors)
# ---------------------------------------------------------------------------

def fake_quantize_fp16(x):
    """Simulate fp16 rounding on an fp32 tensor."""
    return _ste(x, x.half().float())


def fake_quantize_fp8_e4m3(x):
    """Simulate FP8 E4M3FN precision.

    Tries native torch.float8_e4m3fn first (PyTorch >= 2.1).
    Falls back to a manual bit-level simulation otherwise.
    """
    if hasattr(torch, 'float8_e4m3fn'):
        try:
            return _ste(x, x.to(torch.float8_e4m3fn).float())
        except RuntimeError:
            pass
    return _simulate_fp8_e4m3(x)


def _simulate_fp8_e4m3(x):
    """Manual E4M3FN simulation: 1 sign + 4 exponent + 3 mantissa bits.

    Representable range: [-448, 448], smallest normal ~2^-6.
    Each binade contains 2^3 = 8 evenly spaced values.
    """
    sign = x.sign()
    abs_x = x.abs()

    max_val = 448.0
    min_normal = 2.0 ** -6

    abs_x = abs_x.clamp(max=max_val)

    # Quantise normals: 8 mantissa levels per power-of-two interval
    exponent = torch.floor(torch.log2(abs_x.clamp(min=min_normal)))
    mantissa_step = (2.0 ** exponent) / 8.0
    q = torch.round(abs_x / mantissa_step) * mantissa_step

    # Flush sub-normals to zero for simplicity
    q = torch.where(abs_x < min_normal, torch.zeros_like(q), q)
    return _ste(x, q * sign)


def fake_quantize_fp8_e5m2(x):
    """Simulate FP8 E5M2 precision (wider range, lower precision than E4M3).

    Tries native torch.float8_e5m2 first. Falls back to manual simulation.
    """
    if hasattr(torch, 'float8_e5m2'):
        try:
            return _ste(x, x.to(torch.float8_e5m2).float())
        except RuntimeError:
            pass
    return _simulate_fp8_e5m2(x)


def _simulate_fp8_e5m2(x):
    """Manual E5M2 simulation: 1 sign + 5 exponent + 2 mantissa bits.

    Representable range: [-57344, 57344], 4 mantissa levels per binade.
    """
    sign = x.sign()
    abs_x = x.abs()

    max_val = 57344.0
    min_normal = 2.0 ** -14

    abs_x = abs_x.clamp(max=max_val)

    exponent = torch.floor(torch.log2(abs_x.clamp(min=min_normal)))
    mantissa_step = (2.0 ** exponent) / 4.0  # 2^2 mantissa levels
    q = torch.round(abs_x / mantissa_step) * mantissa_step

    q = torch.where(abs_x < min_normal, torch.zeros_like(q), q)
    return _ste(x, q * sign)


def fake_quantize_int4(x, per_channel=True):
    """Simulate 4-bit uniform (min-max) quantization with 16 levels."""
    n_levels = 16

    if per_channel and x.shape[-1] > 1:
        # Per-last-dimension quantization (each Gaussian attribute independently)
        reduce_dims = list(range(x.ndim - 1))
        x_min = x.amin(dim=reduce_dims, keepdim=True)
        x_max = x.amax(dim=reduce_dims, keepdim=True)
    else:
        x_min = x.min()
        x_max = x.max()

    scale = (x_max - x_min) / (n_levels - 1)
    scale = scale.clamp(min=1e-8)

    x_normalized = (x - x_min) / scale
    x_rounded = torch.round(x_normalized).clamp(0, n_levels - 1)
    x_q = x_rounded * scale + x_min

    return _ste(x, x_q)


# ---------------------------------------------------------------------------
# Progressive Precision Quantizer
# ---------------------------------------------------------------------------

_PRECISIONS = ('fp32', 'fp16', 'fp8', 'fp4')
_BITS = {'fp32': 32, 'fp16': 16, 'fp8': 8, 'fp4': 4}


class ProgressivePrecisionQuantizer(nn.Module):
    """Applies progressively stricter fake quantization to Gaussian parameters.

    Training proceeds in phases (controlled by ``*_start`` fractions of total epochs):
        1. fp32 — full precision, no quantization noise
        2. fp16 — half-precision rounding
        3. fp8  — E4M3 (or E5M2) rounding
        4. fp4  — 4-bit uniform (min-max) quantization

    Transitions between phases are linearly blended over ``transition_length``
    fraction of training so quantization noise is introduced smoothly.
    """

    def __init__(self, cfg):
        super().__init__()
        self.enabled = cfg.get('enabled', False)
        if not self.enabled:
            return

        self.fp16_start = cfg.get('fp16_start', 0.0)
        self.fp8_start = cfg.get('fp8_start', 0.25)
        self.fp4_start = cfg.get('fp4_start', 0.5)

        self.target_precision = cfg.get('target_precision', 'fp4')
        assert self.target_precision in _PRECISIONS, (
            f"target_precision must be one of {_PRECISIONS}, got {self.target_precision}")

        self.per_channel = cfg.get('per_channel', True)
        self.fp8_format = cfg.get('fp8_format', 'e4m3')
        self.transition_length = cfg.get('transition_length', 0.05)

        self.current_precision = 'fp32'

    # ----- precision schedule ------------------------------------------------

    def _phase_boundaries(self):
        """Return (precision, start_fraction) pairs up to the target."""
        phases = [
            ('fp16', self.fp16_start),
            ('fp8', self.fp8_start),
            ('fp4', self.fp4_start),
        ]
        target_idx = _PRECISIONS.index(self.target_precision) - 1  # skip fp32
        return phases[:max(target_idx, 0) + 1]

    def get_precision_for_progress(self, progress):
        """Return ``(precision_name, blend_factor)`` for a given training progress in [0,1]."""
        if not self.enabled:
            return 'fp32', 1.0

        active = 'fp32'
        blend = 1.0

        for prec, start in self._phase_boundaries():
            if progress >= start:
                active = prec
                blend = min((progress - start) / max(self.transition_length, 1e-8), 1.0)

        return active, blend

    # ----- forward -----------------------------------------------------------

    def _quantize_tensor(self, x, precision):
        if precision == 'fp16':
            return fake_quantize_fp16(x)
        elif precision == 'fp8':
            if self.fp8_format == 'e5m2':
                return fake_quantize_fp8_e5m2(x)
            return fake_quantize_fp8_e4m3(x)
        elif precision == 'fp4':
            return fake_quantize_int4(x, per_channel=self.per_channel)
        return x

    def forward(self, params, progress):
        """Apply fake quantization to a dict of Gaussian parameter tensors.

        Args:
            params:   ``{name: Tensor}`` — predicted Gaussian parameters (fp32).
            progress: ``float`` in [0, 1] — current epoch / max_epoch.

        Returns:
            Quantized params dict (gradients flow via STE).
        """
        if not self.enabled:
            return params

        precision, blend = self.get_precision_for_progress(progress)
        self.current_precision = precision

        if precision == 'fp32':
            return params

        out = {}
        for name, tensor in params.items():
            q = self._quantize_tensor(tensor, precision)
            if blend < 1.0:
                q = tensor + blend * (q - tensor)
            out[name] = q

        return out

    # ----- disk compression --------------------------------------------------

    def compress_params(self, params):
        """Actually compress parameters for disk storage (no STE needed).

        Returns:
            compressed: dict of compressed tensors
            metadata:   dict of per-param decompression info
        """
        target = self.target_precision if self.enabled else 'fp32'
        compressed, metadata = {}, {}

        for name, tensor in params.items():
            t = tensor.detach().float()

            if target == 'fp16':
                compressed[name] = t.half()
                metadata[name] = {'dtype': 'fp16'}

            elif target == 'fp8':
                if hasattr(torch, 'float8_e4m3fn') and self.fp8_format == 'e4m3':
                    try:
                        compressed[name] = t.to(torch.float8_e4m3fn)
                        metadata[name] = {'dtype': 'fp8_e4m3fn'}
                        continue
                    except RuntimeError:
                        pass
                c, m = self._compress_symmetric_int8(t)
                compressed[name], metadata[name] = c, m

            elif target == 'fp4':
                c, m = self._compress_int4_packed(t)
                compressed[name], metadata[name] = c, m

            else:
                compressed[name] = t
                metadata[name] = {'dtype': 'fp32'}

        return compressed, metadata

    @staticmethod
    def _compress_symmetric_int8(tensor):
        """Per-channel symmetric quantization to int8 (fallback for fp8)."""
        flat = tensor.reshape(-1, tensor.shape[-1])
        abs_max = flat.abs().amax(dim=0).clamp(min=1e-8)
        scale = abs_max / 127.0

        bcast = [1] * (tensor.ndim - 1) + [-1]
        q = torch.round(tensor / scale.reshape(bcast)).clamp(-128, 127).to(torch.int8)
        return q, {'dtype': 'int8_symmetric', 'scale': scale.cpu()}

    @staticmethod
    def _compress_int4_packed(tensor):
        """Per-channel min-max 4-bit quantization, packed 2 values per byte."""
        flat = tensor.reshape(-1, tensor.shape[-1])
        t_min = flat.amin(dim=0)
        t_max = flat.amax(dim=0)
        scale = ((t_max - t_min) / 15.0).clamp(min=1e-8)

        bcast = [1] * (tensor.ndim - 1) + [-1]
        normed = (tensor - t_min.reshape(bcast)) / scale.reshape(bcast)
        q = torch.round(normed).clamp(0, 15).to(torch.uint8)

        flat_q = q.reshape(-1)
        if flat_q.numel() % 2 != 0:
            flat_q = torch.cat([flat_q, torch.zeros(1, dtype=torch.uint8, device=flat_q.device)])
        packed = (flat_q[0::2] << 4) | flat_q[1::2]

        return packed.cpu(), {
            'dtype': 'int4_packed',
            'scale': scale.cpu(),
            'zero_point': t_min.cpu(),
            'original_shape': list(tensor.shape),
            'numel': tensor.numel(),
        }

    @staticmethod
    def decompress_params(compressed, metadata):
        """Decompress stored parameters back to fp32 dict."""
        params = {}
        for name in compressed:
            data = compressed[name]
            meta = metadata[name]

            if meta['dtype'] in ('fp16', 'fp8_e4m3fn'):
                params[name] = data.float()

            elif meta['dtype'] == 'int8_symmetric':
                bcast = [1] * (data.ndim - 1) + [-1]
                params[name] = data.float() * meta['scale'].reshape(bcast)

            elif meta['dtype'] == 'int4_packed':
                high = (data >> 4) & 0x0F
                low = data & 0x0F
                unpacked = torch.stack([high, low], dim=-1).reshape(-1)[:meta['numel']]
                unpacked = unpacked.reshape(meta['original_shape']).float()
                bcast = [1] * (unpacked.ndim - 1) + [-1]
                params[name] = (
                    unpacked * meta['scale'].reshape(bcast) +
                    meta['zero_point'].reshape(bcast)
                )
            else:
                params[name] = data.float()

        return params

    # ----- logging helpers ---------------------------------------------------

    def get_storage_stats(self, params):
        """Compute expected storage size at the current target precision."""
        total_elements = sum(t.numel() for t in params.values())
        target = self.target_precision if self.enabled else 'fp32'
        bits = _BITS.get(target, 32)
        total_bits = total_elements * bits
        fp32_bits = total_elements * 32

        return {
            'precision': target,
            'total_elements': total_elements,
            'storage_bits': total_bits,
            'storage_mb': total_bits / (8 * 1024 * 1024),
            'fp32_mb': fp32_bits / (8 * 1024 * 1024),
            'compression_ratio': fp32_bits / max(total_bits, 1),
        }
