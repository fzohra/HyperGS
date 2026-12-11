"""
Vecchia-approximation entropy model for HyperGS P-frame residual coding.

Overview
--------
The `gaussianimage_residual` family quantizes every P-frame attribute residual
on a per-frame min-max uniform grid and entropy codes the integer symbols with
an empirical marginal Categorical ANS model. That model sees every Gaussian as
an i.i.d. draw from one histogram, so the rate is capped at the marginal entropy
of the symbol stream (plus the freq / symbol tables shipped per frame).

Vecchia's approximation (Vecchia 1988; Katzfuss & Guinness 2021) replaces an
intractable joint Gaussian density by an ordered product of small
conditionals

    p(y_1..y_N)  ~=  prod_i  p(y_i | y_{N(i)}),     N(i) subset of {j < i},

where N(i) holds the m nearest *already coded* points in space. For a
Gaussian process each factor is an exact Gaussian conditional (kriging
mean + conditional variance) computed from an m x m kernel matrix, so the
whole thing costs O(N m^3) instead of O(N^3). Entropy coding is the same
chain-rule factorization, and the bits wasted by ANY conditional model are
exactly KL(p_true || p_model) -- so a Vecchia GP is a principled, almost
parameter-free spatial context model:

  * the residual of Gaussian i at frame t is coded under
        N( trend_i + k_iN (K_NN + tau^2 I)^-1 z_N ,  s^2 + tau^2 - k_iN (.)^-1 k_Ni )
    where z are the detrended residuals of its m nearest neighbours that the
    decoder has already reconstructed, and trend_i = mu + rho * r_i^{t-1}
    (the same Gaussian's previous residual -- the temporal member of the
    conditioning set; the wtoken <-> Gaussian correspondence makes this a
    constant-velocity prior);
  * "nearest" is measured on the DECODED positions of frame t-1 (known to
    the decoder before anything of frame t is read), so all four attributes
    of frame t -- including the xyz residual itself -- use one shared
    neighbourhood structure;
  * the ordering is a maxmin (coarse-to-fine, farthest-point) ordering of the
    positions, split into `groups` blocks: points in block g condition only
    on blocks < g. That makes decoding `groups` batched ANS calls per
    (frame, attribute) instead of N sequential ones -- the "grouped Vecchia"
    trick, identical in spirit to checkerboard context models;
  * 7 kernel hyperparameters per channel (mu, rho, s, ell, tau, gamma,
    delta) are fitted per clip on the encoder by minimizing the exact
    discretized code length, rounded to fp16 and sent (7 x 16 bits per
    channel = ~900 bits per clip, i.e. ~0.002 bpp at 256^2 x 8 frames).
    gamma / delta add an optional local-variance term
    (gamma^2 * mean_N z^2 + delta^2 * prev^2) so the predictive std adapts to
    regions that are actually moving -- a light non-stationary extension.

What does NOT change relative to the baseline
--------------------------------------------
The quantizer. Residuals are quantized with the very same
`UniformScalarCodec` grids (per-channel min-max, fp16 scale/beta), and the
anchor frame is coded with the same anchor codec, so the reconstructed
Gaussians -- and therefore PSNR / SSIM -- are bit-identical to the baseline
preset. Only the entropy model differs. `VecchiaResidualCodec.last_stats`
also reports, for the SAME symbols, what the baseline Categorical coder
would have paid, so one pass yields both RD points.

Optionally (`anchor_vecchia=True`), anchor attributes that the anchor codec
stores as plain `UniformScalarCodec` symbols (scaling / rotation for the
`gaussianimage` family) are re-coded with a purely spatial Vecchia model
(neighbourhoods on the decoded anchor xyz, no temporal term). RVQ colour
indices are categorical and are left untouched.

This module deliberately does not build on `ContextHyper2DGSCodec` or the
Morton codecs -- it is a self-contained alternative; see
`eval_quant_vecchia.py` for the driver.

Covariate extension (`VecchiaConfig.covariates`)
------------------------------------------------
The K400 fits give rho ~= -0.44 for every attribute: consecutive residuals
ANTI-correlate, i.e. the per-frame hypernet output jitters around a slowly
varying value (for x_t = s + n_t, corr(dx_t, dx_{t-1}) = -1/2). An AR(1)
trend captures only part of that, and the four attributes / channels of one
Gaussian are coded as if independent. `covariates` adds, per channel, a set
of extra decoder-known regressors x_j with a mean coefficient beta_j and a
variance coefficient eps_j (theta grows from 7 to 7 + 2P columns):

    trend_i = mu + rho * prev_i + sum_j beta_j   * x_ij
    var_i  += sum_j eps_j^2 * x_ij^2

    prev2 / prev3 : the same channel's residual two / three P-frames back
    prevbar       : neighbour-mean of prev (spatially smoothed motion field)
    cross         : this frame's already-decoded residuals of the attributes
                    coded earlier in ATTRS order (xyz -> scaling -> rotation
                    -> features_dc), all channels of the same Gaussian
    channels      : this frame's lower channels of the same attribute (so
                    g | r and b | r,g for colour, y | x for position); the
                    decoder then runs one ANS call per (group, channel)

`covariates='none'` (default) is bit-for-bit the original model and
bitstream. Covariates are only used for P-frame residuals; the anchor path
is unchanged.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from utils.hyper2dgs_compression import (
    _GAUSS_STD_SYM_MAX,
    _GAUSS_STD_SYM_MIN,
    AttrBits,
    Hyper2DGSCodec,
    UniformScalarCodec,
    ans_decode_categorical,
    ans_encode_categorical,
    ans_encode_gaussian,
    measure_ans_bits,
)

ATTRS = ('xyz', 'scaling', 'rotation', 'features_dc')
ATTR_CHANNELS = {'xyz': 2, 'scaling': 2, 'rotation': 1, 'features_dc': 3}

THETA_NAMES = ('mu', 'rho', 'log_s', 'log_ell', 'log_tau',
               'log_gamma', 'log_delta')
N_THETA = len(THETA_NAMES)

# Probability floor used when estimating code length during the fit. The
# actual coder (constriction QuantizedGaussian, 24-bit precision) has leaky
# tails, so this is a conservative stand-in.
_MIN_PROB = 2.0 ** -24
_JITTER = 1e-6          # relative diagonal jitter on K_NN (x s^2)
_SQRT2 = math.sqrt(2.0)
_SQRT3 = math.sqrt(3.0)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class VecchiaConfig:
    m: int = 8                    # neighbours per point
    groups: int = 16              # coarse-to-fine blocks (decode calls/frame)
    ordering: str = 'maxmin'      # 'maxmin' (farthest point) | 'index'
    kernel: str = 'exp'           # 'exp' | 'matern32' | 'gauss'
    var_mode: str = 'local'       # 'gp' (stationary) | 'local' (+gamma,delta)
    fit_steps: int = 150          # Adam steps for the per-clip theta fit
    fit_lr: float = 0.05
    anchor_vecchia: bool = True   # also Vecchia-code anchor uniform attrs
    use_temporal: bool = True     # include rho * prev residual in the trend
    covariates: str = 'none'      # 'none' | 'temporal' | 'full' | comma list

    def describe(self) -> str:
        return (f'm={self.m} groups={self.groups} ordering={self.ordering} '
                f'kernel={self.kernel} var={self.var_mode} '
                f'fit_steps={self.fit_steps} anchor_vecchia={self.anchor_vecchia} '
                f'temporal={self.use_temporal} covariates={self.covariates}')

    @property
    def cov_kinds(self) -> Tuple[str, ...]:
        return parse_covariates(self.covariates)


# ---------------------------------------------------------------------------
# Covariates (extra decoder-known regressors, see module docstring)
# ---------------------------------------------------------------------------

COV_KINDS = ('prev2', 'prev3', 'prevbar', 'cross', 'channels')
COV_PRESETS = {
    'none': (),
    'temporal': ('prev2', 'prev3', 'prevbar'),
    'full': COV_KINDS,
}


def parse_covariates(spec: Optional[str]) -> Tuple[str, ...]:
    spec = (spec or 'none').strip()
    if spec in COV_PRESETS:
        return tuple(COV_PRESETS[spec])
    kinds = tuple(k.strip() for k in spec.split(',') if k.strip())
    for k in kinds:
        if k not in COV_KINDS:
            raise ValueError(f'unknown covariate {k!r}; valid: {COV_KINDS} '
                             f'or presets {sorted(COV_PRESETS)}')
    return kinds


def covariate_slots(attr: str, kinds: Tuple[str, ...]) -> List[Tuple[str, int]]:
    """Fixed per-attribute layout of the P covariate columns: (kind, index).
    Deterministic from (attr, kinds) so encoder and decoder agree."""
    slots: List[Tuple[str, int]] = []
    for k in ('prev2', 'prev3', 'prevbar'):
        if k in kinds:
            slots.append((k, 0))
    if 'cross' in kinds:
        for a in ATTRS:
            if a == attr:
                break
            slots += [(a, j) for j in range(ATTR_CHANNELS[a])]
    if 'channels' in kinds:
        slots += [('chan', j) for j in range(ATTR_CHANNELS[attr] - 1)]
    return slots


def slot_names(attr: str, kinds: Tuple[str, ...]) -> List[str]:
    return [k if k in ('prev2', 'prev3', 'prevbar') else f'{k}{j}'
            for k, j in covariate_slots(attr, kinds)]


def has_channel_slots(slots: List[Tuple[str, int]]) -> bool:
    return any(k == 'chan' for k, _ in slots)


def build_covariates(slots: List[Tuple[str, int]], C: int, N: int,
                     nb: 'Neighbourhood', temporal: Dict[str, torch.Tensor],
                     cross: Dict[str, torch.Tensor],
                     chan: Optional[torch.Tensor], device
                     ) -> Optional[torch.Tensor]:
    """(C, N, P) f64 covariate tensor, or None when P == 0.

    temporal : {'prev', 'prev2', 'prev3'} -> (C, N) f64 (missing -> zeros)
    cross    : attr -> (C_a, N) f64 residuals already decoded this frame
    chan     : (C, N) f64 same-attribute residuals; row c of the output only
               reads channels < c, so not-yet-decoded channels may hold 0.
    """
    P = len(slots)
    if P == 0:
        return None
    cov = torch.zeros(C, N, P, dtype=torch.float64, device=device)
    for p, (kind, j) in enumerate(slots):
        if kind in ('prev2', 'prev3'):
            v = temporal.get(kind)
            if v is not None:
                cov[:, :, p] = v
        elif kind == 'prevbar':
            v = temporal.get('prev')
            if v is not None:
                vm = nb.valid.to(torch.float64)                   # (N, m)
                nv = vm.sum(-1).clamp(min=1.0)                    # (N,)
                cov[:, :, p] = (v[:, nb.idx] * vm).sum(-1) / nv
        elif kind == 'chan':
            if chan is not None and j + 1 < C:
                cov[j + 1:, :, p] = chan[j].unsqueeze(0)          # rows c > j
        else:                                                     # cross attr
            v = cross.get(kind)
            if v is not None:
                cov[:, :, p] = v[j].unsqueeze(0)
    return cov


def n_theta_cols(P: int) -> int:
    return N_THETA + 2 * P


def trend_of(theta: torch.Tensor, prev: torch.Tensor,
             cov: Optional[torch.Tensor]) -> torch.Tensor:
    """mu + rho * prev (+ beta . cov). Same float64 ops as the original model
    when cov is None."""
    C = theta.shape[0]
    tr = theta[:, 0].view(C, 1) + theta[:, 1].view(C, 1) * prev
    if cov is not None and theta.shape[1] > N_THETA:
        P = cov.shape[-1]
        beta = theta[:, N_THETA:N_THETA + P]
        tr = tr + (cov * beta.view(C, 1, P)).sum(-1)
    return tr


def extra_var_of(theta: torch.Tensor, cov: Optional[torch.Tensor]
                 ) -> Optional[torch.Tensor]:
    if cov is None or theta.shape[1] <= N_THETA:
        return None
    C = theta.shape[0]
    P = cov.shape[-1]
    eps2 = torch.exp(2.0 * theta[:, N_THETA + P:N_THETA + 2 * P])
    return (cov * cov * eps2.view(C, 1, P)).sum(-1)


# ---------------------------------------------------------------------------
# Quantizer (bit-exact replica of the baseline residual quantizer)
# ---------------------------------------------------------------------------

def uniform_quantize(x: torch.Tensor, n_bits: int
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """Quantize (N, C) `x` exactly like `UniformScalarCodec(n_bits)` does.

    Returns (codes int32 (N, C), scale fp16 (C,), beta fp16 (C,), deq (N, C)
    float32 tensor on x.device). `deq` is what the baseline decoder would
    reconstruct, so the closed loop is identical to `ResidualHyper2DGSCodec`.
    """
    q = UniformScalarCodec(n_bits=n_bits, use_ans=False)
    payload, _ = q.encode(x)
    deq = q.decode(payload, device=x.device)
    codes = payload['codes'].reshape(payload['shape']).astype(np.int32)
    return codes, payload['scale'], payload['beta'], deq


def _dequantize_np(codes: np.ndarray, scale16: np.ndarray, beta16: np.ndarray
                   ) -> np.ndarray:
    """Same float32 arithmetic as `UniformScalarCodec.decode`."""
    return (codes.astype(np.float32) * scale16.astype(np.float32)
            + beta16.astype(np.float32))


def baseline_categorical_bits(codes: np.ndarray) -> AttrBits:
    """What `UniformScalarCodec(use_ans=True)` charges for these symbols."""
    compressed, freq, sym = ans_encode_categorical(codes.astype(np.int64))
    bits = measure_ans_bits(compressed, freq, sym)
    bits.side_info = 2 * codes.shape[-1] * 16     # fp16 scale + beta / channel
    bits.header = 64
    return bits


# ---------------------------------------------------------------------------
# Ordering + neighbourhood structure
# ---------------------------------------------------------------------------

def maxmin_order(x: np.ndarray) -> np.ndarray:
    """Farthest-point (maxmin) ordering of (N, D) points. Deterministic.

    perm[k] is the index of the k-th point in the ordering. The first point
    is the one farthest from the centroid; each next point maximizes its
    minimum distance to all previously chosen points. Coarse-to-fine, which
    Vecchia analyses (Guinness 2018) show beats coordinate / space-filling
    curve orderings for the same m.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    perm = np.empty(n, dtype=np.int64)
    d0 = ((x - x.mean(axis=0)) ** 2).sum(axis=1)
    cur = int(np.argmax(d0))
    perm[0] = cur
    mind = ((x - x[cur]) ** 2).sum(axis=1)
    mind[cur] = -1.0
    for k in range(1, n):
        cur = int(np.argmax(mind))
        perm[k] = cur
        dn = ((x - x[cur]) ** 2).sum(axis=1)
        np.minimum(mind, dn, out=mind)
        mind[cur] = -1.0
    return perm


@dataclass
class Neighbourhood:
    idx: torch.Tensor            # (N, m) long   neighbour indices (0 if invalid)
    valid: torch.Tensor          # (N, m) bool
    d: torch.Tensor              # (N, m) f64    distance point -> neighbour
    dnn: torch.Tensor            # (N, m, m) f64 distances among neighbours
    group: torch.Tensor          # (N,) long     block id
    group_idx: List[torch.Tensor] = field(default_factory=list)

    @property
    def n_groups(self) -> int:
        return len(self.group_idx)


def build_neighbourhood(x: torch.Tensor, m: int, n_groups: int,
                        ordering: str) -> Neighbourhood:
    """Conditioning sets for all points given their (N, 2) locations.

    Depends ONLY on `x`, which the decoder has before reading the frame, so
    encoder and decoder build identical structures.
    """
    xd = x.detach().to(torch.float64)
    n = xd.shape[0]
    device = xd.device
    n_groups = max(1, min(n_groups, n))
    m_eff = max(1, min(m, n - 1))

    if ordering == 'maxmin':
        perm = maxmin_order(xd.cpu().numpy())
        rank_np = np.empty(n, dtype=np.int64)
        rank_np[perm] = np.arange(n)
        rank = torch.from_numpy(rank_np).to(device)
    elif ordering == 'index':
        rank = torch.arange(n, device=device)
    else:
        raise ValueError(f'unknown ordering {ordering!r}')
    group = (rank * n_groups) // n

    dist = torch.cdist(xd, xd)                                   # (N, N)
    allowed = group.unsqueeze(0) < group.unsqueeze(1)            # j earlier
    dist = dist.masked_fill(~allowed, float('inf'))
    d, idx = torch.topk(dist, m_eff, dim=1, largest=False)       # (N, m)
    valid = torch.isfinite(d)
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    d = torch.where(valid, d, torch.zeros_like(d))
    xn = xd[idx]                                                 # (N, m, 2)
    dnn = torch.cdist(xn, xn)                                    # (N, m, m)
    group_idx = [torch.nonzero(group == g, as_tuple=False).squeeze(1)
                 for g in range(n_groups)]
    return Neighbourhood(idx=idx, valid=valid, d=d, dnn=dnn, group=group,
                         group_idx=group_idx)


# ---------------------------------------------------------------------------
# Kernel + Vecchia conditionals
# ---------------------------------------------------------------------------

def _kernel(d: torch.Tensor, log_s: torch.Tensor, log_ell: torch.Tensor,
            kind: str) -> torch.Tensor:
    s2 = torch.exp(2.0 * log_s)
    r = d / torch.exp(log_ell)
    if kind == 'exp':
        return s2 * torch.exp(-r)
    if kind == 'gauss':
        return s2 * torch.exp(-0.5 * r * r)
    if kind == 'matern32':
        return s2 * (1.0 + _SQRT3 * r) * torch.exp(-_SQRT3 * r)
    raise ValueError(f'unknown kernel {kind!r}')


def _kriging_parts(theta: torch.Tensor, z: torch.Tensor, nb: Neighbourhood,
                   sel: Optional[torch.Tensor], cfg: VecchiaConfig
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Covariate-independent part of the Vecchia conditional for `sel`:
    (kriging correction (C, n), base variance (C, n)) where the base
    variance is the GP conditional variance floored at the nugget, plus the
    gamma^2 * local-energy term in 'local' mode."""
    C = theta.shape[0]
    if sel is None:
        idx, valid, d, dnn = nb.idx, nb.valid, nb.d, nb.dnn
    else:
        idx, valid, d, dnn = nb.idx[sel], nb.valid[sel], nb.d[sel], nb.dnn[sel]
    m = idx.shape[1]

    log_s = theta[:, 2].view(C, 1, 1)
    log_ell = theta[:, 3].view(C, 1, 1)
    tau2 = torch.exp(2.0 * theta[:, 4]).view(C, 1, 1)
    s2 = torch.exp(2.0 * theta[:, 2]).view(C, 1, 1)

    k_in = _kernel(d.unsqueeze(0), log_s, log_ell, cfg.kernel)   # (C, n, m)
    k_nn = _kernel(dnn.unsqueeze(0), log_s.unsqueeze(-1),
                   log_ell.unsqueeze(-1), cfg.kernel)            # (C, n, m, m)
    eye = torch.eye(m, dtype=k_nn.dtype, device=k_nn.device)
    k_nn = k_nn + ((tau2 + _JITTER * s2).unsqueeze(-1)) * eye

    vm = valid.unsqueeze(0)                                      # (1, n, m)
    vmm = (valid.unsqueeze(-1) & valid.unsqueeze(-2)).unsqueeze(0)
    k_in = k_in * vm
    k_nn = torch.where(vmm, k_nn, eye)                           # invalid -> I

    w = torch.linalg.solve(k_nn, k_in.unsqueeze(-1)).squeeze(-1)  # (C, n, m)
    zn = z[:, idx] * vm                                          # (C, n, m)
    krig = (w * zn).sum(-1)

    var_gp = (s2 + tau2).view(C, 1) - (w * k_in).sum(-1)
    var = torch.maximum(var_gp, tau2.view(C, 1))                 # >= nugget
    if cfg.var_mode == 'local':
        gamma2 = torch.exp(2.0 * theta[:, 5]).view(C, 1)
        n_valid = valid.sum(-1).clamp(min=1).to(z.dtype).unsqueeze(0)
        local = (zn * zn).sum(-1) / n_valid
        var = var + gamma2 * local
    return krig, var


def _finish_moments(theta: torch.Tensor, krig: torch.Tensor,
                    var_base: torch.Tensor, prev_s: torch.Tensor,
                    cov_s: Optional[torch.Tensor], cfg: VecchiaConfig
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Add the trend and the covariate-dependent variance terms."""
    C = theta.shape[0]
    trend = trend_of(theta, prev_s, cov_s)                       # (C, n)
    mean = trend + krig
    var = var_base
    if cfg.var_mode == 'local':
        delta2 = torch.exp(2.0 * theta[:, 6]).view(C, 1)
        var = var + delta2 * prev_s * prev_s
    ev = extra_var_of(theta, cov_s)
    if ev is not None:
        var = var + ev
    return mean, torch.sqrt(var), trend


def conditional_moments(theta: torch.Tensor, z: torch.Tensor,
                        prev: torch.Tensor, nb: Neighbourhood,
                        sel: Optional[torch.Tensor], cfg: VecchiaConfig,
                        cov: Optional[torch.Tensor] = None
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vecchia predictive mean / std for the points in `sel`.

    theta : (C, 7 + 2P) f64      per-channel hyperparameters
    z     : (C, N) f64           detrended values; only entries belonging to
                                 earlier groups than `sel` are ever read
    prev  : (C, N) f64           temporal covariate (0 if none)
    sel   : (n,) long or None    points to evaluate (None = all)
    cov   : (C, N, P) f64 or None  extra covariates (see build_covariates)

    Returns (mean (C, n), std (C, n), trend (C, n)) in VALUE units.
    """
    if sel is None:
        prev_s, cov_s = prev, cov
    else:
        prev_s = prev[:, sel]
        cov_s = None if cov is None else cov[:, sel]
    krig, var_base = _kriging_parts(theta, z, nb, sel, cfg)
    return _finish_moments(theta, krig, var_base, prev_s, cov_s, cfg)


def to_symbol_units(mean: torch.Tensor, std: torch.Tensor,
                    scale16, beta16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Value-unit moments -> symbol-unit moments for the per-channel grid.

    `scale16` / `beta16` are either fp16 numpy arrays of shape (C,) or f64
    tensors broadcastable to `mean` (used by the stacked multi-frame fit)."""
    device = mean.device
    if isinstance(scale16, np.ndarray):
        scale = torch.from_numpy(scale16.astype(np.float64)).to(device).view(-1, 1)
        beta = torch.from_numpy(beta16.astype(np.float64)).to(device).view(-1, 1)
    else:
        scale, beta = scale16, beta16
    mean_sym = (mean - beta) / scale
    std_sym = torch.clamp(std / scale, _GAUSS_STD_SYM_MIN, _GAUSS_STD_SYM_MAX)
    return mean_sym, std_sym


def discretized_bits(codes: torch.Tensor, mean_sym: torch.Tensor,
                     std_sym: torch.Tensor) -> torch.Tensor:
    """-log2 P(code) under a Gaussian integrated over [code-.5, code+.5]."""
    q = codes.to(mean_sym.dtype)
    up = 0.5 * (1.0 + torch.erf((q + 0.5 - mean_sym) / (std_sym * _SQRT2)))
    lo = 0.5 * (1.0 + torch.erf((q - 0.5 - mean_sym) / (std_sym * _SQRT2)))
    p = torch.clamp(up - lo, min=_MIN_PROB)
    return -torch.log2(p)


# ---------------------------------------------------------------------------
# Per-clip hyperparameter fit
# ---------------------------------------------------------------------------

@dataclass
class FrameSymbols:
    """Everything the entropy model needs about one (frame, attribute)."""
    codes: torch.Tensor          # (C, N) long   quantized symbols
    values: torch.Tensor         # (C, N) f64    dequantized values
    prev: torch.Tensor           # (C, N) f64    temporal covariate
    scale16: np.ndarray          # (C,) fp16
    beta16: np.ndarray           # (C,) fp16
    n_bits: int
    nb: Neighbourhood
    cov: Optional[torch.Tensor] = None   # (C, N, P) f64 covariates or None


def init_theta(frames: List[FrameSymbols], cfg: VecchiaConfig,
               has_temporal: bool) -> torch.Tensor:
    vals = torch.cat([f.values for f in frames], dim=1)           # (C, sum N)
    C = vals.shape[0]
    mu = vals.mean(dim=1)
    std = vals.std(dim=1).clamp(min=1e-6)
    P = 0 if frames[0].cov is None else frames[0].cov.shape[-1]
    theta = torch.zeros(C, n_theta_cols(P), dtype=torch.float64,
                        device=vals.device)
    theta[:, 0] = mu
    theta[:, 1] = 0.5 if (has_temporal and cfg.use_temporal) else 0.0
    theta[:, 2] = torch.log(std)
    theta[:, 3] = math.log(0.15)          # ~7% of the [-1,1] canvas
    theta[:, 4] = torch.log(0.5 * std)
    theta[:, 5] = math.log(0.5)
    theta[:, 6] = math.log(0.5)
    if P > 0:
        # beta = 0; eps such that eps * rms(x_j) ~= 0.3 * std (a visible but
        # not dominant variance contribution, so the fit has gradient)
        cov = torch.cat([f.cov for f in frames], dim=1)           # (C, sum N, P)
        rms = torch.sqrt((cov * cov).mean(dim=1)).clamp(min=1e-9)  # (C, P)
        theta[:, N_THETA + P:] = torch.log(0.3 * std.view(C, 1) / rms)
    return theta


def theta_bits_for_frame(theta: torch.Tensor, f: FrameSymbols,
                         cfg: VecchiaConfig, sel: Optional[torch.Tensor] = None
                         ) -> torch.Tensor:
    z = f.values - trend_of(theta, f.prev, f.cov)
    mean, std, _ = conditional_moments(theta, z, f.prev, f.nb, sel, cfg, f.cov)
    mean_sym, std_sym = to_symbol_units(mean, std, f.scale16, f.beta16)
    codes = f.codes if sel is None else f.codes[:, sel]
    return discretized_bits(codes, mean_sym, std_sym)


class _StackedFrames:
    """All P-frames of one attribute concatenated along the point axis so a
    fit step is ONE batched evaluation instead of one per frame. Neighbour
    indices are offset into the concatenated array; per-frame grids become
    per-point scale/beta columns."""

    def __init__(self, frames: List[FrameSymbols]):
        device = frames[0].codes.device
        off, idx, valid, d, dnn, scale, beta = 0, [], [], [], [], [], []
        for f in frames:
            n = f.codes.shape[1]
            idx.append(f.nb.idx + off)
            valid.append(f.nb.valid)
            d.append(f.nb.d)
            dnn.append(f.nb.dnn)
            s = torch.from_numpy(f.scale16.astype(np.float64)).to(device)
            b = torch.from_numpy(f.beta16.astype(np.float64)).to(device)
            scale.append(s.view(-1, 1).expand(-1, n))
            beta.append(b.view(-1, 1).expand(-1, n))
            off += n
        self.codes = torch.cat([f.codes for f in frames], dim=1)
        self.values = torch.cat([f.values for f in frames], dim=1)
        self.prev = torch.cat([f.prev for f in frames], dim=1)
        self.cov = None if frames[0].cov is None \
            else torch.cat([f.cov for f in frames], dim=1)
        self.scale = torch.cat(scale, dim=1)
        self.beta = torch.cat(beta, dim=1)
        self.nb = Neighbourhood(idx=torch.cat(idx), valid=torch.cat(valid),
                                d=torch.cat(d), dnn=torch.cat(dnn),
                                group=None, group_idx=[])

    def bits(self, theta: torch.Tensor, cfg: VecchiaConfig) -> torch.Tensor:
        z = self.values - trend_of(theta, self.prev, self.cov)
        mean, std, _ = conditional_moments(theta, z, self.prev, self.nb,
                                           None, cfg, self.cov)
        mean_sym, std_sym = to_symbol_units(mean, std, self.scale, self.beta)
        return discretized_bits(self.codes, mean_sym, std_sym)


def fit_theta(frames: List[FrameSymbols], cfg: VecchiaConfig,
              has_temporal: bool) -> Tuple[torch.Tensor, float]:
    """Minimize the exact discretized code length over theta (per channel).

    Returns (theta rounded to fp16 (as f64 tensor), estimated bits at that
    theta). Rounding happens BEFORE the returned estimate so that the
    encoder codes with exactly the values the decoder will read.
    """
    theta0 = init_theta(frames, cfg, has_temporal)
    stacked = _StackedFrames(frames)
    if cfg.fit_steps > 0:
        with torch.enable_grad():        # caller may run under no_grad
            theta = _fit_theta_adam(theta0, stacked, cfg, has_temporal)
    else:
        theta = theta0
    theta = round_theta(theta)
    with torch.no_grad():
        est = float(stacked.bits(theta, cfg).sum())
    return theta, est


def _fit_theta_adam(theta0: torch.Tensor, stacked: _StackedFrames,
                    cfg: VecchiaConfig, has_temporal: bool) -> torch.Tensor:
    theta = theta0.clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=cfg.fit_lr)
    n_sym = float(stacked.codes.numel())
    best = (float('inf'), theta0.detach().clone())
    for _ in range(cfg.fit_steps):
        opt.zero_grad(set_to_none=True)
        loss = stacked.bits(theta, cfg).sum() / n_sym
        if not torch.isfinite(loss):
            break
        if loss.item() < best[0]:
            best = (loss.item(), theta.detach().clone())
        loss.backward()
        opt.step()
        with torch.no_grad():
            if not (has_temporal and cfg.use_temporal):
                theta[:, 1] = 0.0
            theta[:, 3].clamp_(math.log(1e-3), math.log(10.0))
            theta[:, 2].clamp_(-30.0, 30.0)
            theta[:, 4].clamp_(theta[:, 2] - 12.0, theta[:, 2] + 5.0)
            theta[:, 5:7].clamp_(-12.0, 5.0)
            if theta.shape[1] > N_THETA:
                P = (theta.shape[1] - N_THETA) // 2
                theta[:, N_THETA:N_THETA + P].clamp_(-60.0, 60.0)   # beta (fp16-safe)
                theta[:, N_THETA + P:].clamp_(-30.0, 10.0)           # log eps
    return best[1]


def round_theta(theta: torch.Tensor) -> torch.Tensor:
    """fp16 round-trip: this is what gets transmitted."""
    return theta.detach().to(torch.float16).to(torch.float64)


def theta_to_payload(theta: torch.Tensor) -> np.ndarray:
    return theta.detach().cpu().to(torch.float16).numpy()


def theta_from_payload(arr: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float64)).to(device)


def theta_side_info_bits(C: int, P: int = 0) -> int:
    return C * n_theta_cols(P) * 16


# ---------------------------------------------------------------------------
# Symbol-stream coding (grouped Vecchia)
# ---------------------------------------------------------------------------

def _encode_frame_attr(theta: torch.Tensor, f: FrameSymbols,
                       cfg: VecchiaConfig) -> Tuple[np.ndarray, float]:
    """One ANS stream for a (frame, attribute); symbols ordered
    [group][channel][point]. Moments are computed group by group with
    exactly the code path the decoder uses, so both sides see identical
    float64 means/stds."""
    z = f.values - trend_of(theta, f.prev, f.cov)
    syms, means, stds = [], [], []
    ideal = 0.0
    for sel in f.nb.group_idx:
        if sel.numel() == 0:
            continue
        mean, std, _ = conditional_moments(theta, z, f.prev, f.nb, sel, cfg,
                                           f.cov)
        mean_sym, std_sym = to_symbol_units(mean, std, f.scale16, f.beta16)
        codes = f.codes[:, sel]
        ideal += float(discretized_bits(codes, mean_sym, std_sym).sum())
        syms.append(codes.reshape(-1).cpu().numpy())
        means.append(mean_sym.reshape(-1).cpu().numpy())
        stds.append(std_sym.reshape(-1).cpu().numpy())
    qmax = 2 ** f.n_bits - 1
    compressed = ans_encode_gaussian(
        np.concatenate(syms).astype(np.int32),
        np.concatenate(means), np.concatenate(stds), qmax)
    return compressed, ideal


def _decode_frame_attr(compressed: np.ndarray, theta: torch.Tensor,
                       prev: torch.Tensor, nb: Neighbourhood,
                       scale16: np.ndarray, beta16: np.ndarray, n_bits: int,
                       cfg: VecchiaConfig, device,
                       cov_fn=None, channel_coupled: bool = False
                       ) -> np.ndarray:
    """Inverse of `_encode_frame_attr`. Returns codes (N, C) int32.

    cov_fn(sel, vals_sel) -> (C, n, P) covariates for the points `sel`,
    where `vals_sel` (C, n) f64 holds the channels of THIS attribute decoded
    so far (None / zeros for the rest). With `channel_coupled` the group is
    decoded one channel at a time so channel c can condition on channels
    < c; the ANS stream order [group][channel][point] is unchanged.
    """
    C = theta.shape[0]
    N = nb.idx.shape[0]
    qmax = 2 ** n_bits - 1
    z = torch.zeros(C, N, dtype=torch.float64, device=device)
    codes_out = np.zeros((N, C), dtype=np.int32)
    decoder = None
    if compressed.size > 0:
        import constriction
        decoder = constriction.stream.stack.AnsCoder(compressed)
        model = constriction.stream.model.QuantizedGaussian(0, int(qmax))

    def _np_moments(mean_sym, std_sym):
        means_np = mean_sym.reshape(-1).cpu().numpy().astype(np.float64)
        stds_np = np.clip(std_sym.reshape(-1).cpu().numpy().astype(np.float64),
                          _GAUSS_STD_SYM_MIN, _GAUSS_STD_SYM_MAX)
        return means_np, stds_np

    for sel in nb.group_idx:
        n = sel.numel()
        if n == 0:
            continue
        if decoder is None:
            raise ValueError('empty Vecchia payload with non-empty frame')
        sel_np = sel.cpu().numpy()
        prev_s = prev[:, sel]
        krig, var_base = _kriging_parts(theta, z, nb, sel, cfg)
        if cov_fn is not None and channel_coupled:
            vals_sel = torch.zeros(C, n, dtype=torch.float64, device=device)
            syms = np.zeros((C, n), dtype=np.int32)
            for c in range(C):
                cov_s = cov_fn(sel, vals_sel)
                mean, std, _ = _finish_moments(theta, krig, var_base, prev_s,
                                               cov_s, cfg)
                mean_sym, std_sym = to_symbol_units(mean, std, scale16, beta16)
                means_np, stds_np = _np_moments(mean_sym[c], std_sym[c])
                syms[c] = np.asarray(decoder.decode(model, means_np, stds_np),
                                     dtype=np.int32)
                vals_c = _dequantize_np(syms[c][:, None], scale16[c:c + 1],
                                        beta16[c:c + 1])              # (n, 1)
                vals_sel[c] = torch.from_numpy(vals_c[:, 0]).to(device) \
                    .to(torch.float64)
            cov_s = cov_fn(sel, vals_sel)
            trend = trend_of(theta, prev_s, cov_s)
            codes_out[sel_np, :] = syms.T
            z[:, sel] = vals_sel - trend
        else:
            cov_s = None if cov_fn is None else cov_fn(sel, None)
            mean, std, trend = _finish_moments(theta, krig, var_base, prev_s,
                                               cov_s, cfg)
            mean_sym, std_sym = to_symbol_units(mean, std, scale16, beta16)
            means_np, stds_np = _np_moments(mean_sym, std_sym)
            syms = np.asarray(decoder.decode(model, means_np, stds_np),
                              dtype=np.int32).reshape(C, n)
            codes_out[sel_np, :] = syms.T
            vals = _dequantize_np(syms.T, scale16, beta16)         # (n, C) f32
            vals_t = torch.from_numpy(vals).to(device).to(torch.float64).T
            z[:, sel] = vals_t - trend
    return codes_out


# ---------------------------------------------------------------------------
# Clip-level codec
# ---------------------------------------------------------------------------

class VecchiaResidualCodec:
    """Anchor (I-frame) + Vecchia-coded uniform residual P-frames.

    Drop-in for `ResidualHyper2DGSCodec` in `encode_video` / `decode_video`
    (`is_clip_level = True`, same `encode_clip` / `decode_clip` contract).
    Reconstruction is bit-identical to
    `ResidualHyper2DGSCodec(anchor, residual_n_bits)`; only the rate differs.

    After `encode_clip`, `last_stats` holds:
        baseline_bits : {attr: AttrBits}  -- Categorical-ANS cost of the
                                             same symbols (+ anchor as-is)
        ideal_bits    : {attr: float}     -- sum of -log2 p under the model
        theta         : {attr: (C, 7) fp16 array} (P-frame model)
        anchor_theta  : {attr: (C, 7) fp16 array}
        fit_time_s, neighbourhood_time_s
        recon         : list of per-frame post-activation dicts the encoder
                        reconstructed in closed loop (for a decoder check)
    """

    is_clip_level = True

    def __init__(self, anchor: Hyper2DGSCodec,
                 residual_n_bits: Dict[str, int],
                 cfg: Optional[VecchiaConfig] = None,
                 name: str = 'vecchia_residual'):
        self.anchor = anchor
        self.residual_n_bits = dict(residual_n_bits)
        self.cfg = cfg or VecchiaConfig()
        self.name = name
        self.last_stats: Dict = {}

    # ----- helpers ---------------------------------------------------------

    @staticmethod
    def _activate(params_pre: Dict[str, torch.Tensor]
                  ) -> Dict[str, torch.Tensor]:
        return {
            'xyz':         torch.tanh(params_pre['xyz']),
            'scaling':     torch.abs(params_pre['scaling']) + 0.5,
            'rotation':    torch.sigmoid(params_pre['rotation']) * 2 * math.pi,
            'features_dc': torch.sigmoid(params_pre['features_dc']),
        }

    @staticmethod
    def _post_to_ref(post: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            'xyz':         post['xyz_act'],
            'scaling':     post['scaling_act'],
            'rotation':    post['rotation_act'],
            'features_dc': post['features_act'],
        }

    @staticmethod
    def _ref_to_post(ref: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            'xyz_act':      ref['xyz'],
            'scaling_act':  ref['scaling'],
            'rotation_act': ref['rotation'],
            'features_act': ref['features_dc'],
        }

    def _anchor_uniform_attrs(self) -> List[str]:
        """Anchor attributes stored as plain per-channel uniform ANS symbols
        (eligible for spatial Vecchia re-coding)."""
        out = []
        for attr, codec_attr in (('scaling', 'scaling_codec'),
                                 ('rotation', 'rotation_codec'),
                                 ('features_dc', 'color_codec')):
            c = getattr(self.anchor, codec_attr, None)
            if (isinstance(c, UniformScalarCodec) and c.use_ans
                    and not c.per_tensor):
                out.append(attr)
        return out

    def _anchor_xyz_act(self, anchor_bytes: Dict, device) -> torch.Tensor:
        xyz = self.anchor.xyz_codec.decode(anchor_bytes['xyz'], device=device)
        if not getattr(self.anchor.xyz_codec, 'is_post_activation', False):
            xyz = torch.tanh(xyz)
        return xyz

    # ----- encode ----------------------------------------------------------

    @torch.no_grad()
    def encode_clip(self, params_per_frame: List[Dict[str, torch.Tensor]]
                    ) -> Tuple[List[Dict], Dict[str, AttrBits]]:
        cfg = self.cfg
        T = len(params_per_frame)
        device = params_per_frame[0]['xyz'].device
        bits_total = {k: AttrBits() for k in ATTRS}
        baseline_bits = {k: AttrBits() for k in ATTRS}
        ideal_bits = {k: 0.0 for k in ATTRS}
        stats: Dict = {'fit_time_s': 0.0, 'neighbourhood_time_s': 0.0,
                       'theta': {}, 'anchor_theta': {},
                       'vecchia_payload_bits': {k: 0 for k in ATTRS}}

        # ---- anchor (I-frame) --------------------------------------------
        anchor_bytes, anchor_bits = self.anchor.encode(params_per_frame[0])
        anchor_bytes = dict(anchor_bytes)
        anchor_bytes['_is_anchor'] = True
        for k, v in anchor_bits.items():
            baseline_bits[k] = baseline_bits[k].merge(v)
        anchor_bits = dict(anchor_bits)

        ref_post = self.anchor.decode(
            {k: v for k, v in anchor_bytes.items() if not k.startswith('_')},
            device=device)
        ref = self._post_to_ref(ref_post)

        if cfg.anchor_vecchia:
            attrs = self._anchor_uniform_attrs()
            if attrs:
                t0 = time.perf_counter()
                nb0 = build_neighbourhood(ref['xyz'], cfg.m, cfg.groups,
                                          cfg.ordering)
                stats['neighbourhood_time_s'] += time.perf_counter() - t0
                for attr in attrs:
                    pl = anchor_bytes[attr]
                    shape = tuple(pl['shape'])
                    codes_np = ans_decode_categorical(
                        pl['compressed'], pl['freq_table'], pl['symbol_table'],
                        num_symbols=int(np.prod(shape))
                    ).reshape(shape).astype(np.int32)                # (N, C)
                    vals_np = _dequantize_np(codes_np, pl['scale'], pl['beta'])
                    C = shape[-1]
                    f = FrameSymbols(
                        codes=torch.from_numpy(codes_np).to(device).T.long(),
                        values=torch.from_numpy(vals_np).to(device).T.double(),
                        prev=torch.zeros(C, shape[0], dtype=torch.float64,
                                         device=device),
                        scale16=pl['scale'], beta16=pl['beta'],
                        n_bits=int(pl['n_bits']), nb=nb0)
                    t0 = time.perf_counter()
                    theta, _ = fit_theta([f], cfg, has_temporal=False)
                    stats['fit_time_s'] += time.perf_counter() - t0
                    compressed, ideal = _encode_frame_attr(theta, f, cfg)
                    anchor_bytes[attr] = {
                        'mode': 'vecchia',
                        'compressed': compressed,
                        'scale': pl['scale'], 'beta': pl['beta'],
                        'shape': shape, 'n_bits': int(pl['n_bits']),
                        'signed': False,
                        'theta': theta_to_payload(theta),
                    }
                    anchor_bits[attr] = AttrBits(
                        payload=int(compressed.size) * 32,
                        side_info=2 * C * 16 + theta_side_info_bits(C),
                        header=64)
                    ideal_bits[attr] += ideal
                    stats['vecchia_payload_bits'][attr] += int(compressed.size) * 32
                    stats['anchor_theta'][attr] = anchor_bytes[attr]['theta']
        for k, v in anchor_bits.items():
            bits_total[k] = bits_total[k].merge(v)

        bytes_per_frame: List[Dict] = [anchor_bytes]
        recon = [self._ref_to_post(dict(ref))]

        if T <= 1:
            self.last_stats = dict(stats, baseline_bits=baseline_bits,
                                   ideal_bits=ideal_bits, recon=recon)
            anchor_bytes['_vecchia_header'] = self._header({})
            return bytes_per_frame, bits_total

        # ---- pass 1: closed-loop quantization (identical to baseline) ----
        kinds = cfg.cov_kinds
        slots = {k: covariate_slots(k, kinds) for k in ATTRS}
        frame_syms: Dict[str, List[FrameSymbols]] = {k: [] for k in ATTRS}
        frame_meta: List[Dict] = []
        hist = {k: [] for k in ATTRS}      # dequantized residuals, oldest first
        for t in range(1, T):
            cur_post = self._activate(params_per_frame[t])
            t0 = time.perf_counter()
            nb = build_neighbourhood(ref['xyz'], cfg.m, cfg.groups,
                                     cfg.ordering)
            stats['neighbourhood_time_s'] += time.perf_counter() - t0
            meta = {}
            cur_vals: Dict[str, torch.Tensor] = {}
            for k in ATTRS:
                residual = cur_post[k] - ref[k]
                codes_np, scale16, beta16, deq = uniform_quantize(
                    residual, self.residual_n_bits[k])
                baseline_bits[k] = baseline_bits[k].merge(
                    baseline_categorical_bits(codes_np))
                C = codes_np.shape[-1]
                N = codes_np.shape[0]
                temporal = _temporal_dict(hist[k], cfg.use_temporal)
                prev = temporal.get('prev')
                if prev is None:
                    prev = torch.zeros(C, N, dtype=torch.float64, device=device)
                vals = deq.to(torch.float64).T.contiguous()
                cov = build_covariates(slots[k], C, N, nb, temporal, cur_vals,
                                       vals, device)
                frame_syms[k].append(FrameSymbols(
                    codes=torch.from_numpy(codes_np).to(device).T.long(),
                    values=vals, prev=prev, scale16=scale16, beta16=beta16,
                    n_bits=self.residual_n_bits[k], nb=nb, cov=cov))
                meta[k] = (scale16, beta16)
                cur_vals[k] = vals
                hist[k].append(vals)
                ref[k] = ref[k] + deq          # closed loop (same op as baseline)
            frame_meta.append(meta)
            recon.append(self._ref_to_post(dict(ref)))

        # ---- pass 2: fit theta per attribute, then entropy code ----------
        thetas: Dict[str, torch.Tensor] = {}
        for k in ATTRS:
            t0 = time.perf_counter()
            thetas[k], _ = fit_theta(frame_syms[k], cfg, has_temporal=True)
            stats['fit_time_s'] += time.perf_counter() - t0
            stats['theta'][k] = theta_to_payload(thetas[k])
            C = ATTR_CHANNELS[k]
            bits_total[k] = bits_total[k].merge(
                AttrBits(side_info=theta_side_info_bits(C, len(slots[k]))))

        for ti in range(T - 1):
            frame_bytes: Dict = {'_is_anchor': False}
            for k in ATTRS:
                f = frame_syms[k][ti]
                compressed, ideal = _encode_frame_attr(thetas[k], f, cfg)
                ideal_bits[k] += ideal
                stats['vecchia_payload_bits'][k] += int(compressed.size) * 32
                C = f.codes.shape[0]
                frame_bytes[k] = {
                    'mode': 'vecchia',
                    'compressed': compressed,
                    'scale': f.scale16, 'beta': f.beta16,
                    'shape': (f.codes.shape[1], C),
                    'n_bits': f.n_bits,
                }
                bits_total[k] = bits_total[k].merge(AttrBits(
                    payload=int(compressed.size) * 32,
                    side_info=2 * C * 16,
                    header=64))
            bytes_per_frame.append(frame_bytes)

        # clip header (config + P-frame thetas); 64 bits of fixed fields
        anchor_bytes['_vecchia_header'] = self._header(stats['theta'])
        bits_total['xyz'] = bits_total['xyz'].merge(AttrBits(header=64))

        self.last_stats = dict(stats, baseline_bits=baseline_bits,
                               ideal_bits=ideal_bits, recon=recon)
        return bytes_per_frame, bits_total

    def _header(self, thetas: Dict[str, np.ndarray]) -> Dict:
        return {
            'm': self.cfg.m, 'groups': self.cfg.groups,
            'ordering': self.cfg.ordering, 'kernel': self.cfg.kernel,
            'var_mode': self.cfg.var_mode, 'use_temporal': self.cfg.use_temporal,
            'covariates': self.cfg.covariates,
            'theta': dict(thetas),
        }

    # ----- decode ----------------------------------------------------------

    @torch.no_grad()
    def decode_clip(self, bytes_per_frame: List[Dict], device='cuda'
                    ) -> List[Dict[str, torch.Tensor]]:
        cfg = self.cfg
        header = bytes_per_frame[0]['_vecchia_header']
        assert header['m'] == cfg.m and header['groups'] == cfg.groups \
            and header['ordering'] == cfg.ordering \
            and header['kernel'] == cfg.kernel \
            and header['var_mode'] == cfg.var_mode \
            and parse_covariates(header.get('covariates', 'none')) == cfg.cov_kinds, \
            'decoder VecchiaConfig does not match the bitstream header'
        kinds = cfg.cov_kinds
        slots = {k: covariate_slots(k, kinds) for k in ATTRS}
        anchor_bytes = {k: v for k, v in bytes_per_frame[0].items()
                        if not k.startswith('_')}

        # Anchor: undo any Vecchia re-coding of uniform attributes first.
        vecchia_attrs = [k for k, v in anchor_bytes.items()
                         if isinstance(v, dict) and v.get('mode') == 'vecchia']
        if vecchia_attrs:
            xyz_act = self._anchor_xyz_act(anchor_bytes, device)
            nb0 = build_neighbourhood(xyz_act, cfg.m, cfg.groups, cfg.ordering)
            for attr in vecchia_attrs:
                pl = anchor_bytes[attr]
                theta = theta_from_payload(pl['theta'], device)
                C = theta.shape[0]
                N = nb0.idx.shape[0]
                prev = torch.zeros(C, N, dtype=torch.float64, device=device)
                codes = _decode_frame_attr(
                    pl['compressed'], theta, prev, nb0, pl['scale'],
                    pl['beta'], pl['n_bits'], cfg, device)
                anchor_bytes[attr] = {
                    'mode': 'raw', 'codes': codes.reshape(-1),
                    'scale': pl['scale'], 'beta': pl['beta'],
                    'shape': tuple(pl['shape']), 'n_bits': pl['n_bits'],
                    'signed': False,
                }
        anchor_post = self.anchor.decode(anchor_bytes, device=device)
        decoded = [anchor_post]
        ref = self._post_to_ref(anchor_post)

        thetas = {k: theta_from_payload(v, device)
                  for k, v in header['theta'].items()}
        for k, th in thetas.items():
            assert th.shape[1] == n_theta_cols(len(slots[k])), \
                f'theta for {k} has {th.shape[1]} columns, expected ' \
                f'{n_theta_cols(len(slots[k]))} for covariates={cfg.covariates}'
        hist = {k: [] for k in ATTRS}
        for t in range(1, len(bytes_per_frame)):
            fb = bytes_per_frame[t]
            assert not fb.get('_is_anchor', False)
            nb = build_neighbourhood(ref['xyz'], cfg.m, cfg.groups,
                                     cfg.ordering)
            new_ref = {}
            cur_vals: Dict[str, torch.Tensor] = {}
            for k in ATTRS:
                pl = fb[k]
                N, C = pl['shape']
                temporal = _temporal_dict(hist[k], header['use_temporal'])
                prev = temporal.get('prev')
                if prev is None:
                    prev = torch.zeros(C, N, dtype=torch.float64, device=device)
                cov_fn, coupled = None, False
                if slots[k]:
                    cov_fn, coupled = _make_cov_fn(slots[k], C, N, nb, temporal,
                                                   cur_vals, device)
                codes = _decode_frame_attr(
                    pl['compressed'], thetas[k], prev, nb, pl['scale'],
                    pl['beta'], pl['n_bits'], cfg, device,
                    cov_fn=cov_fn, channel_coupled=coupled)
                deq_np = _dequantize_np(codes, pl['scale'], pl['beta'])
                deq = torch.from_numpy(deq_np).to(device)
                vals = deq.to(torch.float64).T.contiguous()
                cur_vals[k] = vals
                hist[k].append(vals)
                new_ref[k] = ref[k] + deq
            decoded.append(self._ref_to_post(new_ref))
            ref = new_ref
        return decoded


def _temporal_dict(hist: List[torch.Tensor], use_temporal: bool
                   ) -> Dict[str, torch.Tensor]:
    """{'prev', 'prev2', 'prev3'} from the per-attribute residual history
    (oldest first); entries that do not exist yet are omitted."""
    if not use_temporal:
        return {}
    out = {}
    for name, back in (('prev', 1), ('prev2', 2), ('prev3', 3)):
        if len(hist) >= back:
            out[name] = hist[-back]
    return out


def _make_cov_fn(slots: List[Tuple[str, int]], C: int, N: int,
                 nb: Neighbourhood, temporal: Dict[str, torch.Tensor],
                 cross: Dict[str, torch.Tensor], device):
    """Decoder-side covariate builder for one (frame, attribute). Builds the
    full (C, N, P) tensor exactly as the encoder did and slices `sel`, so
    both sides see identical float64 values."""
    coupled = has_channel_slots(slots)

    def cov_fn(sel: torch.Tensor, vals_sel: Optional[torch.Tensor]):
        chan = None
        if coupled:
            chan = torch.zeros(C, N, dtype=torch.float64, device=device)
            if vals_sel is not None:
                chan[:, sel] = vals_sel
        cov = build_covariates(slots, C, N, nb, temporal, cross, chan, device)
        return None if cov is None else cov[:, sel]

    return cov_fn, coupled


# ---------------------------------------------------------------------------
# Preset helper
# ---------------------------------------------------------------------------

BASELINE_PRESETS = {
    # baseline preset name -> (anchor preset, residual bit depths)
    'gaussianimage_residual':       ('gaussianimage',
                                     {'xyz': 8, 'scaling': 6, 'rotation': 6,
                                      'features_dc': 6}),
    'gaussianimage_residual_8bit':  ('gaussianimage',
                                     {'xyz': 10, 'scaling': 8, 'rotation': 8,
                                      'features_dc': 8}),
    'gaussianimage_residual_lite':  ('gaussianimage',
                                     {'xyz': 6, 'scaling': 4, 'rotation': 4,
                                      'features_dc': 4}),
    'gaussianimage_residual_ultra': ('gaussianimage',
                                     {'xyz': 4, 'scaling': 2, 'rotation': 2,
                                      'features_dc': 2}),
    'extreme_residual':             ('extreme',
                                     {'xyz': 6, 'scaling': 4, 'rotation': 4,
                                      'features_dc': 4}),
    'gaussianimage_xyz10_residual': ('gaussianimage_xyz10',
                                     {'xyz': 8, 'scaling': 6, 'rotation': 6,
                                      'features_dc': 6}),
}


def build_vecchia_codec(baseline_preset: str,
                        cfg: Optional[VecchiaConfig] = None,
                        anchor_override: Optional[str] = None,
                        residual_bits_override: Optional[Dict[str, int]] = None
                        ) -> VecchiaResidualCodec:
    """Vecchia codec whose quantizer mirrors `baseline_preset` exactly."""
    from utils.hyper2dgs_compression import build_codec_from_name
    if baseline_preset not in BASELINE_PRESETS:
        raise ValueError(f'unknown baseline preset {baseline_preset!r}; '
                         f'valid: {sorted(BASELINE_PRESETS)}')
    anchor_name, bits = BASELINE_PRESETS[baseline_preset]
    anchor_name = anchor_override or anchor_name
    bits = dict(residual_bits_override or bits)
    return VecchiaResidualCodec(
        anchor=build_codec_from_name(anchor_name),
        residual_n_bits=bits, cfg=cfg,
        name=f'vecchia[{baseline_preset}]')
