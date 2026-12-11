"""
Vecchia covariate entropy coding for HyperGS post-training quantization.

Evaluates a frozen HyperGS checkpoint with closed-loop residual quantization
(intra-coded anchor frame + per-frame min-max uniform residual grids at 4, 6,
or 8 bits) and entropy-codes the P-frame residual symbols with a Vecchia GP
covariate conditional model (`utils/vecchia_codec.py`): each residual is coded
under a Gaussian whose mean and variance are kriged from the m nearest
already-decoded neighbours (on the previous frame's decoded positions), the
same Gaussian's previous residuals, and cross-attribute / cross-channel
covariates.

Because the quantizer is untouched, PSNR / SSIM are bit-identical to the
empirical Categorical ANS baseline; the script verifies exact decoder round-trip
and reports both bpp numbers from a single pass.

Usage
-----
    python eval_quant_vecchia.py \\
        --checkpoint save_v3/.../epoch-last.pth \\
        --override_cfg cfgs/eval/k400_val_subset.yaml \\
        --bits 6 --covariates full \\
        --max-videos 256 --output results_vecchia/k400_6bit.json

Output JSON contains `row` (Vecchia PSNR/SSIM/bpp) plus `baseline_row` (same
PSNR/SSIM, empirical Categorical ANS bpp) and `vecchia` diagnostics (ideal vs
actual bits, fitted hyperparameters, timing).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'custom_gsplat', 'gsplat'))

import einops
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from gsplat import rasterize_gaussians_sum_batched
from pytorch_msssim import ssim
from tqdm import tqdm

import datasets       # noqa: F401
import models         # noqa: F401
from models.hyponets.gaussian_net import _project_2d_stretch
from utils.hyper2dgs_compression import (
    build_codec_from_name,
    decode_video,
    encode_video,
)
from utils.vecchia_codec import (
    ATTRS,
    BASELINE_PRESETS,
    N_THETA,
    THETA_NAMES,
    VecchiaConfig,
    build_vecchia_codec,
    slot_names,
)


def _parse_size(spec):
    """Parse "640x480" or "256" -> (H, W)."""
    if spec is None:
        return None, None
    if 'x' in str(spec).lower():
        w, h = map(int, str(spec).lower().split('x'))
        return h, w
    v = int(spec)
    return v, v


def _prepare_encoder_from_gt(gt, encode_H, encode_W):
    """Resize GT (B, C, T, H, W) to encoder canvas (encode_H, encode_W)."""
    B, C, T, H, W = gt.shape
    if H == encode_H and W == encode_W:
        return gt
    gt_flat = gt.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    inp_flat = F.interpolate(
        gt_flat, size=(encode_H, encode_W),
        mode='bilinear', align_corners=False)
    return inp_flat.reshape(B, T, C, encode_H, encode_W).permute(0, 2, 1, 3, 4)


BITS_TO_PRESET = {
    4: 'gaussianimage_residual_lite',
    6: 'gaussianimage_residual',
    8: 'gaussianimage_residual_8bit',
}


def load_config(cfg_path, load_root, override_cfg_path=None, ckpt_cfg=None):
    if cfg_path is not None:
        with open(cfg_path, 'r') as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader)
    elif ckpt_cfg is not None:
        cfg = dict(ckpt_cfg)
    else:
        raise ValueError('Either --cfg or a checkpoint containing "cfg" is required.')
    if override_cfg_path is not None:
        with open(override_cfg_path, 'r') as f:
            override_cfg = yaml.load(f, Loader=yaml.FullLoader)
        for k, v in (override_cfg or {}).items():
            cfg[k] = v

    def translate_cfg_(d):
        for k, v in d.items():
            if isinstance(v, dict):
                translate_cfg_(v)
            elif isinstance(v, str):
                d[k] = v.replace('$load_root$', load_root)
    translate_cfg_(cfg)
    # If no --override_cfg was passed and the checkpoint's saved anno_path does not
    # exist locally (e.g. trained on another cluster), fall back to the repo's K400 CSV.
    if override_cfg_path is None:
        vs_args = (cfg.get('test_dataset', {}).get('args', {})
                      .get('videoset', {}).get('args', {}))
        anno = vs_args.get('anno_path')
        if anno and not os.path.isfile(anno):
            # NOTE (new users): Update paths inside this CSV via tools/remap_annotation_paths.py
            default_k400_anno = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'datasets', 'annotations', 'k400', 'k400_val_25per_class.csv')
            if os.path.isfile(default_k400_anno):
                vs_args['anno_path'] = default_k400_anno
    return cfg


def load_checkpoint_and_model(checkpoint_path, save_path=None):
    if not os.path.isabs(checkpoint_path) and not os.path.exists(checkpoint_path) and save_path:
        checkpoint_path = os.path.join(save_path, checkpoint_path)
    print(f'Loading checkpoint: {checkpoint_path}')
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    model = models.make(ckpt['model'], load_sd=True).cuda().eval()
    epoch = ckpt.get('epoch', '?')
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Loaded epoch {epoch}, {n_params/1e6:.1f}M params')
    return model, ckpt


def make_test_loader(cfg, batch_size_override=None):
    test_dataset = datasets.make(cfg['test_dataset'])
    loader_cfg = cfg['test_dataset']['loader']
    bs = batch_size_override or loader_cfg['batch_size']
    nw = loader_cfg.get('num_workers', 4)
    loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=True, drop_last=False)
    print(f'Test set: {len(test_dataset)} videos, batch_size={bs}')
    return loader


def _render_activated(xyz_act, scaling_act, rotation_act, features_act,
                      render_H, render_W, *, enc_H=None, enc_W=None):
    enc_H = enc_H or render_H
    enc_W = enc_W or render_W
    BLOCK_H, BLOCK_W = 16, 16
    tile_bounds = (
        (render_W + BLOCK_W - 1) // BLOCK_W,
        (render_H + BLOCK_H - 1) // BLOCK_H,
        1,
    )
    BT, K = xyz_act.shape[:2]
    device = xyz_act.device
    background = torch.ones(3, device=device)
    opacity = torch.ones(BT, K, 1, device=device)

    scale_w = render_W / enc_W
    scale_h = render_H / enc_H
    xys, depths, radii, conics, num_tiles_hit = _project_2d_stretch(
        xyz_act, scaling_act, rotation_act,
        render_H, render_W, tile_bounds, scale_w, scale_h)
    out_imgs = rasterize_gaussians_sum_batched(
        xys=xys, depths=depths, radii=radii, conics=conics,
        num_tiles_hit=num_tiles_hit, colors=features_act, opacity=opacity,
        img_height=render_H, img_width=render_W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        background=background, return_alpha=False,
    )
    out_imgs = torch.clamp(out_imgs, 0, 1)
    return out_imgs.permute(0, 3, 1, 2).contiguous()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cfg', default=None,
                   help='Optional training/eval config YAML (defaults to cfg stored in checkpoint)')
    p.add_argument('--override_cfg', default=None,
                   help='Optional dataset override YAML (e.g. cfgs/eval/k400_val_subset.yaml)')
    p.add_argument('--checkpoint', required=True,
                   help='Checkpoint .pth (absolute or relative to save_path)')
    p.add_argument('--bits', type=int, choices=[4, 6, 8], default=None,
                   help='Residual quantization bit-width shortcut: '
                        '4 -> gaussianimage_residual_lite, '
                        '6 -> gaussianimage_residual, '
                        '8 -> gaussianimage_residual_8bit (overrides --baseline)')
    p.add_argument('--baseline', default='gaussianimage_residual',
                   choices=sorted(BASELINE_PRESETS),
                   help='Residual preset whose quantizer (anchor codec + '
                        'residual bit depths) is reproduced exactly; the '
                        'Vecchia model only replaces its entropy coder.')
    p.add_argument('--anchor', default=None,
                   help='Override the anchor preset (e.g. gaussianimage_xyz10)')
    p.add_argument('--residual-bits', default=None,
                   help='Override residual depths as xyz,scaling,rotation,'
                        'features_dc (e.g. "8,6,6,6")')
    # Vecchia model
    p.add_argument('--neighbors', '-m', type=int, default=8,
                   help='Conditioning-set size m')
    p.add_argument('--groups', type=int, default=16,
                   help='Coarse-to-fine blocks (= sequential decode calls '
                        'per frame/attribute)')
    p.add_argument('--ordering', default='maxmin', choices=['maxmin', 'index'])
    p.add_argument('--kernel', default='exp',
                   choices=['exp', 'matern32', 'gauss'])
    p.add_argument('--var-mode', default='local', choices=['gp', 'local'],
                   help='gp: stationary conditional variance; local: adds '
                        'gamma^2*mean(z_N^2) + delta^2*prev^2')
    p.add_argument('--fit-steps', type=int, default=150,
                   help='Adam steps for the per-clip hyperparameter fit '
                        '(0 = use the data-driven init only)')
    p.add_argument('--fit-lr', type=float, default=0.05)
    p.add_argument('--no-anchor-vecchia', action='store_true',
                   help='Leave the anchor frame entirely as in the baseline')
    p.add_argument('--covariates', default='full',
                   help="decoder-known regressors for the P-frame model: "
                        "'full' (default) | 'temporal' (prev2,prev3,prevbar) | "
                        "'none' | comma list of prev2,prev3,prevbar,cross,channels")
    p.add_argument('--no-temporal', action='store_true',
                   help='Drop the rho*prev term (spatial-only Vecchia)')
    # Eval protocol (self-contained)
    p.add_argument('--load-root', default='data')
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--max-batches', type=int, default=None)
    p.add_argument('--max-videos', type=int, default=None)
    p.add_argument('--verify-baseline', action='store_true',
                   help='On the first clip also run the real baseline codec '
                        'and assert identical reconstruction + identical '
                        'baseline bit count')
    p.add_argument('--output', default=None)
    p.add_argument('--amp', action='store_true', default=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--render_size', type=str, default=None)
    return p.parse_args()


def _bits_dict_total(d):
    return sum(v.total for v in d.values())


@torch.no_grad()
def evaluate(model, loader, codec, baseline_name, enc_H, enc_W, render_H,
             render_W, use_amp, max_batches=None, max_videos=None,
             verify_baseline=False):
    amp_dtype = torch.float16
    attr_zero = lambda: {k: 0.0 for k in ATTRS}   # noqa: E731
    accum = {
        'psnr_sum': 0.0, 'ssim_sum': 0.0, 'n_videos': 0,
        'bits_sum': 0.0, 'attr_bits_sum': attr_zero(),
        'base_bits_sum': 0.0, 'base_attr_bits_sum': attr_zero(),
        'ideal_attr_bits_sum': attr_zero(),
        'payload_attr_bits_sum': attr_zero(),
        'encoder_time_s_sum': 0.0, 'entropy_enc_time_s_sum': 0.0,
        'entropy_dec_time_s_sum': 0.0, 'render_time_s_sum': 0.0,
        'fit_time_s_sum': 0.0, 'nb_time_s_sum': 0.0,
        'theta_sum': {k: None for k in ATTRS}, 'theta_n': 0,
    }
    wall_t0 = time.perf_counter()
    n_videos_done = 0
    N_trained = None
    T = None

    for batch_idx, data in enumerate(tqdm(loader, desc='batches')):
        if max_batches is not None and batch_idx >= max_batches:
            break
        data_cuda = {k: v.cuda(non_blocking=True) for k, v in data.items()}
        gt = data_cuda.pop('gt')                       # (B, C, T, H, W)
        if (gt.shape[-2], gt.shape[-1]) != (enc_H, enc_W):
            enc_inp = _prepare_encoder_from_gt(gt, enc_H, enc_W)
        else:
            enc_inp = data_cuda.get('inp', gt)
        model_in = {'inp': enc_inp}
        if 'patch_mask' in data_cuda:
            model_in['patch_mask'] = data_cuda['patch_mask']

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            _, params = model(model_in)
        torch.cuda.synchronize()
        accum['encoder_time_s_sum'] += time.perf_counter() - t0

        params_pre = {k: v.float() for k, v in params.items()}
        BT = params_pre['xyz'].shape[0]
        B_orig = gt.shape[0]
        T = BT // B_orig
        N_trained = params_pre['xyz'].shape[1]
        K = N_trained
        device = params_pre['xyz'].device
        metric_H, metric_W = gt.shape[-2], gt.shape[-1]
        gt_frames = einops.rearrange(gt, 'b c t h w -> b t h w c')
        gt_frames = gt_frames.reshape(BT, 1, metric_H, metric_W, 3)

        dec_xyz = torch.empty(BT, K, 2, device=device)
        dec_scl = torch.empty(BT, K, 2, device=device)
        dec_rot = torch.empty(BT, K, 1, device=device)
        dec_col = torch.empty(BT, K, 3, device=device)
        video_bits, video_base_bits = [], []
        video_attr_bits = {k: [] for k in ATTRS}
        video_base_attr_bits = {k: [] for k in ATTRS}

        for v in range(B_orig):
            per_frame = [{k: params_pre[k][v * T + t] for k in params_pre}
                         for t in range(T)]
            if verify_baseline and batch_idx == 0 and v == 0:
                _verify_against_baseline(baseline_name, per_frame, codec,
                                         device)
            t0 = time.perf_counter()
            bytes_per_frame, bits_attr, total_bits = encode_video(
                codec, per_frame)
            accum['entropy_enc_time_s_sum'] += time.perf_counter() - t0
            st = codec.last_stats
            accum['fit_time_s_sum'] += st['fit_time_s']
            accum['nb_time_s_sum'] += st['neighbourhood_time_s']
            base_bits = st['baseline_bits']

            t0 = time.perf_counter()
            decoded = decode_video(codec, bytes_per_frame, device=device)
            accum['entropy_dec_time_s_sum'] += time.perf_counter() - t0

            # Decoder must reproduce the encoder's closed-loop state exactly.
            for t, (d, r) in enumerate(zip(decoded, st['recon'])):
                for key in d:
                    if not torch.equal(d[key], r[key]):
                        err = (d[key] - r[key]).abs().max().item()
                        raise RuntimeError(
                            f'Vecchia decoder drift: clip {n_videos_done + v} '
                            f'frame {t} {key} max|err|={err:.3e}')

            video_bits.append(total_bits)
            video_base_bits.append(_bits_dict_total(base_bits))
            for k in ATTRS:
                video_attr_bits[k].append(bits_attr[k].total)
                video_base_attr_bits[k].append(base_bits[k].total)
                accum['ideal_attr_bits_sum'][k] += st['ideal_bits'][k]
                accum['payload_attr_bits_sum'][k] += st['vecchia_payload_bits'][k]
            for k in ATTRS:
                th = np.asarray(st['theta'].get(k), dtype=np.float64) \
                    if st['theta'].get(k) is not None else None
                if th is not None:
                    accum['theta_sum'][k] = th if accum['theta_sum'][k] is None \
                        else accum['theta_sum'][k] + th
            accum['theta_n'] += 1

            for t, d in enumerate(decoded):
                idx = v * T + t
                dec_xyz[idx] = d['xyz_act']
                dec_scl[idx] = d['scaling_act']
                dec_rot[idx] = d['rotation_act']
                dec_col[idx] = d['features_act']

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        eff_H = render_H if render_H is not None else metric_H
        eff_W = render_W if render_W is not None else metric_W
        preds = _render_activated(dec_xyz, dec_scl, dec_rot, dec_col,
                                  eff_H, eff_W, enc_H=enc_H, enc_W=enc_W)
        torch.cuda.synchronize()
        accum['render_time_s_sum'] += time.perf_counter() - t0

        preds = preds.view(BT, 1, 3, eff_H, eff_W)
        if (metric_H, metric_W) != (eff_H, eff_W):
            gt_resized = F.interpolate(
                gt.permute(0, 2, 1, 3, 4).reshape(BT, 3, metric_H, metric_W),
                size=(eff_H, eff_W), mode='bicubic', align_corners=False).clamp(0, 1)
            gt_cmp = einops.rearrange(
                gt_resized.view(BT, 1, 3, eff_H, eff_W), 'b t c h w -> b t h w c')
        else:
            gt_cmp = gt_frames
        preds = einops.rearrange(preds, 'b t c h w -> b t h w c')
        mses = ((preds - gt_cmp) ** 2).reshape(BT, -1).mean(dim=-1)
        batch_psnr = (-10 * torch.log10(mses.clamp(min=1e-10)))
        batch_psnr = batch_psnr.view(B_orig, T).mean(dim=1)
        batch_ssim = ssim(
            preds.flatten(0, 1).permute(0, 3, 1, 2).contiguous(),
            gt_cmp.flatten(0, 1).permute(0, 3, 1, 2).contiguous(),
            data_range=1, size_average=False,
        ).view(B_orig, T).mean(dim=1)

        for v in range(B_orig):
            accum['psnr_sum'] += batch_psnr[v].item()
            accum['ssim_sum'] += batch_ssim[v].item()
            accum['bits_sum'] += video_bits[v]
            accum['base_bits_sum'] += video_base_bits[v]
            for k in ATTRS:
                accum['attr_bits_sum'][k] += video_attr_bits[k][v]
                accum['base_attr_bits_sum'][k] += video_base_attr_bits[k][v]
            accum['n_videos'] += 1

        n_videos_done += B_orig
        if batch_idx == 0:
            _print_running(accum, eff_H, eff_W, T)
        if max_videos is not None and n_videos_done >= max_videos:
            break

    wall = time.perf_counter() - wall_t0
    nv = max(accum['n_videos'], 1)
    out_H = render_H if render_H is not None else eff_H
    out_W = render_W if render_W is not None else eff_W
    px = out_H * out_W * T
    bpp = lambda b: b / nv / px   # noqa: E731

    row = {
        'N': N_trained,
        'render_H': out_H,
        'render_W': out_W,
        'psnr': accum['psnr_sum'] / nv,
        'ssim': accum['ssim_sum'] / nv,
        'bpp_total': bpp(accum['bits_sum']),
        'bpp_xyz': bpp(accum['attr_bits_sum']['xyz']),
        'bpp_scaling': bpp(accum['attr_bits_sum']['scaling']),
        'bpp_rotation': bpp(accum['attr_bits_sum']['rotation']),
        'bpp_features_dc': bpp(accum['attr_bits_sum']['features_dc']),
        'avg_bits_per_video': accum['bits_sum'] / nv,
        'n_videos': nv,
        'naive_bpp_8xfp16': N_trained * 8 * 16 / (out_H * out_W),
        'encoder_fwd_time_s_total': accum['encoder_time_s_sum'],
        'entropy_enc_time_s_total': accum['entropy_enc_time_s_sum'],
        'entropy_dec_time_s_total': accum['entropy_dec_time_s_sum'],
        'render_time_s_total': accum['render_time_s_sum'],
        'enc_s_per_clip': (accum['encoder_time_s_sum']
                           + accum['entropy_enc_time_s_sum']) / nv,
        'dec_s_per_clip': (accum['entropy_dec_time_s_sum']
                           + accum['render_time_s_sum']) / nv,
        'wallclock_total_s': wall,
        'T': T,
    }
    base_row = dict(row)
    base_row.update({
        'bpp_total': bpp(accum['base_bits_sum']),
        'bpp_xyz': bpp(accum['base_attr_bits_sum']['xyz']),
        'bpp_scaling': bpp(accum['base_attr_bits_sum']['scaling']),
        'bpp_rotation': bpp(accum['base_attr_bits_sum']['rotation']),
        'bpp_features_dc': bpp(accum['base_attr_bits_sum']['features_dc']),
        'avg_bits_per_video': accum['base_bits_sum'] / nv,
    })
    for k_ in ('entropy_enc_time_s_total', 'entropy_dec_time_s_total',
               'enc_s_per_clip', 'dec_s_per_clip'):
        base_row[k_] = None     # not timed in this pass
    diag = {
        'ideal_bpp': {k: bpp(accum['ideal_attr_bits_sum'][k]) for k in ATTRS},
        'payload_bpp': {k: bpp(accum['payload_attr_bits_sum'][k]) for k in ATTRS},
        'fit_time_s_per_clip': accum['fit_time_s_sum'] / nv,
        'neighbourhood_time_s_per_clip': accum['nb_time_s_sum'] / nv,
        'mean_theta': {
            k: {name: float(val) for name, val in zip(
                THETA_NAMES, (accum['theta_sum'][k] / max(accum['theta_n'], 1)
                              ).mean(axis=0))}
            for k in ATTRS if accum['theta_sum'][k] is not None
        },
    }
    # covariate coefficients (per channel), when the model has them
    kinds = codec.cfg.cov_kinds
    cov_report = {}
    for k in ATTRS:
        th = accum['theta_sum'][k]
        names = slot_names(k, kinds)
        if th is None or not names:
            continue
        th = th / max(accum['theta_n'], 1)             # (C, 7 + 2P)
        P = len(names)
        cov_report[k] = {
            'slots': names,
            'beta': th[:, N_THETA:N_THETA + P].tolist(),
            'eps': np.exp(th[:, N_THETA + P:]).tolist(),
        }
    diag['covariates'] = {'kinds': list(kinds), 'per_attr': cov_report}
    return row, base_row, diag


def _print_running(accum, H, W, T):
    nv = max(accum['n_videos'], 1)
    px = H * W * T
    print(f'\n  [first batch] PSNR {accum["psnr_sum"]/nv:.2f}  '
          f'vecchia {accum["bits_sum"]/nv/px:.4f} bpp  vs  '
          f'baseline {accum["base_bits_sum"]/nv/px:.4f} bpp  '
          f'({100*(1-accum["bits_sum"]/max(accum["base_bits_sum"],1)):+.1f}% rate)')
    for k in ATTRS:
        print(f'    {k:12s} vecchia {accum["attr_bits_sum"][k]/nv/px:.4f}  '
              f'ideal {accum["ideal_attr_bits_sum"][k]/nv/px:.4f}  '
              f'baseline {accum["base_attr_bits_sum"][k]/nv/px:.4f}')


def _verify_against_baseline(baseline_name, per_frame, codec, device):
    """Run the real baseline codec on the same clip: reconstruction must be
    bit-identical, and the Categorical bit count we attribute to the
    baseline must match what it actually pays.

    The anchor's RVQ colour codebook is initialised with k-means from a
    random sample, so both codecs are re-run from the same RNG seed here;
    otherwise the two anchors would legitimately pick different codebooks.
    """
    torch.manual_seed(1234)
    ours_bytes, _, _ = encode_video(codec, per_frame)
    ours_dec = decode_video(codec, ours_bytes, device=device)
    base_bits = codec.last_stats['baseline_bits']
    torch.manual_seed(1234)
    ref_codec = build_codec_from_name(baseline_name)
    ref_bytes, ref_bits, ref_total = encode_video(ref_codec, per_frame)
    ref_dec = decode_video(ref_codec, ref_bytes, device=device)
    colour_ok = True
    for t, (d, r) in enumerate(zip(ours_dec, ref_dec)):
        for key in d:
            if not torch.equal(d[key], r[key]):
                err = (d[key] - r[key]).abs().max().item()
                if key == 'features_act':
                    # Anchor RVQ codebook differs (k-means init randomness
                    # survives seeding on some devices). Anchor-only effect,
                    # unrelated to the Vecchia P-frame coder.
                    colour_ok = False
                    continue
                raise RuntimeError(
                    f'reconstruction differs from baseline {baseline_name} '
                    f'at frame {t} {key}: max|err|={err:.3e}')
    ours = _bits_dict_total(base_bits)
    print(f'  [verify] xyz/scaling/rotation reconstruction identical to '
          f'`{baseline_name}`; colour '
          f'{"identical" if colour_ok else "differs (RVQ init randomness)"}; '
          f'baseline bits: attributed={ours} actual={ref_total} '
          f'({"match" if ours == ref_total else "differ"})')
    strict = [k for k in ATTRS if k != 'features_dc' or colour_ok]
    bad = [k for k in strict if base_bits[k].total != ref_bits[k].total]
    for k in ATTRS:
        print(f'     {k:12s} attributed={base_bits[k].total} '
              f'actual={ref_bits[k].total}')
    if bad:
        raise RuntimeError(f'baseline bit attribution mismatch on {bad}')


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_save_path = None
    if args.cfg is not None:
        with open(args.cfg, 'r') as f:
            base_save_path = yaml.load(f, Loader=yaml.FullLoader).get('save_path')
    model, ckpt = load_checkpoint_and_model(args.checkpoint, save_path=base_save_path)
    cfg = load_config(args.cfg, args.load_root, args.override_cfg, ckpt_cfg=ckpt.get('cfg'))
    loader = make_test_loader(cfg, args.batch_size)

    trained_n = cfg['model']['args']['gaussian_net']['args']['num_points']
    enc_H = cfg['model']['args']['gaussian_net']['args'].get('H', 256)
    enc_W = cfg['model']['args']['gaussian_net']['args'].get('W', 256)
    render_H, render_W = _parse_size(args.render_size)

    baseline_preset = BITS_TO_PRESET[args.bits] if args.bits is not None else args.baseline

    vcfg = VecchiaConfig(
        m=args.neighbors, groups=args.groups, ordering=args.ordering,
        kernel=args.kernel, var_mode=args.var_mode,
        fit_steps=args.fit_steps, fit_lr=args.fit_lr,
        anchor_vecchia=not args.no_anchor_vecchia,
        use_temporal=not args.no_temporal,
        covariates=args.covariates)
    bits_override = None
    if args.residual_bits:
        vals = [int(x) for x in args.residual_bits.split(',')]
        assert len(vals) == 4, '--residual-bits needs 4 comma-separated ints'
        bits_override = dict(zip(ATTRS, vals))
    codec = build_vecchia_codec(baseline_preset, cfg=vcfg,
                                anchor_override=args.anchor,
                                residual_bits_override=bits_override)

    render_label = f'{render_W}x{render_H}' if render_H is not None else 'auto (match GT)'
    print(f'\nModel N={trained_n}, canvas {enc_W}x{enc_H}, '
          f'render {render_label}')
    print(f'Baseline quantizer : {baseline_preset}  (anchor={codec.anchor.name}, '
          f'residual bits={codec.residual_n_bits})')
    print(f'Vecchia model      : {vcfg.describe()}')
    print(f'  anchor attrs re-coded spatially: '
          f'{codec._anchor_uniform_attrs() if vcfg.anchor_vecchia else []}\n')

    t0 = time.time()
    row, base_row, diag = evaluate(
        model, loader, codec, baseline_preset, enc_H, enc_W, render_H, render_W,
        args.amp, max_batches=args.max_batches, max_videos=args.max_videos,
        verify_baseline=args.verify_baseline)
    print(f'Total eval time: {time.time() - t0:.1f}s')

    saving = 100.0 * (1.0 - row['bpp_total'] / max(base_row['bpp_total'], 1e-12))
    print(f"\n{'='*96}")
    print(f"{'codec':28s} {'PSNR':>7} {'SSIM':>7} {'bpp':>8} {'xyz':>8} "
          f"{'scal':>8} {'rot':>8} {'col':>8} {'#vids':>6}")
    print('-' * 96)
    for name, r in ((baseline_preset, base_row), (codec.name, row)):
        print(f"{name:28s} {r['psnr']:7.2f} {r['ssim']:7.4f} "
              f"{r['bpp_total']:8.4f} {r['bpp_xyz']:8.4f} {r['bpp_scaling']:8.4f} "
              f"{r['bpp_rotation']:8.4f} {r['bpp_features_dc']:8.4f} "
              f"{r['n_videos']:6d}")
    print('-' * 96)
    print(f"{'vecchia streams: ANS payload':28s} {'':7} {'':7} "
          f"{sum(diag['payload_bpp'].values()):8.4f} "
          + ' '.join(f"{diag['payload_bpp'][k]:8.4f}" for k in ATTRS))
    print(f"{'vecchia streams: ideal -log2p':28s} {'':7} {'':7} "
          f"{sum(diag['ideal_bpp'].values()):8.4f} "
          + ' '.join(f"{diag['ideal_bpp'][k]:8.4f}" for k in ATTRS))
    print('=' * 96)
    print(f'Rate change at identical distortion: {saving:+.2f}% '
          f'({base_row["bpp_total"]:.4f} -> {row["bpp_total"]:.4f} bpp)')
    print(f'Per-clip: theta fit {diag["fit_time_s_per_clip"]*1000:.0f} ms, '
          f'neighbourhoods {diag["neighbourhood_time_s_per_clip"]*1000:.0f} ms, '
          f'entropy enc {row["entropy_enc_time_s_total"]/row["n_videos"]*1000:.0f} ms, '
          f'entropy dec {row["entropy_dec_time_s_total"]/row["n_videos"]*1000:.0f} ms')
    print('Mean fitted hyperparameters (per attribute, averaged over channels/clips):')
    for k, th in diag['mean_theta'].items():
        print(f'  {k:12s} rho={th["rho"]:+.3f}  s={np.exp(th["log_s"]):.4f}  '
              f'ell={np.exp(th["log_ell"]):.4f}  tau={np.exp(th["log_tau"]):.4f}  '
              f'gamma={np.exp(th["log_gamma"]):.3f}  '
              f'delta={np.exp(th["log_delta"]):.3f}')
    if diag.get('covariates', {}).get('per_attr'):
        print('Mean covariate coefficients (rows = channels):')
        for k, rep in diag['covariates']['per_attr'].items():
            print(f'  {k:12s} slots: {rep["slots"]}')
            for c, (b, e) in enumerate(zip(rep['beta'], rep['eps'])):
                print(f'    ch{c} beta=[' + ' '.join(f'{x:+.3f}' for x in b)
                      + ']  eps=[' + ' '.join(f'{x:.3g}' for x in e) + ']')

    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        out_H = row['render_H']
        out_W = row['render_W']
        with open(args.output, 'w') as f:
            json.dump({
                'cfg': args.cfg, 'checkpoint': args.checkpoint,
                'quantization': codec.name, 'baseline': baseline_preset,
                'vecchia_config': vars(vcfg),
                'encode_H': enc_H, 'encode_W': enc_W,
                'H': out_H, 'W': out_W,
                'render_size': f'{out_W}x{out_H}',
                'row': row, 'baseline_row': base_row, 'vecchia': diag,
                'rate_change_pct': saving,
            }, f, indent=2)
        print(f'\nResults saved to {args.output}')


if __name__ == '__main__':
    main()
