"""Test-time Gaussian refinement with optional densification."""
import math
import torch
import torch.nn.functional as F


def refine_gaussians(gaussian_model, params, gt_frames, render_H, render_W,
                     num_steps=200, lr=1e-3,
                     densify=False, densify_interval=50, densify_until=150,
                     mask=None):
    """Refine Gaussian params via test-time gradient descent.

    Takes the hypernetwork's predicted Gaussians as initialization, then
    optimizes them at the target render resolution against GT.  Optionally
    densifies (clone/split) to grow the Gaussian count.

    Args:
        gaussian_model: GaussianImage_RS / GaussianImage_Cholesky renderer.
        params: dict of raw (pre-activation) Gaussian param tensors from the
                hypernetwork, each shaped (B*T, N, ...).
        gt_frames: (B*T, C, render_H, render_W) ground-truth tensor.
        render_H, render_W: target render resolution.
        num_steps: number of optimization iterations.
        lr: base learning rate (positions use lr*0.1).
        densify: whether to clone/split Gaussians during optimization.
        densify_interval: densify every N steps.
        densify_until: stop densifying after this step.
        mask: optional (B*T, 1, render_H, render_W) binary mask where
              1 = visible (used for loss), 0 = masked (hidden from loss).
              Used for NeRV-style inpainting evaluation.

    Returns:
        Refined params dict (may have more Gaussians than the input).
    """
    device = gt_frames.device

    opt_params = {
        k: v.detach().clone().requires_grad_(True) for k, v in params.items()
    }
    B, N_init_dim = params['xyz'].shape[:2]
    if 'opacity' not in opt_params:
        raw_opacity = torch.full((B, N_init_dim, 1), 6.0, device=device)
        opt_params['opacity'] = raw_opacity.requires_grad_(True)
    optimizer = _make_optimizer(opt_params, lr)

    grad_accum = torch.zeros_like(opt_params['xyz'])
    grad_count = torch.zeros(opt_params['xyz'].shape[:2], device=device)

    N_init = params['xyz'].shape[1]

    def _masked_mse(pred, gt):
        if mask is not None:
            return ((pred - gt) ** 2 * mask).sum() / mask.sum()
        return F.mse_loss(pred, gt)

    with torch.no_grad():
        init_dict = gaussian_model(
            params=opt_params, render_H=render_H, render_W=render_W)
        init_pred = init_dict['render'].clamp(0, 1)
        init_mse = _masked_mse(init_pred, gt_frames).item()
        init_psnr = -10 * math.log10(max(init_mse, 1e-10))
    _mask_tag = " (visible-pixel loss)" if mask is not None else ""
    print(f"    [refine] start PSNR: {init_psnr:.2f} dB  "
          f"(N={N_init}){_mask_tag}")

    log_interval = max(1, num_steps // 10)

    for step in range(num_steps):
        optimizer.zero_grad()

        pred_dict = gaussian_model(
            params=opt_params, render_H=render_H, render_W=render_W)
        pred_raw = pred_dict['render']
        loss = _masked_mse(pred_raw, gt_frames)
        loss.backward()

        if step % log_interval == 0 or step == num_steps - 1:
            with torch.no_grad():
                _p = pred_raw.clamp(0, 1)
                _mse = _masked_mse(_p, gt_frames).item()
                _psnr = -10 * math.log10(max(_mse, 1e-10))
                _frac_over = (pred_raw > 1.0).float().mean().item()
                _frac_under = (pred_raw < 0.0).float().mean().item()
            print(f"      step {step:4d}  loss={loss.item():.6f}  "
                  f"PSNR={_psnr:.2f}  >1:{_frac_over:.4f}  <0:{_frac_under:.4f}")

        if densify and step < densify_until:
            xyz_grad = opt_params['xyz'].grad
            if xyz_grad is not None:
                grad_accum += xyz_grad.detach().abs()
                grad_count += 1

        if (densify and step > 0
                and step % densify_interval == 0
                and step < densify_until):
            opt_params, grad_accum, grad_count = _densify_step(
                opt_params, grad_accum, grad_count, optimizer, lr)

        optimizer.step()

    N_final = opt_params['xyz'].shape[1]
    with torch.no_grad():
        fd = gaussian_model(
            params={k: v.detach() for k, v in opt_params.items()},
            render_H=render_H, render_W=render_W)
        fp = fd['render'].clamp(0, 1)
        fmse = F.mse_loss(fp, gt_frames).item()
        fpsnr = -10 * math.log10(max(fmse, 1e-10))
    _extra = ""
    if mask is not None:
        _vis_mse = _masked_mse(fp, gt_frames).item()
        _vis_psnr = -10 * math.log10(max(_vis_mse, 1e-10))
        _extra = f" | visible-px PSNR: {_vis_psnr:.2f}"
    print(f"    [refine] {num_steps} steps | "
          f"N: {N_init}->{N_final} | full PSNR: {fpsnr:.2f} dB{_extra}")

    return {k: v.detach() for k, v in opt_params.items()}


def _make_optimizer(opt_params, lr):
    param_groups = [
        {'params': [opt_params['xyz']], 'lr': lr * 0.1},
        {'params': [v for k, v in opt_params.items() if k != 'xyz'],
         'lr': lr},
    ]
    return torch.optim.Adam(param_groups)


def _densify_step(opt_params, grad_accum, grad_count, optimizer, lr):
    """Clone small under-reconstructed and split large over-extended Gaussians."""
    avg_grad = grad_accum / grad_count.unsqueeze(-1).clamp(min=1)
    grad_norm = avg_grad.norm(dim=-1)  # (B, N)

    _B, N, _ = opt_params['xyz'].shape
    scaling_key = 'scaling' if 'scaling' in opt_params else 'cholesky'
    scale_mag = opt_params[scaling_key].detach().abs().mean(dim=-1)  # (B, N)

    grad_thresh = torch.quantile(grad_norm.flatten(), 0.9)
    scale_thresh = torch.quantile(scale_mag.flatten(), 0.5)

    high_grad = grad_norm > grad_thresh
    clone_mask = high_grad & (scale_mag <= scale_thresh)
    split_mask = high_grad & (scale_mag > scale_thresh)

    n_clone = clone_mask[0].sum().item()
    n_split = split_mask[0].sum().item()
    if n_clone + n_split == 0:
        return opt_params, grad_accum, grad_count

    new_params = {}
    for key, val in opt_params.items():
        pieces = [val]
        if clone_mask.any():
            c = val[:, clone_mask[0]].clone()
            if key == 'xyz':
                c = c + torch.randn_like(c) * 0.01
            elif key == 'opacity':
                c = torch.full_like(c, -2.0)  # sigmoid(-2) ≈ 0.12
            pieces.append(c)
        if split_mask.any():
            s = val[:, split_mask[0]].clone()
            if key == 'xyz':
                s = s + torch.randn_like(s) * 0.01
            elif key in ('scaling', 'cholesky'):
                s = s * 0.7
            elif key == 'opacity':
                s = torch.full_like(s, -2.0)  # sigmoid(-2) ≈ 0.12
            pieces.append(s)
        new_params[key] = torch.cat(pieces, dim=1).detach().requires_grad_(True)

    optimizer_new = _make_optimizer(new_params, lr)
    optimizer.param_groups[:] = optimizer_new.param_groups[:]
    optimizer.state.clear()

    new_ga = torch.zeros_like(new_params['xyz'])
    new_gc = torch.zeros(new_params['xyz'].shape[:2],
                         device=new_params['xyz'].device)

    N_new = new_params['xyz'].shape[1]
    print(f"    [densify] N: {N}->{N_new} "
          f"(clone={n_clone}, split={n_split})")
    return new_params, new_ga, new_gc
