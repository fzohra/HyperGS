import torch
import torch.nn as nn
import torch.nn.functional as F
from models import register
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'custom_gsplat', 'gsplat'))
import torch.distributed as dist
import math


from gsplat import project_gaussians_2d_batched, rasterize_gaussians_sum_batched, project_gaussians_2d_scale_rot_batched


def _resolve_render_params(model, render_H=None, render_W=None):
    """Resolve render dimensions and Gaussian scale factors for super-resolution.

    When rendering at a higher resolution than training, Gaussian positions are
    correctly remapped by the CUDA kernel (normalized [-1,1] -> pixels), but
    the scales/covariance are in absolute pixel units and must be enlarged
    proportionally so that each Gaussian covers the same *relative* image area.
    """
    H = render_H if render_H is not None else model.H
    W = render_W if render_W is not None else model.W
    if render_H is not None or render_W is not None:
        tile_bounds = (
            (W + model.BLOCK_W - 1) // model.BLOCK_W,
            (H + model.BLOCK_H - 1) // model.BLOCK_H,
            1,
        )
        scale_w = W / model.W
        scale_h = H / model.H
    else:
        tile_bounds = model.tile_bounds
        scale_w = 1.0
        scale_h = 1.0
    return H, W, tile_bounds, scale_w, scale_h


def _anisotropic_stretch_cholesky(scaling, rotation, scale_w, scale_h):
    """Exact Cholesky factor of a rotated Gaussian under anisotropic stretch.

    The scale-rot CUDA kernel builds Cov = (R S)(R S)^T with
    R = [[cos, sin], [-sin, cos]] (rotmat2d in helpers.cuh). Stretching the
    image by T = diag(scale_w, scale_h) transforms the covariance as
    Cov' = T R S^2 R^T T  -- NOT R (T S)^2 R^T, which is what per-axis
    multiplication of `scaling` computes and is wrong for rotated Gaussians
    when scale_w != scale_h. Here we form Cov' exactly and return its
    Cholesky elements [L00, L10, L11] for project_gaussians_2d_batched
    (which builds Cov = L L^T with L = [[L00, 0], [L10, L11]]).

    Args:
        scaling:  (B, N, 2) positive sigmas in source-canvas pixels.
        rotation: (B, N, 1) angle in radians.
        scale_w, scale_h: per-axis image stretch factors.

    Returns:
        (B, N, 3) tensor of Cholesky elements in render-buffer pixels.
    """
    theta = rotation[..., 0]
    cos = torch.cos(theta)
    sin = torch.sin(theta)
    sx2 = scaling[..., 0] ** 2
    sy2 = scaling[..., 1] ** 2

    # Cov = R diag(sx2, sy2) R^T with R = [[cos, sin], [-sin, cos]]
    a = (scale_w ** 2) * (cos * cos * sx2 + sin * sin * sy2)
    b = (scale_w * scale_h) * (sin * cos * (sy2 - sx2))
    c = (scale_h ** 2) * (sin * sin * sx2 + cos * cos * sy2)

    eps = 1e-8
    l00 = torch.sqrt(torch.clamp(a, min=eps))
    l10 = b / l00
    l11 = torch.sqrt(torch.clamp(c - l10 * l10, min=eps))
    return torch.stack([l00, l10, l11], dim=-1)


def _project_2d_stretch(xyz, scaling, rotation, H, W, tile_bounds,
                        scale_w, scale_h):
    """Project 2D Gaussians under a (possibly anisotropic) image stretch.

    Uniform stretch (scale_w == scale_h) commutes with rotation, so the fast
    scale-rot kernel with per-axis-multiplied sigmas is exact. Anisotropic
    stretch goes through the exact covariance path via the Cholesky kernel.
    """
    if scale_w == scale_h:
        if scale_w != 1.0:
            scaling = scaling * scale_w
        return project_gaussians_2d_scale_rot_batched(
            means2d=xyz, scales2d=scaling, rotation=rotation,
            img_height=H, img_width=W, tile_bounds=tile_bounds,
            clip_thresh=0.01,
        )
    L = _anisotropic_stretch_cholesky(scaling, rotation, scale_w, scale_h)
    return project_gaussians_2d_batched(
        means2d=xyz, L_elements=L,
        img_height=H, img_width=W, tile_bounds=tile_bounds,
        clip_thresh=0.01,
    )


@register('gaussian_image_cholesky')
class GaussianImage_Cholesky(nn.Module):
    def __init__(self, num_points=3000, H=256, W=256, T=1, BLOCK_H=16, BLOCK_W=16, 
                 device='cuda'):
        super().__init__()
 
        self.num_points = num_points
        self.H, self.W, self.T = H, W, T
        self.BLOCK_H, self.BLOCK_W = BLOCK_H, BLOCK_W
        self.device = device
        
        self.tile_bounds = (
            (self.W + self.BLOCK_W - 1) // self.BLOCK_W,
            (self.H + self.BLOCK_H - 1) // self.BLOCK_H,
            1,
        )
        
        self.param_shapes = {
            'xyz': (num_points, 2),  # 2D positions
            'cholesky': (num_points, 3),  # Cholesky decomposition elements
            'features_dc': (num_points, 3),  # RGB colors
        }
        
        # Register buffers for fixed parameters
        self.register_buffer('background', torch.ones(3))
        self.register_buffer('cholesky_bound', torch.tensor([0.5, 0, 0.5]).view(1, 3))
        self.register_buffer('opacity', torch.ones(num_points, 1))
        
    def forward(self, params=None, render_H=None, render_W=None):
        device = params['xyz'].device
        H, W, tile_bounds, scale_w, scale_h = _resolve_render_params(self, render_H, render_W)

        # xyz: tanh for normalized coordinates in (-1, 1)
        xyz = torch.tanh(params['xyz'])
        
        # cholesky: Cholesky decomposition L for covariance Cov = L @ L.T
        # L = [[L00, 0], [L10, L11]] where L00 > 0, L11 > 0
        # cholesky format: [L00, L10, L11]
        cholesky_raw = params['cholesky']
        
        # Shear limit controls maximum Gaussian elongation (aspect ratio)
        # shear_limit=5.0  # → up to 16:1 aspect ratio → needle-like → UNSTABLE
        # shear_limit=2.0 # → up to 5:1 aspect ratio → elliptical → stable
        # shear_limit=1.0 #→ up to 3:1 aspect ratio → near-circular → very stable
        # shear_limit = 2.0  # Reduced from 5.0 to prevent needle-collapse
                
        # cholesky = torch.stack([
        #     # Diagonal: softplus + bound ensures L00 >= min_diagonal
        #     torch.nn.functional.softplus(cholesky_raw[..., 0]) + min_diagonal,
        #     # Off-Diagonal: Tanh * limit bounds L10 to [-shear_limit, +shear_limit]
        #     # This prevents the "infinite needle" problem that causes training collapse
        #     torch.tanh(cholesky_raw[..., 1]) * shear_limit, 
        #     # Diagonal: softplus + bound ensures L11 >= min_diagonal
        #     torch.nn.functional.softplus(cholesky_raw[..., 2]) + min_diagonal,
        # ], dim=-1)
        cholesky = torch.stack([
            torch.nn.functional.softplus(cholesky_raw[..., 0]) + self.cholesky_bound[..., 0], # L00 >= 0.5
            cholesky_raw[..., 1],
            torch.nn.functional.softplus(cholesky_raw[..., 2]) + self.cholesky_bound[..., 2], # L11 >= 0.5
        ], dim=-1)

        # Scale Cholesky elements for super-resolution: L' = diag(scale_w, scale_h) @ L
        # L = [[L00, 0], [L10, L11]]  →  L' = [[sw*L00, 0], [sh*L10, sh*L11]]
        if scale_w != 1.0 or scale_h != 1.0:
            scale_L = torch.tensor([scale_w, scale_h, scale_h], device=device)
            cholesky = cholesky * scale_L

        # features_dc: sigmoid for RGB values in [0, 1]
        features = torch.sigmoid(params['features_dc'])

        background = self.background.to(device)
        
        B, N = xyz.shape[:2]
        if 'opacity' in params:
            opacity = torch.sigmoid(params['opacity'])
        elif N == self.num_points:
            opacity = self.opacity.to(device).unsqueeze(0).expand(B, -1, -1)
        else:
            opacity = torch.ones(B, N, 1, device=device)

        # Batched projection - uses batched CUDA kernel (parallel across B*N)
        xys, depths, radii, conics, num_tiles_hit = project_gaussians_2d_batched(
            means2d=xyz,              # (B, N, 2)
            L_elements=cholesky,      # (B, N, 3)
            img_height=H,
            img_width=W,
            tile_bounds=tile_bounds,
            clip_thresh=0.01,
        )
        
        # Batched rasterization with differentiable additive blending
        out_imgs = rasterize_gaussians_sum_batched(
            xys=xys,                     # (B, N, 2)
            depths=depths,               # (B, N)
            radii=radii,                 # (B, N)
            conics=conics,               # (B, N, 3)
            num_tiles_hit=num_tiles_hit, # (B, N)
            colors=features,             # (B, N, 3)
            opacity=opacity,             # (B, N, 1)
            img_height=H,
            img_width=W,
            BLOCK_H=self.BLOCK_H,
            BLOCK_W=self.BLOCK_W,
            background=background,
            return_alpha=False,
        )
        out_imgs = torch.clamp(out_imgs, 0, 1)
        out_imgs = out_imgs.permute(0, 3, 1, 2).contiguous()
        return {'render': out_imgs, 'cholesky': cholesky}


@register('gaussian_image_rs')
class GaussianImage_RS(nn.Module):
    def __init__(self, num_points=3000, H=256, W=256, T=1, BLOCK_H=16, BLOCK_W=16, 
                 device='cuda'):
        super().__init__()
        print(f"GaussianImage_RS: num_points={num_points}, H={H}, W={W}, T={T}, BLOCK_H={BLOCK_H}, BLOCK_W={BLOCK_W}")
        
        self.num_points = num_points
        self.H, self.W, self.T = H, W, T
        self.BLOCK_H, self.BLOCK_W = BLOCK_H, BLOCK_W
        self.device = device
        
        self.tile_bounds = (
            (self.W + self.BLOCK_W - 1) // self.BLOCK_W,
            (self.H + self.BLOCK_H - 1) // self.BLOCK_H,
            1,
        )
        
        self.param_shapes = {
            'xyz': (num_points, 2),  # 2D positions
            'scaling': (num_points, 2),  # scaling
            'rotation': (num_points, 1),  # rotation
            'features_dc': (num_points, 3),  # RGB colors
        }
        
        # Register buffers for fixed parameters
        self.register_buffer('background', torch.ones(3))
        self.register_buffer('bound', torch.tensor([0.5, 0.5]).view(1, 2))
        self.register_buffer('opacity', torch.ones(num_points, 1))
        
        self.rotation_activation = torch.sigmoid


    def forward(self, params=None, render_H=None, render_W=None):
        device = params['xyz'].device
        H, W, tile_bounds, scale_w, scale_h = _resolve_render_params(self, render_H, render_W)

        # xyz: tanh for normalized coordinates in (-1, 1)
        xyz = torch.tanh(params['xyz'])
        
        scaling_raw = params['scaling']
        rotation_raw = params['rotation']
        
        scaling = torch.stack([
            torch.abs(scaling_raw[..., 0]) + self.bound[..., 0], # scaling >= 0.5
            torch.abs(scaling_raw[..., 1]) + self.bound[..., 1], # scaling >= 0.5
        ], dim=-1)

        rotation = torch.sigmoid(rotation_raw)*2*math.pi

        # features_dc: sigmoid for RGB values in [0, 1]
        features = torch.sigmoid(params['features_dc'])

        background = self.background.to(device)
        
        B, N = xyz.shape[:2]
        if 'opacity' in params:
            opacity = torch.sigmoid(params['opacity'])
        elif N == self.num_points:
            opacity = self.opacity.to(device).unsqueeze(0).expand(B, -1, -1)
        else:
            opacity = torch.ones(B, N, 1, device=device)

        xys, depths, radii, conics, num_tiles_hit = _project_2d_stretch(
            xyz, scaling, rotation, H, W, tile_bounds, scale_w, scale_h)

        # Batched rasterization with differentiable additive blending
        out_imgs = rasterize_gaussians_sum_batched(
            xys=xys,                     # (B, N, 2)
            depths=depths,               # (B, N)
            radii=radii,                 # (B, N)
            conics=conics,               # (B, N, 3)
            num_tiles_hit=num_tiles_hit, # (B, N)
            colors=features,             # (B, N, 3)
            opacity=opacity,             # (B, N, 1)
            img_height=H,
            img_width=W,
            BLOCK_H=self.BLOCK_H,
            BLOCK_W=self.BLOCK_W,
            background=background,
            return_alpha=False,
        )
        out_imgs = torch.clamp(out_imgs, 0, 1)
        out_imgs = out_imgs.permute(0, 3, 1, 2).contiguous()
        return {'render': out_imgs, 'scaling': scaling, 'rotation': rotation}


@register('gaussian_video_3d_slice')
class GaussianVideo3DSlice(nn.Module):
    """
    3D spatio-temporal Gaussians sliced at discrete time steps for 2D rendering.

    Each Gaussian lives in (x, y, t) space. At each time step t_i the 3D
    Gaussian is analytically conditioned on t = t_i to produce a 2D Gaussian
    (position shifted by velocity, opacity modulated by temporal envelope),
    which is then rendered by the existing 2D rasterization pipeline.

    Per-Gaussian parameter layout (base 12, up to 16 with options):
        [0:3]   xyz        (3): spatial-temporal center (x, y, t_center)
        [3:5]   scaling_s  (2): spatial scales (sx, sy)
        [5:6]   rotation_s (1): spatial rotation angle
        [6:7]   scaling_t  (1): temporal scale (lifespan)
        [7:9]   velocity   (2): spatial drift per unit time (vx, vy)
        [9:12]  features   (3): RGB base color
      Optional (appended in order):
        [12:13] opacity    (1): base opacity  [use_base_opacity=True]
        [+3]    color_drift(3): per-Gaussian color change rate [use_color_drift=True]
    """

    def __init__(self, num_points=2000, H=256, W=256, T=8, BLOCK_H=16, BLOCK_W=16,
                 device='cuda', min_temporal_scale=0.1, max_temporal_scale=2.0,
                 temporal_scale_mode='abs', use_base_opacity=False,
                 use_color_drift=False):
        super().__init__()

        self.temporal_scale_mode = temporal_scale_mode
        self.use_base_opacity = use_base_opacity
        self.use_color_drift = use_color_drift

        n_params = 12
        if use_base_opacity:
            n_params += 1
        if use_color_drift:
            n_params += 3

        print(f"GaussianVideo3DSlice: num_points={num_points}, H={H}, W={W}, T={T}, "
              f"st_mode={temporal_scale_mode}, st_range=[{min_temporal_scale}, {max_temporal_scale}], "
              f"base_opacity={use_base_opacity}, color_drift={use_color_drift}, n_params={n_params}")

        self.num_points = num_points
        self.H, self.W, self.T = H, W, T
        self.BLOCK_H, self.BLOCK_W = BLOCK_H, BLOCK_W
        self.device = device

        self.tile_bounds = (
            (self.W + self.BLOCK_W - 1) // self.BLOCK_W,
            (self.H + self.BLOCK_H - 1) // self.BLOCK_H,
            1,
        )

        self.num_params_per_gaussian = n_params
        self.param_shapes = {
            'all_gaussian_params': (num_points, self.num_params_per_gaussian),
        }

        self.register_buffer('background', torch.ones(3))
        self.register_buffer('spatial_scale_bound', torch.tensor([0.5, 0.5]))
        self.register_buffer('temporal_scale_min', torch.tensor([min_temporal_scale]))
        self.register_buffer('temporal_scale_max', torch.tensor([max_temporal_scale]))

        t_values = torch.linspace(-1.0, 1.0, T)
        self.register_buffer('t_values', t_values)

    def _activate_temporal_scale(self, raw):
        if self.temporal_scale_mode == 'sigmoid':
            return torch.sigmoid(raw) * (self.temporal_scale_max - self.temporal_scale_min) + self.temporal_scale_min
        else:  # 'abs' — original behavior
            return torch.abs(raw) + self.temporal_scale_min

    def slice_3d_to_2d(self, means3d, scaling_s, rotation_s, scaling_t, velocity,
                       features, base_opacity=None, color_drift=None):
        """
        Slice 3D Gaussians at each of T time steps to produce per-frame 2D params.

        Returns means2d, scales2d, rotation2d, colors, opacity all shaped (B*T, N, ...).
        """
        B, N, _ = means3d.shape
        T = self.T

        mu_xy = means3d[:, :, :2]    # (B, N, 2)
        mu_t = means3d[:, :, 2:3]    # (B, N, 1)

        t_vals = self.t_values.view(1, 1, T)         # (1, 1, T)
        dt = t_vals - mu_t                            # (B, N, T)

        temporal_weight = torch.exp(-0.5 * dt ** 2 / (scaling_t ** 2 + 1e-8))  # (B, N, T)

        drift_x = velocity[:, :, 0:1] * dt           # (B, N, T)
        drift_y = velocity[:, :, 1:2] * dt            # (B, N, T)

        shifted_x = mu_xy[:, :, 0:1] + drift_x       # (B, N, T)
        shifted_y = mu_xy[:, :, 1:2] + drift_y        # (B, N, T)

        means2d = torch.stack([shifted_x, shifted_y], dim=-1)   # (B, N, T, 2)
        means2d = means2d.permute(0, 2, 1, 3).reshape(B * T, N, 2)

        scales2d = scaling_s.unsqueeze(1).expand(B, T, N, 2).reshape(B * T, N, 2)
        rotation2d = rotation_s.unsqueeze(1).expand(B, T, N, 1).reshape(B * T, N, 1)

        if color_drift is not None:
            # color(t) = sigmoid(logit(base_color) + color_drift * dt)
            # features is already sigmoid-activated, so invert to logit space
            base_logit = torch.log(features.clamp(1e-5, 1 - 1e-5) / (1 - features.clamp(1e-5, 1 - 1e-5)))  # (B, N, 3)
            dt_exp = dt.unsqueeze(-1)                  # (B, N, T, 1)
            cd_exp = color_drift.unsqueeze(2)          # (B, N, 1, 3)
            color_logit = base_logit.unsqueeze(2) + cd_exp * dt_exp  # (B, N, T, 3)
            colors = torch.sigmoid(color_logit)        # (B, N, T, 3)
            colors = colors.permute(0, 2, 1, 3).reshape(B * T, N, 3)
        else:
            colors = features.unsqueeze(1).expand(B, T, N, 3).reshape(B * T, N, 3)

        if base_opacity is not None:
            opacity = (base_opacity * temporal_weight).permute(0, 2, 1).reshape(B * T, N, 1)
        else:
            opacity = temporal_weight.permute(0, 2, 1).reshape(B * T, N, 1)

        return means2d, scales2d, rotation2d, colors, opacity

    def forward(self, params=None, render_H=None, render_W=None):
        device = params['all_gaussian_params'].device
        H, W, tile_bounds, scale_w, scale_h = _resolve_render_params(self, render_H, render_W)
        raw = params['all_gaussian_params']  # (B, N, 12 or 13)

        raw_xyz = raw[:, :, :3]
        raw_scaling_s = raw[:, :, 3:5]
        raw_rotation_s = raw[:, :, 5:6]
        raw_scaling_t = raw[:, :, 6:7]
        raw_velocity = raw[:, :, 7:9]
        raw_features = raw[:, :, 9:12]

        means3d = torch.tanh(raw_xyz)
        scaling_s = torch.abs(raw_scaling_s) + self.spatial_scale_bound
        rotation_s = torch.sigmoid(raw_rotation_s) * 2 * math.pi
        # Non-uniform stretch (scale_w != scale_h) does not commute with
        # rotation; _project_2d_stretch routes that case through the exact
        # covariance (Cholesky-kernel) path after slice_3d_to_2d.
        scaling_t = self._activate_temporal_scale(raw_scaling_t)
        velocity = raw_velocity
        features = torch.sigmoid(raw_features)

        idx = 12
        base_opacity = None
        if self.use_base_opacity:
            base_opacity = torch.sigmoid(raw[:, :, idx:idx+1])  # (B, N, 1)
            idx += 1

        color_drift = None
        if self.use_color_drift:
            color_drift = raw[:, :, idx:idx+3]  # (B, N, 3) — raw, no activation
            idx += 3

        means2d, scales2d, rotation2d, colors, opacity = self.slice_3d_to_2d(
            means3d, scaling_s, rotation_s, scaling_t, velocity, features,
            base_opacity=base_opacity, color_drift=color_drift
        )

        background = self.background.to(device)

        xys, depths, radii, conics, num_tiles_hit = _project_2d_stretch(
            means2d, scales2d, rotation2d, H, W, tile_bounds,
            scale_w, scale_h)

        out_imgs = rasterize_gaussians_sum_batched(
            xys=xys,
            depths=depths,
            radii=radii,
            conics=conics,
            num_tiles_hit=num_tiles_hit,
            colors=colors,
            opacity=opacity,
            img_height=H,
            img_width=W,
            BLOCK_H=self.BLOCK_H,
            BLOCK_W=self.BLOCK_W,
            background=background,
            return_alpha=False,
        )
        out_imgs = torch.clamp(out_imgs, 0, 1)
        out_imgs = out_imgs.permute(0, 3, 1, 2).contiguous()

        result = {
            'render': out_imgs,
            'scaling': scaling_s,
            'scaling_t': scaling_t,
            'rotation': rotation_s,
            'velocity': velocity,
            'means3d': means3d,
        }
        if base_opacity is not None:
            result['base_opacity'] = base_opacity
        if color_drift is not None:
            result['color_drift'] = color_drift
        return result


@register('gaussian_image_rs_opacity')
class GaussianImage_RS_Opacity(nn.Module):
    def __init__(self, num_points=3000, H=256, W=256, T=1, BLOCK_H=16, BLOCK_W=16, 
                 device='cuda'):
        super().__init__()
        print(f"GaussianImage_RS: num_points={num_points}, H={H}, W={W}, T={T}, BLOCK_H={BLOCK_H}, BLOCK_W={BLOCK_W}")
        
        self.num_points = num_points
        self.H, self.W, self.T = H, W, T
        self.BLOCK_H, self.BLOCK_W = BLOCK_H, BLOCK_W
        self.device = device
        
        self.tile_bounds = (
            (self.W + self.BLOCK_W - 1) // self.BLOCK_W,
            (self.H + self.BLOCK_H - 1) // self.BLOCK_H,
            1,
        )
        
        self.param_shapes = {
            'xyz': (num_points, 2),  # 2D positions
            'scaling': (num_points, 2),  # scaling
            'rotation': (num_points, 1),  # rotation
            'features_dc': (num_points, 3),  # RGB colors
            'opacity': (num_points, 1),  # opacity
        }
        
        # Register buffers for fixed parameters
        self.register_buffer('background', torch.ones(3))
        self.register_buffer('bound', torch.tensor([0.5, 0.5]).view(1, 2))
        

    def forward(self, params=None, render_H=None, render_W=None):
        device = params['xyz'].device
        H, W, tile_bounds, scale_w, scale_h = _resolve_render_params(self, render_H, render_W)

        # xyz: tanh for normalized coordinates in (-1, 1)
        xyz = torch.tanh(params['xyz'])
        
        scaling_raw = params['scaling']
        rotation_raw = params['rotation']
        scaling = torch.stack([
            torch.abs(scaling_raw[..., 0]) + self.bound[..., 0], # scaling >= 0.5
            torch.abs(scaling_raw[..., 1]) + self.bound[..., 1], # scaling >= 0.5
        ], dim=-1)

        rotation = torch.sigmoid(rotation_raw)*2*math.pi


        # features_dc: sigmoid for RGB values in [0, 1]
        features = torch.sigmoid(params['features_dc'])

        opacity = torch.sigmoid(params['opacity']) # (B, N, 1)
        background = self.background.to(device)

        xys, depths, radii, conics, num_tiles_hit = _project_2d_stretch(
            xyz, scaling, rotation, H, W, tile_bounds, scale_w, scale_h)
        
        # Batched rasterization with differentiable additive blending
        out_imgs = rasterize_gaussians_sum_batched(
            xys=xys,                     # (B, N, 2)
            depths=depths,               # (B, N)
            radii=radii,                 # (B, N)
            conics=conics,               # (B, N, 3)
            num_tiles_hit=num_tiles_hit, # (B, N)
            colors=features,             # (B, N, 3)
            opacity=opacity,             # (B, N, 1)
            img_height=H,
            img_width=W,
            BLOCK_H=self.BLOCK_H,
            BLOCK_W=self.BLOCK_W,
            background=background,
            return_alpha=False,
        )
        out_imgs = torch.clamp(out_imgs, 0, 1)
        out_imgs = out_imgs.permute(0, 3, 1, 2).contiguous()
        return {'render': out_imgs, 'scaling': scaling, 'rotation': rotation}