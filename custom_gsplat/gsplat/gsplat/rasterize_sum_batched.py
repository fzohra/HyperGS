"""Python bindings for batched custom Cuda rasterization functions with additive blending"""

from typing import Optional, List

import torch
from jaxtyping import Float, Int
from torch import Tensor
from torch.autograd import Function

import gsplat.cuda as _C
from .utils import bin_and_sort_gaussians, compute_cumulative_intersects


def rasterize_gaussians_sum_batched(
    xys: Float[Tensor, "batch num_points 2"],
    depths: Float[Tensor, "batch num_points"],
    radii: Float[Tensor, "batch num_points"],
    conics: Float[Tensor, "batch num_points 3"],
    num_tiles_hit: Int[Tensor, "batch num_points"],
    colors: Float[Tensor, "batch num_points channels"],
    opacity: Float[Tensor, "batch num_points 1"],
    img_height: int,
    img_width: int,
    BLOCK_H: int = 16,
    BLOCK_W: int = 16,
    background: Optional[Float[Tensor, "channels"]] = None,
    return_alpha: Optional[bool] = False,
) -> Tensor:
    """Batched rasterization of 2D gaussians using additive blending.

    This function processes a batch of images in parallel, with each image
    using the original additive blending algorithm for high quality results.

    Note:
        This function is differentiable w.r.t the xys, conics, colors, and opacity inputs.

    Args:
        xys (Tensor): xy coords of 2D gaussians, shape (B, N, 2)
        depths (Tensor): depths of 2D gaussians, shape (B, N)
        radii (Tensor): radii of 2D gaussians, shape (B, N)
        conics (Tensor): conics (inverse of covariance), shape (B, N, 3)
        num_tiles_hit (Tensor): number of tiles hit per gaussian, shape (B, N)
        colors (Tensor): features associated with gaussians, shape (B, N, C)
        opacity (Tensor): opacity associated with gaussians, shape (B, N, 1)
        img_height (int): height of the rendered image.
        img_width (int): width of the rendered image.
        BLOCK_H (int): tile height
        BLOCK_W (int): tile width
        background (Tensor): background color
        return_alpha (bool): whether to return alpha channel

    Returns:
        - **out_img** (Tensor): rendered output images, shape (B, H, W, C)
        - **out_alpha** (Optional[Tensor]): Alpha channel, shape (B, H, W) if return_alpha=True
    """
    batch_size = xys.shape[0]
    num_points = xys.shape[1]
    channels = colors.shape[-1]

    if colors.dtype == torch.uint8:
        colors = colors.float() / 255

    if background is not None:
        assert background.shape[0] == channels, \
            f"incorrect shape of background color tensor, expected shape {channels}"
    else:
        background = torch.ones(channels, dtype=torch.float32, device=colors.device)

    # Process each batch element using the autograd function
    return _RasterizeGaussiansSumBatched.apply(
        xys.contiguous(),
        depths.contiguous(),
        radii.contiguous(),
        conics.contiguous(),
        num_tiles_hit.contiguous(),
        colors.contiguous(),
        opacity.contiguous(),
        batch_size,
        num_points,
        img_height,
        img_width,
        BLOCK_H,
        BLOCK_W,
        background.contiguous(),
        return_alpha,
    )


class _RasterizeGaussiansSumBatched(Function):
    """Batched rasterization with additive blending."""

    @staticmethod
    def forward(
        ctx,
        xys: Float[Tensor, "batch num_points 2"],
        depths: Float[Tensor, "batch num_points"],
        radii: Float[Tensor, "batch num_points"],
        conics: Float[Tensor, "batch num_points 3"],
        num_tiles_hit: Int[Tensor, "batch num_points"],
        colors: Float[Tensor, "batch num_points channels"],
        opacity: Float[Tensor, "batch num_points 1"],
        batch_size: int,
        num_points: int,
        img_height: int,
        img_width: int,
        BLOCK_H: int,
        BLOCK_W: int,
        background: Float[Tensor, "channels"],
        return_alpha: bool,
    ) -> Tensor:
        BLOCK_X, BLOCK_Y = BLOCK_W, BLOCK_H
        tile_bounds = (
            (img_width + BLOCK_X - 1) // BLOCK_X,
            (img_height + BLOCK_Y - 1) // BLOCK_Y,
            1,
        )
        block = (BLOCK_X, BLOCK_Y, 1)
        img_size = (img_width, img_height, 1)
        channels = colors.shape[-1]

        # Process each batch element
        out_imgs = []
        final_Ts_list = []
        final_idx_list = []
        gaussian_ids_sorted_list = []
        tile_bins_list = []
        num_intersects_list = []

        for b in range(batch_size):
            xys_b = xys[b]  # (N, 2)
            depths_b = depths[b]  # (N,)
            radii_b = radii[b]  # (N,)
            conics_b = conics[b]  # (N, 3)
            num_tiles_hit_b = num_tiles_hit[b]  # (N,)
            colors_b = colors[b]  # (N, C)
            opacity_b = opacity[b]  # (N, 1)

            num_intersects, cum_tiles_hit = compute_cumulative_intersects(num_tiles_hit_b)
            num_intersects_list.append(num_intersects)

            if num_intersects < 1:
                out_img = (
                    torch.ones(img_height, img_width, channels, device=xys.device)
                    * background
                )
                gaussian_ids_sorted = torch.zeros(0, 1, device=xys.device, dtype=torch.int32)
                tile_bins = torch.zeros(0, 2, device=xys.device, dtype=torch.int32)
                final_Ts = torch.zeros(img_height, img_width, device=xys.device)
                final_idx = torch.zeros(img_height, img_width, device=xys.device, dtype=torch.int32)
            else:
                (
                    isect_ids_unsorted,
                    gaussian_ids_unsorted,
                    isect_ids_sorted,
                    gaussian_ids_sorted,
                    tile_bins,
                ) = bin_and_sort_gaussians(
                    num_points,
                    num_intersects,
                    xys_b,
                    depths_b,
                    radii_b,
                    cum_tiles_hit,
                    tile_bounds,
                )

                if colors_b.shape[-1] == 3:
                    rasterize_fn = _C.rasterize_sum_forward
                else:
                    rasterize_fn = _C.nd_rasterize_sum_forward

                out_img, final_Ts, final_idx = rasterize_fn(
                    tile_bounds,
                    block,
                    img_size,
                    gaussian_ids_sorted,
                    tile_bins,
                    xys_b,
                    conics_b,
                    colors_b,
                    opacity_b,
                    background,
                )

            out_imgs.append(out_img)
            final_Ts_list.append(final_Ts)
            final_idx_list.append(final_idx)
            gaussian_ids_sorted_list.append(gaussian_ids_sorted)
            tile_bins_list.append(tile_bins)

        # Stack outputs
        out_imgs = torch.stack(out_imgs, dim=0)  # (B, H, W, C)

        # Save for backward
        ctx.img_width = img_width
        ctx.img_height = img_height
        ctx.BLOCK_H = BLOCK_H
        ctx.BLOCK_W = BLOCK_W
        ctx.batch_size = batch_size
        ctx.num_points = num_points
        ctx.num_intersects_list = num_intersects_list
        ctx.return_alpha = return_alpha

        # Save lists as separate tensors (we need them per-batch in backward)
        ctx.gaussian_ids_sorted_list = gaussian_ids_sorted_list
        ctx.tile_bins_list = tile_bins_list
        ctx.final_Ts_list = final_Ts_list
        ctx.final_idx_list = final_idx_list

        ctx.save_for_backward(
            xys,
            conics,
            colors,
            opacity,
            background,
        )

        if return_alpha:
            final_Ts_stacked = torch.stack(final_Ts_list, dim=0)
            out_alpha = 1 - final_Ts_stacked
            return out_imgs, out_alpha
        else:
            return out_imgs

    @staticmethod
    def backward(ctx, v_out_imgs, v_out_alpha=None):
        img_height = ctx.img_height
        img_width = ctx.img_width
        BLOCK_H = ctx.BLOCK_H
        BLOCK_W = ctx.BLOCK_W
        batch_size = ctx.batch_size
        num_points = ctx.num_points
        num_intersects_list = ctx.num_intersects_list

        (
            xys,
            conics,
            colors,
            opacity,
            background,
        ) = ctx.saved_tensors

        gaussian_ids_sorted_list = ctx.gaussian_ids_sorted_list
        tile_bins_list = ctx.tile_bins_list
        final_Ts_list = ctx.final_Ts_list
        final_idx_list = ctx.final_idx_list

        channels = colors.shape[-1]

        # Initialize gradients
        v_xy = torch.zeros_like(xys)
        v_conic = torch.zeros_like(conics)
        v_colors = torch.zeros_like(colors)
        v_opacity = torch.zeros_like(opacity)

        # Process each batch element
        for b in range(batch_size):
            num_intersects = num_intersects_list[b]

            if num_intersects < 1:
                continue

            xys_b = xys[b]
            conics_b = conics[b]
            colors_b = colors[b]
            opacity_b = opacity[b]
            v_out_img_b = v_out_imgs[b]

            gaussian_ids_sorted = gaussian_ids_sorted_list[b]
            tile_bins = tile_bins_list[b]
            final_Ts = final_Ts_list[b]
            final_idx = final_idx_list[b]

            if v_out_alpha is None:
                v_out_alpha_b = torch.zeros(img_height, img_width, device=xys.device)
            else:
                v_out_alpha_b = v_out_alpha[b]

            if colors_b.shape[-1] == 3:
                rasterize_fn = _C.rasterize_sum_backward
            else:
                rasterize_fn = _C.nd_rasterize_sum_backward

            v_xy_b, v_conic_b, v_colors_b, v_opacity_b = rasterize_fn(
                img_height,
                img_width,
                BLOCK_H,
                BLOCK_W,
                gaussian_ids_sorted,
                tile_bins,
                xys_b,
                conics_b,
                colors_b,
                opacity_b,
                background,
                final_Ts,
                final_idx,
                v_out_img_b,
                v_out_alpha_b,
            )

            v_xy[b] = v_xy_b
            v_conic[b] = v_conic_b
            v_colors[b] = v_colors_b
            v_opacity[b] = v_opacity_b

        return (
            v_xy,  # xys
            None,  # depths
            None,  # radii
            v_conic,  # conics
            None,  # num_tiles_hit
            v_colors,  # colors
            v_opacity,  # opacity
            None,  # batch_size
            None,  # num_points
            None,  # img_height
            None,  # img_width
            None,  # BLOCK_H
            None,  # BLOCK_W
            None,  # background
            None,  # return_alpha
        )


