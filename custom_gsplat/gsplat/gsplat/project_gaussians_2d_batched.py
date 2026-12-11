"""Python bindings for batched 2D gaussian projection"""

from typing import Tuple

from jaxtyping import Float
from torch import Tensor
from torch.autograd import Function

import gsplat.cuda as _C


def project_gaussians_2d_batched(
    means2d: Float[Tensor, "batch num_points 2"],
    L_elements: Float[Tensor, "batch num_points 3"],
    img_height: int,
    img_width: int,
    tile_bounds: Tuple[int, int, int],
    clip_thresh: float = 0.01,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Batched version of project_gaussians_2d for processing multiple images in parallel.

    Note:
        This function is differentiable w.r.t the means2d and L_elements inputs.

    Args:
       means2d (Tensor): 2D positions of gaussians, shape (B, N, 2)
       L_elements (Tensor): Cholesky decomposition elements, shape (B, N, 3)
       img_height (int): height of the rendered image.
       img_width (int): width of the rendered image.
       tile_bounds (Tuple): tile dimensions as a len 3 tuple (tiles.x , tiles.y, 1).
       clip_thresh (float): minimum z depth threshold.

    Returns:
        A tuple of {Tensor, Tensor, Tensor, Tensor, Tensor}:

        - **xys** (Tensor): x,y locations of 2D gaussian projections, shape (B, N, 2)
        - **depths** (Tensor): z depth of gaussians (always 0 for 2D), shape (B, N)
        - **radii** (Tensor): radii of 2D gaussian projections, shape (B, N)
        - **conics** (Tensor): conic parameters for 2D gaussian, shape (B, N, 3)
        - **num_tiles_hit** (Tensor): number of tiles hit per gaussian, shape (B, N)
    """
    assert means2d.ndim == 3 and means2d.shape[-1] == 2, \
        f"means2d must have shape (B, N, 2), got {means2d.shape}"
    assert L_elements.ndim == 3 and L_elements.shape[-1] == 3, \
        f"L_elements must have shape (B, N, 3), got {L_elements.shape}"
    assert means2d.shape[0] == L_elements.shape[0], \
        f"Batch size mismatch: means2d {means2d.shape[0]} vs L_elements {L_elements.shape[0]}"
    assert means2d.shape[1] == L_elements.shape[1], \
        f"Num points mismatch: means2d {means2d.shape[1]} vs L_elements {L_elements.shape[1]}"

    batch_size = means2d.shape[0]
    num_points = means2d.shape[1]

    return _ProjectGaussians2dBatched.apply(
        means2d.contiguous(),
        L_elements.contiguous(),
        batch_size,
        num_points,
        img_height,
        img_width,
        tile_bounds,
        clip_thresh,
    )


class _ProjectGaussians2dBatched(Function):
    """Batched project 2D gaussians."""

    @staticmethod
    def forward(
        ctx,
        means2d: Float[Tensor, "batch num_points 2"],
        L_elements: Float[Tensor, "batch num_points 3"],
        batch_size: int,
        num_points: int,
        img_height: int,
        img_width: int,
        tile_bounds: Tuple[int, int, int],
        clip_thresh: float = 0.01,
    ):
        # Flatten batch and num_points dimensions for CUDA kernel
        means2d_flat = means2d.view(-1, 2)  # (B*N, 2)
        L_elements_flat = L_elements.view(-1, 3)  # (B*N, 3)

        (
            xys_flat,
            depths_flat,
            radii_flat,
            conics_flat,
            num_tiles_hit_flat,
        ) = _C.project_gaussians_2d_batched_forward(
            batch_size,
            num_points,
            means2d_flat,
            L_elements_flat,
            img_height,
            img_width,
            tile_bounds,
            clip_thresh,
        )

        # Reshape outputs back to batched format
        xys = xys_flat.view(batch_size, num_points, 2)
        depths = depths_flat.view(batch_size, num_points)
        radii = radii_flat.view(batch_size, num_points)
        conics = conics_flat.view(batch_size, num_points, 3)
        num_tiles_hit = num_tiles_hit_flat.view(batch_size, num_points)

        # Save for backward
        ctx.batch_size = batch_size
        ctx.num_points = num_points
        ctx.img_height = img_height
        ctx.img_width = img_width

        ctx.save_for_backward(
            means2d,
            L_elements,
            radii_flat,
            conics_flat,
        )

        return (xys, depths, radii, conics, num_tiles_hit)

    @staticmethod
    def backward(ctx, v_xys, v_depths, v_radii, v_conics, v_num_tiles_hit):
        (
            means2d,
            L_elements,
            radii_flat,
            conics_flat,
        ) = ctx.saved_tensors

        batch_size = ctx.batch_size
        num_points = ctx.num_points

        # Flatten inputs for backward CUDA kernel
        means2d_flat = means2d.view(-1, 2)
        L_elements_flat = L_elements.view(-1, 3)
        v_xys_flat = v_xys.view(-1, 2)
        v_depths_flat = v_depths.view(-1)
        v_conics_flat = v_conics.view(-1, 3)

        (v_cov2d_flat, v_mean2d_flat, v_L_elements_flat) = _C.project_gaussians_2d_batched_backward(
            batch_size,
            num_points,
            means2d_flat,
            L_elements_flat,
            ctx.img_height,
            ctx.img_width,
            radii_flat,
            conics_flat,
            v_xys_flat,
            v_depths_flat,
            v_conics_flat,
        )

        # Reshape gradients back to batched format
        v_mean2d = v_mean2d_flat.view(batch_size, num_points, 2)
        v_L_elements = v_L_elements_flat.view(batch_size, num_points, 3)

        return (
            v_mean2d,
            v_L_elements,
            None,  # batch_size
            None,  # num_points
            None,  # img_height
            None,  # img_width
            None,  # tile_bounds
            None,  # clip_thresh
        )


