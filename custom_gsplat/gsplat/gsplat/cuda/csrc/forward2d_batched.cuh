#ifndef GSPLAT_CUDA_FORWARD2D_BATCHED_CUH
#define GSPLAT_CUDA_FORWARD2D_BATCHED_CUH

#include "cuda_runtime.h"
#include "config.h"

// Batched version of project_gaussians_2d_forward_kernel
// Processes B batches * N points in parallel
__global__ void project_gaussians_2d_batched_forward_kernel(
    const int batch_size,
    const int num_points,
    const float2* __restrict__ means2d,      // (B, N, 2) flattened
    const float3* __restrict__ L_elements,   // (B, N, 3) flattened
    const dim3 img_size,
    const dim3 tile_bounds,
    const float clip_thresh,
    float2* __restrict__ xys,                // (B, N, 2) flattened
    float* __restrict__ depths,              // (B, N) flattened
    int* __restrict__ radii,                 // (B, N) flattened
    float3* __restrict__ conics,             // (B, N, 3) flattened
    int32_t* __restrict__ num_tiles_hit      // (B, N) flattened
);

// Batched version of rasterize_forward_sum kernel
// Each block processes one tile for one batch element
__global__ void rasterize_batched_forward_sum(
    const int batch_idx,
    const int num_points,
    const dim3 tile_bounds,
    const dim3 img_size,
    const int32_t* __restrict__ gaussian_ids_sorted,
    const int2* __restrict__ tile_bins,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ colors,
    const float* __restrict__ opacities,
    float* __restrict__ final_Ts,
    int* __restrict__ final_index,
    float3* __restrict__ out_img,
    const float3& __restrict__ background
);

// N-dimensional batched rasterize forward sum
__global__ void nd_rasterize_batched_forward_sum(
    const int batch_idx,
    const int num_points,
    const dim3 tile_bounds,
    const dim3 img_size,
    const unsigned channels,
    const int32_t* __restrict__ gaussian_ids_sorted,
    const int2* __restrict__ tile_bins,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float* __restrict__ colors,
    const float* __restrict__ opacities,
    float* __restrict__ final_Ts,
    int* __restrict__ final_index,
    float* __restrict__ out_img,
    const float* __restrict__ background
);

#endif // GSPLAT_CUDA_FORWARD2D_BATCHED_CUH


