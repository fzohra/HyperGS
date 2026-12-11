#include "forward2d_batched.cuh"
#include "helpers.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <iostream>

namespace cg = cooperative_groups;

// Batched version of project_gaussians_2d_forward_kernel
// Each thread processes one (batch, point) pair
__global__ void project_gaussians_2d_batched_forward_kernel(
    const int batch_size,
    const int num_points,
    const float2* __restrict__ means2d,      // (B * N, 2) flattened
    const float3* __restrict__ L_elements,   // (B * N, 3) flattened
    const dim3 img_size,
    const dim3 tile_bounds,
    const float clip_thresh,
    float2* __restrict__ xys,                // (B * N, 2) flattened
    float* __restrict__ depths,              // (B * N) flattened
    int* __restrict__ radii,                 // (B * N) flattened
    float3* __restrict__ conics,             // (B * N, 3) flattened
    int32_t* __restrict__ num_tiles_hit      // (B * N) flattened
) {
    unsigned global_idx = cg::this_grid().thread_rank(); // global thread index
    int total_points = batch_size * num_points;
    
    if (global_idx >= total_points) {
        return;
    }
    
    // Compute batch index and point index within batch
    int batch_idx = global_idx / num_points;
    int point_idx = global_idx % num_points;
    
    // Initialize outputs
    radii[global_idx] = 0;
    num_tiles_hit[global_idx] = 0;

    // Retrieve the 2D Gaussian parameters for this batch/point
    float2 center = {0.5f * img_size.x * means2d[global_idx].x + 0.5f * img_size.x,
                     0.5f * img_size.y * means2d[global_idx].y + 0.5f * img_size.y};
    
    // L is packed row-wise: [l11, l21, l22]
    float l11 = L_elements[global_idx].x; // scale_x
    float l21 = L_elements[global_idx].y; // covariance_xy
    float l22 = L_elements[global_idx].z; // scale_y

    // Construct the 2x2 covariance matrix from L
    float3 cov2d = make_float3(l11*l11, l11*l21, l21*l21 + l22*l22);
    
    float3 conic;
    float radius;
    bool ok = compute_cov2d_bounds(cov2d, conic, radius);
    if (!ok)
        return; // zero determinant
    
    conics[global_idx] = conic;
    xys[global_idx] = center;
    radii[global_idx] = (int)radius;
    
    uint2 tile_min, tile_max;
    get_tile_bbox(center, radius, tile_bounds, tile_min, tile_max);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {
        return;
    }
    num_tiles_hit[global_idx] = tile_area;
    depths[global_idx] = 0.0f;
}

// Batched rasterize forward sum - processes one batch at a time
// but with batch-specific data pointers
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
) {
    auto block = cg::this_thread_block();
    int32_t tile_id =
        block.group_index().y * tile_bounds.x + block.group_index().x;
    unsigned i =
        block.group_index().y * block.group_dim().y + block.thread_index().y;
    unsigned j =
        block.group_index().x * block.group_dim().x + block.thread_index().x;

    float px = (float)j;
    float py = (float)i;
    int32_t pix_id = i * img_size.x + j;

    bool inside = (i < img_size.y && j < img_size.x);
    bool done = !inside;

    int2 range = tile_bins[tile_id];
    int num_batches = (range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ int32_t id_batch[BLOCK_SIZE];
    __shared__ float3 xy_opacity_batch[BLOCK_SIZE];
    __shared__ float3 conic_batch[BLOCK_SIZE];

    float T = 1.f;
    int cur_idx = 0;

    int tr = block.thread_rank();
    float3 pix_out = {0.f, 0.f, 0.f};
    
    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(done) >= BLOCK_SIZE) {
            break;
        }

        int batch_start = range.x + BLOCK_SIZE * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            int32_t g_id = gaussian_ids_sorted[idx];
            id_batch[tr] = g_id;
            const float2 xy = xys[g_id];
            const float opac = opacities[g_id];
            xy_opacity_batch[tr] = {xy.x, xy.y, opac};
            conic_batch[tr] = conics[g_id];
        }

        block.sync();

        int batch_size = min(BLOCK_SIZE, range.y - batch_start);
        for (int t = 0; (t < batch_size) && !done; ++t) {
            const float3 conic = conic_batch[t];
            const float3 xy_opac = xy_opacity_batch[t];
            const float opac = xy_opac.z;
            const float2 delta = {xy_opac.x - px, xy_opac.y - py};
            const float sigma = 0.5f * (conic.x * delta.x * delta.x +
                                        conic.z * delta.y * delta.y) +
                                conic.y * delta.x * delta.y;
            const float alpha = min(1.f, opac * __expf(-sigma));
            if (sigma < 0.f || alpha < 1.f / 255.f) {
                continue;
            }

            int32_t g = id_batch[t];
            const float vis = alpha;
            const float3 c = colors[g];
            pix_out.x = pix_out.x + c.x * vis;
            pix_out.y = pix_out.y + c.y * vis;
            pix_out.z = pix_out.z + c.z * vis;
            cur_idx = batch_start + t;
        }
        done = true;
    }

    if (inside) {
        final_Ts[pix_id] = T;
        final_index[pix_id] = cur_idx;
        float3 final_color;
        final_color.x = pix_out.x;
        final_color.y = pix_out.y;
        final_color.z = pix_out.z;
        out_img[pix_id] = final_color;
    }
}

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
) {
    int32_t tile_id = blockIdx.y * tile_bounds.x + blockIdx.x;
    unsigned i = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    float px = (float)j;
    float py = (float)i;
    int32_t pix_id = i * img_size.x + j;

    if (i >= img_size.y || j >= img_size.x) {
        return;
    }

    int2 range = tile_bins[tile_id];
    float T = 1.f;

    int idx;
    for (idx = range.x; idx < range.y; ++idx) {
        const int32_t g = gaussian_ids_sorted[idx];
        const float3 conic = conics[g];
        const float2 center = xys[g];
        const float2 delta = {center.x - px, center.y - py};

        const float sigma =
            0.5f * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y) +
            conic.y * delta.x * delta.y;
        if (sigma < 0.f) {
            continue;
        }
        const float opac = opacities[g];
        const float alpha = min(1.f, opac * __expf(-sigma));

        if (alpha < 1.f / 255.f) {
            continue;
        }
        
        const float vis = alpha;
        for (int c = 0; c < channels; ++c) {
            out_img[channels * pix_id + c] += colors[channels * g + c] * vis;
        }
    }
    final_Ts[pix_id] = T;
    final_index[pix_id] = (idx == range.y) ? idx - 1 : idx;
}


