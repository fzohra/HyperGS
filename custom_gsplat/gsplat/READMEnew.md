# Custom `gsplat`: Library Summary

## Purpose
The **custom `gsplat` library** is a modified version of the standard `gsplat` Gaussian splatting library, specifically tailored for **2D image representation** using Gaussian primitives. Unlike standard 3D Gaussian splatting (designed for novel view synthesis), this library is optimized for:

* **2D Gaussian parameterization:** Gaussians operate directly in 2D image space.
* **Cholesky decomposition:** Covariances are parameterized via lower-triangular matrices to guarantee positive semi-definiteness.
* **Additive blending:** Uses `rasterize_sum` instead of alpha compositing for direct color accumulation.
* **Batched processing:** Enables training on multiple images in parallel.

---

## Core Components

| Component | Non-Batched Function | Batched Function |
| :--- | :--- | :--- |
| **Projection** | `project_gaussians_2d` | `project_gaussians_2d_batched` |
| **Rasterization** | `rasterize_gaussians_sum` | `rasterize_gaussians_sum_batched` |
| **CUDA Forward** | `foward2d.cu` | `forward2d_batched.cu` |
| **CUDA Backward** | `backward2d.cu` | `backward2d_batched.cu` |

---

## Functional Breakdown

### 1. Projection Stage (`project_gaussians_2d_*`)
Transforms raw Gaussian parameters into tile-based rendering data.

* **Inputs:**
    * `means2d`: 2D positions in normalized coordinates $[-1, 1]^2$.
    * `L_elements`: Cholesky factors $(L_{11}, L_{21}, L_{22})$ defining covariance.

* **Processing Logic:**
    The system calculates pixel coordinates and covariance matrices using the following formulations:

    $$\text{Center} = 0.5 \times \text{img\_size} \times \text{means2d} + 0.5 \times \text{img\_size}$$

    $$\Sigma = L L^T = \begin{bmatrix} L_{11}^2 & L_{11}L_{21} \\ L_{11}L_{21} & L_{21}^2 + L_{22}^2 \end{bmatrix}$$

    $$\text{Conic} = \Sigma^{-1} \quad (\text{Inverse Covariance})$$

    $$\text{Radius} = 3\sigma \quad (\text{Bounding Box})$$

* **Output:** Returns `xys`, `conics`, `radii`, and `num_tiles_hit` for each Gaussian.

### 2. Rasterization Stage (`rasterize_gaussians_sum_*`)
Renders Gaussians to pixels using additive blending.

* **Tile-based sorting:** Gaussians are binned based on which $16 \times 16$ tiles they overlap.
* **Per-tile rendering:** Each tile processes its specific Gaussians in depth order.
* **Additive blending:** Colors accumulate additively rather than occluding one another.
    $$\text{Color} = \sum (\alpha_i \times c_i)$$


| Type | Formula | Application |
| :--- | :--- | :--- |
| **Additive** | $C = \sum(\alpha_i \times c_i)$ | **Image Representation:** Colors sum directly; Gaussians superimpose to build intensity. |
| **Alpha Comp** | $C = \alpha_1 c_1 + (1-\alpha_1)\alpha_2 c_2 + \dots$ | **3D Geometry:** Colors occlude one another based on depth/opacity. |

---

## How Batched Processing Works

### Projection (Fully Parallelized)
1.  **Input:** Takes $(B, N, 2)$ for `means2d` and $(B, N, 3)$ for `L_elements`.
2.  **Flattening:** Data is flattened to $(B \times N, \dots)$.
3.  **Kernel Execution:** A CUDA kernel launches 1 thread per Gaussian. Each thread processes independently using a global index.
4.  **Reshape:** Outputs are reshaped back to $(B, N, \dots)$.

> **Key Insight:** Flattening does not mix batches because each thread only accesses its own distinct global index.

### Rasterization (Per-Batch Loop)
While projection is fully parallel, rasterization requires an iterative approach due to dynamic sorting requirements.

```python
for b in range(batch_size):
    # 1. Extract batch b's data
    xys_b, conics_b, colors_b = ... 
    
    # 2. Bin & sort Gaussians into tiles (per-batch)
    # This creates variable-length sorted lists specific to this image
    gaussian_ids_sorted, tile_bins = bin_and_sort_gaussians(...)
    
    # 3. Rasterize using CUDA
    out_img_b = rasterize_sum_forward(...)
```

```
┌─────────────────────────────────────────────────────────────────┐
│                          INPUT                                  │
│   means2d: (B, N, 2)     L_elements: (B, N, 3)                  │
│   colors: (B, N, C)      opacities: (B, N, 1)                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PROJECTION KERNEL                            │
│   project_gaussians_2d_batched_forward_kernel                   │
│   • 1 thread per Gaussian (B×N threads total)                   │
│   • Compute pixel center, covariance, conic, radius             │
│   • Determine tile coverage                                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
              xys, conics, radii, num_tiles_hit (B, N, ...)
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    BINNING & SORTING                            │
│   bin_and_sort_gaussians (per batch)                            │
│   • Compute cumulative tile intersections                       │
│   • Sort Gaussians by tile ID + depth                           │
│   • Create tile_bins lookup table                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   RASTERIZATION KERNEL                          │
│   rasterize_sum_forward / nd_rasterize_sum_forward              │
│   • 1 thread block per tile (16×16 threads per pixel)           │
│   • Load Gaussians for this tile                                │
│   • Evaluate Gaussian weight at each pixel                      │
│   • Accumulate: pixel_color += α × exp(-σ) × gaussian_color     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                          OUTPUT                                 │
│   out_imgs: (B, H, W, C)                                        │
└─────────────────────────────────────────────────────────────────┘
```

