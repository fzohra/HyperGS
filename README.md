# HyperGS: Fast and Generalizable Gaussian Video Representation

**AAAI 2027** · [Paper (arXiv)](https://arxiv.org/abs/2607.11500) · [PDF](https://arxiv.org/pdf/2607.11500) · [Model Zoo](MODEL_ZOO.md)

*Fatimah Zohra, Chen Zhao, Shuming Liu, Yahya Al Malallah, Bernard Ghanem*

A transformer based feed-forward network (`hypernet_gaussian_v3`) that predicts per-frame 2D Gaussian
representations of a video clip in a single forward pass.
Rendering uses a self-contained, customized, batched 2D Gaussian rasterizer
(`custom_gsplat/gsplat/`).

This release provides everything needed to:
- set up the environment and build the vendored CUDA rasterizer,
- train models for any Gaussian count `N` (with exact configs for `N ∈ {250, 500, 750, 1000, 2000, 3000}` and `--num-points <N>` override for arbitrary `N`),
- evaluate on **Kinetics-400**, **Something-Something v2**, **UCF-101**, **DAVIS**, and **UVG** (at 256×256, native higher-resolution rendering, and patch-grid encoding), and
- run **post-training quantization** with the **Vecchia covariate** entropy coder at **4 / 6 / 8 bits**.

## Repository Layout

| Path | Contents |
| --- | --- |
| `MODEL_ZOO.md` | Downloadable pretrained checkpoints (`N ∈ {500, 1000, 2000, 3000}`) with Google Drive links |
| `run_trainer.py` | Training entry point (`--cfg <yaml> [--num-points N]`) |
| `eval_video.py` | Unified evaluation for `k400`, `ssv2`, `ucf101`, `davis`, `uvg` (256×256, `--render_size`, `--patch_grid`, LPIPS/rFID/temporal metrics) |
| `run_eval.py` | Distributed dataset evaluator using `cfgs/eval/*.yaml` overrides |
| `eval_quant_vecchia.py` | Post-training quantization (4/6/8-bit residual coding) with Vecchia covariate ANS entropy coding |
| `scripts/train.sh` | 4-node × 1-GPU SLURM launcher to train any `N=` Gaussian model |
| `scripts/eval.sh` | Single-node / SLURM launcher to evaluate on `k400`, `ssv2`, `ucf101`, `davis`, `uvg` |
| `scripts/eval_quant_vecchia.sh` | Single-node / SLURM launcher for 4/6/8-bit Vecchia covariate quantization |
| `scripts/download_davis_fullres.sh` | Helper to download DAVIS 2017 / 2016 full-resolution frames |
| `models/`, `trainers/`, `datasets/`, `utils/` | `hypernet_gaussian_v3`, Gaussian renderer (`models/hyponets/gaussian_net.py`), trainer, dataloaders, and Vecchia covariate codec (`utils/vecchia_codec.py`, `utils/hyper2dgs_compression.py`) |
| `custom_gsplat/gsplat/` | Vendored, modified `gsplat` (2D scale-rot / Cholesky Gaussians, additive rasterization, batched kernels) |
| `cfgs/` | 6 primary training configs (`N ∈ {250, 500, 750, 1000, 2000, 3000}`) and dataset eval configs in `cfgs/eval/` |
| `datasets/annotations/` | Train/val/test split CSVs for K400, SSv2, UCF-101, DAVIS, and UVG |
| `tools/remap_annotation_paths.py` | Rewrite dataset path prefixes in annotation CSVs for your machine |

## Quickstart (Reproducing Paper Results)

1. **Create the conda environment** (`gihnerv.yaml`) and **build `custom_gsplat/gsplat`** in place (see [Environment](#environment)).
2. **Remap the dataset CSV prefixes** under `datasets/annotations/` to your local dataset directories using `tools/remap_annotation_paths.py` (see [Data](#data)).
3. **Train from scratch** on **4 nodes × 1 GPU each** via `sbatch scripts/train.sh <N>` (see [Training](#training-any-n-gaussian-model)), **or download pretrained checkpoints** from [`MODEL_ZOO.md`](MODEL_ZOO.md).
4. **Evaluate** on `k400`, `ssv2`, `ucf101`, `davis`, or `uvg` via `sbatch scripts/eval.sh` (or `bash scripts/eval.sh`).
5. **Run 4 / 6 / 8-bit Vecchia covariate PTQ** via `sbatch scripts/eval_quant_vecchia.sh` (or `bash scripts/eval_quant_vecchia.sh`).

## Environment

Tested with Python 3.10, PyTorch 2.6.0 + CUDA 12.4, GCC 11.3, on A100 / V100 GPUs.

```bash
conda env create -f gihnerv.yaml      # creates env "gihnerv"
conda activate gihnerv
```

### Build the vendored `custom_gsplat` CUDA extension

All Python modules import `gsplat` directly from the local `custom_gsplat/gsplat/`
directory inside this repository. Build the CUDA extension **in place** rather than
installing upstream `gsplat`:

```bash
# On SLURM clusters with environment modules (run on a GPU node with CUDA 12.4 + GCC 11.3):
#   module load gcc/11.3.0 cuda/12.4.1
cd custom_gsplat/gsplat
# Optionally set TORCH_CUDA_ARCH_LIST="7.0;8.0" to build a single binary for both V100 & A100
python setup.py build_ext --inplace    # produces gsplat/csrc.so
cd ../..
python -c "import models.hyponets.gaussian_net, gsplat; print('gsplat OK:', gsplat.__file__)"
```

If no prebuilt `csrc.so` is present, `gsplat` falls back to JIT compilation on first
import (requires `nvcc` on `PATH`).

### Weights & Biases (optional)

```bash
cp wandb.yaml.example wandb.yaml       # fill in entity / project / api_key
```

Pass `-w` / `--wandb-upload` to `run_trainer.py` (or `scripts/train.sh`) to enable logging.
`wandb.yaml` is git-ignored.

## Data

All commands are run from the repository root.

| Dataset | Used for | Annotation CSV(s) |
| --- | --- | --- |
| Kinetics-400 | training + eval | `datasets/annotations/k400/k400_{train,val}_25per_class.csv`, `k400_val_full.csv` |
| Something-Something v2 | zero-shot eval | `datasets/annotations/ssv2/ssv2_{train,val}.csv` |
| UCF-101 | zero-shot eval | `datasets/annotations/ucf101/ucf101_{train,test}.csv` |
| DAVIS 2016 / 2017 | zero-shot eval | `datasets/annotations/davis/davis.csv` |
| UVG (1080p, 120 fps) | zero-shot eval | `datasets/annotations/uvg/uvg.csv` |

Each annotation CSV stores one absolute video (or frame-directory) path per line.
Before training or evaluating on a new machine, inspect the existing root prefix in each
CSV (e.g. `head -n 1 datasets/annotations/<dataset>/*.csv`) and rewrite it to your local
dataset directory using `tools/remap_annotation_paths.py` (pass `--dry-run` first to
preview the changes). Every user-modifiable path in `cfgs/*.yaml`, `cfgs/eval/*.yaml`,
`scripts/*.sh`, and `eval_video.py` is also marked with a `# NOTE (new users):` comment.

```bash
# General usage: replace <OLD_DATASET_ROOT> (from the CSV) with your local dataset path
python tools/remap_annotation_paths.py \
    --old /existing/prefix/in/csv --new /path/to/your/dataset \
    datasets/annotations/<dataset>/*.csv

# Example for each dataset (replace /old/path/to/... with the prefix in the corresponding CSV):
python tools/remap_annotation_paths.py \
    --old /old/path/to/Kinetics-400 --new /path/to/Kinetics-400 \
    datasets/annotations/k400/*.csv

python tools/remap_annotation_paths.py \
    --old /old/path/to/ssv2/videos --new /path/to/ssv2/videos \
    datasets/annotations/ssv2/*.csv

python tools/remap_annotation_paths.py \
    --old /old/path/to/ucf101 --new /path/to/ucf101 \
    datasets/annotations/ucf101/*.csv

python tools/remap_annotation_paths.py \
    --old /old/path/to/DAVIS --new /path/to/DAVIS \
    datasets/annotations/davis/*.csv

python tools/remap_annotation_paths.py \
    --old /old/path/to/UVG --new /path/to/UVG \
    datasets/annotations/uvg/*.csv
```

To download DAVIS full-resolution frames directly:

```bash
bash scripts/download_davis_fullres.sh ./data/DAVIS         # DAVIS 2017 Full-Resolution
bash scripts/download_davis_fullres.sh ./data/DAVIS --2016  # DAVIS 2016 1080p
```

## Training (Any `N=` Gaussian Model)

Primary paper configs are provided under `cfgs/` for `N ∈ {250, 500, 750, 1000, 2000, 3000}`
Gaussians per frame (8-frame clips, 256×256, factorized ST encoder + 4-layer decoder with
skip connections, adaptive covariance regularization, FP16 AMP, and `allow_tf32: false` for
cross-GPU reproducibility).

**Distributed setup:** Training always uses **4 nodes with 1 GPU per node** (`--nodes=4`,
`--ntasks-per-node=1`, `--gpus-per-node=1`, world size = 4, global `batch_size = 32` ->
8 clips per GPU). `scripts/train.sh` enforces this 4-node × 1-GPU topology by default and
automatically activates the `gihnerv` conda environment (override with `CONDA_ENV=...`).

You can train any of the 6 preset counts **or any arbitrary `N`** via SLURM:

```bash
# Train any preset N in {250, 500, 750, 1000, 2000, 3000} (4 nodes x 1 GPU each)
sbatch scripts/train.sh 500
sbatch scripts/train.sh 1000
sbatch scripts/train.sh 2000
sbatch scripts/train.sh 3000 --wandb-upload

# Train any custom Gaussian count (e.g. N=1500 or N=4000; automatically updates
# gaussian_net.num_points, num_token_layer, and save_path)
sbatch scripts/train.sh 1500
sbatch scripts/train.sh 4000 --save-path save_v3/hypergs_4000p

# Quick 1-epoch verification run (4 nodes x 1 GPU each)
sbatch scripts/train.sh 250 --max-epoch 1 --save-path save_v3/smoke_250p
```

> **Notes:**
> - For `N ≥ 3000`, `scripts/train.sh` starts from the relaxed adaptive regularization
>   config (`cfgs/hypernet_gaussian_v3_kinetics_b32_3000p_ps16_enc2_dec4_skip_adaptive_relaxed.yaml`).
> - Adjust `#SBATCH --constraint` (e.g. `a100` or `v100`) and `--cpus-per-task` in
>   `scripts/train.sh` for your SLURM cluster.
> - For local single-GPU debugging only, you can bypass the 4-node check with
>   `ALLOW_NON_4NODE=1 bash scripts/train.sh 250 --max-epoch 1 --save-path save_v3/debug`.

## Pretrained Models

Pretrained checkpoints for `N ∈ {500, 1000, 2000, 3000}` Gaussians/frame (trained 400 epochs on Kinetics-400) are available for download in [`MODEL_ZOO.md`](MODEL_ZOO.md) with Google Drive links and `gdown` commands.

## Dataset Evaluation (K400, SSv2, UCF-101, DAVIS, UVG)

HyperGS encodes every 8-frame clip at `256×256` and rasterizes the predicted 2D
Gaussians **natively** at any target `--render_size`, or tiles high-resolution frames
into a `--patch_grid` of `256×256` patches.

Use `scripts/eval.sh` (runs locally with `bash` or on SLURM with `sbatch`) for any of the
five datasets (`k400`, `ssv2`, `ucf101`, `davis`, `uvg`):

```bash
CKPT=save_v3/hypernet_gaussian_v3_kinetics_f8_bs32_ps16_dim768_2000p_enc2_dec4_skip_adaptive_reg/epoch-400.pth

# 256×256 evaluation on all five datasets
bash scripts/eval.sh "$CKPT" k400
bash scripts/eval.sh "$CKPT" ssv2
bash scripts/eval.sh "$CKPT" ucf101
bash scripts/eval.sh "$CKPT" davis
bash scripts/eval.sh "$CKPT" uvg --subsample 4 --source_fps 120

# Add perceptual (LPIPS, rFID) and temporal-consistency metrics
bash scripts/eval.sh "$CKPT" k400 --lpips --rfid --temporal_metrics

# Native higher-resolution Gaussian rendering
bash scripts/eval.sh "$CKPT" uvg   --render_size 640x480
bash scripts/eval.sh "$CKPT" davis --render_size 854x480
bash scripts/eval.sh "$CKPT" uvg   --render_size 1280x720 --subsample 4
bash scripts/eval.sh "$CKPT" davis --render_size 1280x720 --data_path /path/to/DAVIS/JPEGImages/1080p

# Patch-grid encoding at higher resolution
bash scripts/eval.sh "$CKPT" uvg   --render_size 1280x720 --subsample 4 --patch_grid 5x5 --patch_overlap 16
bash scripts/eval.sh "$CKPT" davis --render_size 854x480 --patch_grid 7x4 --patch_overlap 16
```

You can also run `eval_video.py` directly (e.g. on an arbitrary `--video` file or
`--video_dir` folder) or use `run_eval.py` for multi-GPU distributed evaluation with any
`cfgs/eval/*.yaml`:

```bash
python run_eval.py \
    --cfg cfgs/hypernet_gaussian_v3_kinetics_b32_2000p_ps16_enc2_dec4_skip_adaptive.yaml \
    --override_cfg cfgs/eval/ssv2_val.yaml \
    --checkpoint_path "$CKPT"
```

## Post-Training Quantization (Vecchia Covariate Approach, 4 / 6 / 8 Bits)

Predicted per-frame Gaussians can be compressed post-training (no retraining required)
using an intra-coded anchor frame (`t = 0`) plus closed-loop P-frame residual quantization
(`t = 1..T-1`) entropy-coded with ANS under the **Vecchia GP covariate** conditional model
(`--covariates full`, `utils/vecchia_codec.py`, `eval_quant_vecchia.py`).

Three residual quantization bit-width presets are built in:

| `--bits` | Preset name | Residual bit depths `(xyz, scaling, rotation, color)` |
| --- | --- | --- |
| `4` | `gaussianimage_residual_lite` | `(6, 4, 4, 4)` |
| `6` | `gaussianimage_residual` | `(8, 6, 6, 6)` |
| `8` | `gaussianimage_residual_8bit` | `(10, 8, 8, 8)` |

Sweep all three bit depths (`4`, `6`, `8`) or run a single precision with
`scripts/eval_quant_vecchia.sh`:

```bash
CKPT=save_v3/hypernet_gaussian_v3_kinetics_f8_bs32_ps16_dim768_2000p_enc2_dec4_skip_adaptive_reg/epoch-400.pth

# Sweep 4, 6, and 8 bits on K400 (256 clips) with Vecchia covariate model
bash scripts/eval_quant_vecchia.sh "$CKPT" k400 all --max-videos 256

# Sweep 4, 6, and 8 bits on SSv2, UCF-101, DAVIS, or UVG (256x256 or 640x480)
bash scripts/eval_quant_vecchia.sh "$CKPT" ssv2   all --max-videos 256
bash scripts/eval_quant_vecchia.sh "$CKPT" ucf101 all --max-videos 256
bash scripts/eval_quant_vecchia.sh "$CKPT" davis  all
bash scripts/eval_quant_vecchia.sh "$CKPT" uvg480 all

# Run a single bit-width (4, 6, or 8) via SLURM
sbatch scripts/eval_quant_vecchia.sh "$CKPT" k400 6 --max-videos 256
```

Or call `eval_quant_vecchia.py` directly (supports `--verify-baseline` to assert
bit-identical reconstruction against the empirical Categorical ANS baseline):

```bash
python eval_quant_vecchia.py \
    --checkpoint "$CKPT" \
    --override_cfg cfgs/eval/k400_val_subset.yaml \
    --bits 6 --covariates full --neighbors 8 --groups 16 --ordering maxmin \
    --max-videos 256 --verify-baseline \
    --output results_vecchia/k400_6bit_cov_full.json
```

## Citation

If you find HyperGS useful in your research, please cite our paper ([arXiv:2607.11500](https://arxiv.org/abs/2607.11500)):

```bibtex
@inproceedings{zohra2027hypergs,
  title     = {HyperGS: Fast and Generalizable Gaussian Video Representation},
  author    = {Zohra, Fatimah and Zhao, Chen and Liu, Shuming and Al Malallah, Yahya and Ghanem, Bernard},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

Built on [Trans-INR](https://github.com/yinboc/trans-inr) (Chen & Wang, ECCV 2022) and
[gsplat](https://github.com/nerfstudio-project/gsplat) /
[GaussianImage](https://github.com/Xinjie-Q/GaussianImage).
