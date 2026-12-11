# HyperGS Pretrained Models (Model Zoo)

All released checkpoints are `hypernet_gaussian_v3` models (factorized spatio-temporal
encoder `enc2_dec4` with skip connections and adaptive covariance regularization) trained
from scratch on Kinetics-400 (`k400_train_25per_class.csv`) for 400 epochs using 8-frame
clips at `256×256`.

Each `.pth` checkpoint contains `model`, `cfg`, `epoch`, and `optimizer` so it can be used
directly for zero-shot evaluation, post-training quantization, or resuming training.

## Downloadable Checkpoints

| Model | Gaussians / Frame (`N`) | HyperNet Params | Training Config | DAVIS 256×256 (PSNR / SSIM) | UVG 256×256 (PSNR / SSIM) | K400 6-bit Vecchia PTQ (PSNR / SSIM / bpp) | Download |
| --- | :---: | :---: | --- | :---: | :---: | :---: | :---: |
| **HyperGS-500** | 500 | 47.32M | [`cfgs/..._500p_...yaml`](cfgs/hypernet_gaussian_v3_kinetics_b32_500p_ps16_enc2_dec4_skip_adaptive.yaml) | 25.42 / 0.6990 | 26.58 / 0.7185 | 27.41 / 0.7885 / 0.318 | [Google Drive](https://drive.google.com/file/d/1pjAryzU4YAGKWQGZIDir0GdjIhkk17TD/view?usp=drive_link) |
| **HyperGS-1000** | 1,000 | 47.70M | [`cfgs/..._1000p_...yaml`](cfgs/hypernet_gaussian_v3_kinetics_b32_1000p_ps16_enc2_dec4_skip_adaptive.yaml) | 27.36 / 0.7790 | 28.57 / 0.7948 | 29.61 / 0.8499 / 0.594 | [Google Drive](https://drive.google.com/file/d/1-IawU68S0v-Is2H3zpKdCKASFMcEwjYT/view?usp=drive_link) |
| **HyperGS-2000** | 2,000 | 48.47M | [`cfgs/..._2000p_...yaml`](cfgs/hypernet_gaussian_v3_kinetics_b32_2000p_ps16_enc2_dec4_skip_adaptive.yaml) | 28.90 / 0.8383 | 30.05 / 0.8471 | 31.26 / 0.8892 / 1.080 | [Google Drive](https://drive.google.com/file/d/1HhcjGETpmLNNh1Rl5nj0ecllk0903MK_/view?usp=drive_link) |
| **HyperGS-3000** | 3,000 | 49.24M | [`cfgs/..._3000p_...relaxed.yaml`](cfgs/hypernet_gaussian_v3_kinetics_b32_3000p_ps16_enc2_dec4_skip_adaptive_relaxed.yaml) | 29.65 / 0.8669 | 30.74 / 0.8703 | 31.97 / 0.9052 / 1.547 | [Google Drive](https://drive.google.com/file/d/16r5EON8m-K-AsOCw7dGpMJePtmtei6yR/view?usp=sharing) |

> **Notes:**
> - DAVIS and UVG numbers are zero-shot 256×256 evaluations (`--subsample 4 --source_fps 120` on UVG).
> - K400 Vecchia PTQ numbers are 6-bit residual quantization (`gaussianimage_residual`) with `--covariates full` over 256 clips from `k400_val_25per_class.csv`.

## Command-Line Download (`gdown`)

On a remote server or cluster, you can download checkpoints directly with [`gdown`](https://github.com/wkentaro/gdown) (`pip install gdown`):

```bash
mkdir -p checkpoints

# HyperGS-500 (N=500)
gdown --id 1pjAryzU4YAGKWQGZIDir0GdjIhkk17TD -O checkpoints/hypergs_500p_epoch400.pth

# HyperGS-1000 (N=1000)
gdown --id 1-IawU68S0v-Is2H3zpKdCKASFMcEwjYT -O checkpoints/hypergs_1000p_epoch400.pth

# HyperGS-2000 (N=2000)
gdown --id 1HhcjGETpmLNNh1Rl5nj0ecllk0903MK_ -O checkpoints/hypergs_2000p_epoch400.pth

# HyperGS-3000 (N=3000)
gdown --id 16r5EON8m-K-AsOCw7dGpMJePtmtei6yR -O checkpoints/hypergs_3000p_epoch400.pth
```

## Quick Evaluation & Post-Training Quantization

After remapping your dataset paths (see [`README.md`](README.md#data)), pass any downloaded checkpoint directly to `scripts/eval.sh` or `scripts/eval_quant_vecchia.sh`:

```bash
CKPT=checkpoints/hypergs_2000p_epoch400.pth

# Evaluate at 256x256
bash scripts/eval.sh "$CKPT" k400
bash scripts/eval.sh "$CKPT" ssv2
bash scripts/eval.sh "$CKPT" ucf101
bash scripts/eval.sh "$CKPT" davis
bash scripts/eval.sh "$CKPT" uvg --subsample 4 --source_fps 120

# Native high-resolution rendering
bash scripts/eval.sh "$CKPT" uvg --render_size 640x480 --subsample 4 --source_fps 120
bash scripts/eval.sh "$CKPT" davis --render_size 854x480

# Post-training quantization (4 / 6 / 8-bit Vecchia covariate coding)
bash scripts/eval_quant_vecchia.sh "$CKPT" k400 all --max-videos 256
```
