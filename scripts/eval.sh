#!/bin/bash --login
# NOTE (new users): Adjust the SLURM directives below (constraint, cpus-per-task,
# mem, and log paths) for your cluster, or run locally via `bash scripts/eval.sh`.
# Both A100 (`--constraint=a100`) and V100 (`--constraint=v100`) GPUs are supported.
#SBATCH --job-name=hypergs_eval
#SBATCH --time=4:00:00
#SBATCH --constraint=a100
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# NOTE (new users): Output directory for SLURM stdout/stderr logs.
#SBATCH --output=logs/eval_%x_%j.out
#SBATCH --error=logs/eval_%x_%j.err
#
# Evaluate a HyperGS checkpoint on K400, SSv2, UCF-101, DAVIS, or UVG.
#
# Usage:
#   bash scripts/eval.sh <checkpoint.pth> <dataset> [extra eval_video.py args...]
#   sbatch scripts/eval.sh <checkpoint.pth> <dataset> [extra eval_video.py args...]
#
# Supported datasets: k400 | ssv2 | ucf101 | davis | uvg
#
# Examples:
#   # 256x256 evaluation
#   bash scripts/eval.sh save_v3/.../epoch-400.pth k400
#   bash scripts/eval.sh save_v3/.../epoch-400.pth ssv2
#   bash scripts/eval.sh save_v3/.../epoch-400.pth ucf101
#   bash scripts/eval.sh save_v3/.../epoch-400.pth davis
#   bash scripts/eval.sh save_v3/.../epoch-400.pth uvg --subsample 4 --source_fps 120
#
#   # Higher-resolution native Gaussian rendering
#   bash scripts/eval.sh save_v3/.../epoch-400.pth uvg --render_size 640x480
#   bash scripts/eval.sh save_v3/.../epoch-400.pth davis --render_size 854x480
#   bash scripts/eval.sh save_v3/.../epoch-400.pth uvg --render_size 1280x720 --subsample 4
#
#   # Patch-grid encoding at high resolution
#   bash scripts/eval.sh save_v3/.../epoch-400.pth uvg --render_size 1280x720 --subsample 4 --patch_grid 5x5 --patch_overlap 16
#
#   # Include perceptual (LPIPS, rFID) and temporal metrics
#   bash scripts/eval.sh save_v3/.../epoch-400.pth k400 --lpips --rfid --temporal_metrics

set -euo pipefail

CKPT="${1:?usage: scripts/eval.sh <checkpoint.pth> <k400|ssv2|ucf101|davis|uvg> [extra args...]}"
DATASET="${2:?usage: scripts/eval.sh <checkpoint.pth> <k400|ssv2|ucf101|davis|uvg> [extra args...]}"
shift 2

case "${DATASET}" in
    k400|ssv2|ucf101)
        DEFAULT_ARGS=(--batch_size 16)
        ;;
    davis|uvg)
        DEFAULT_ARGS=(--eval_batch_size 1)
        ;;
    *)
        echo "ERROR: unknown dataset '${DATASET}' (valid: k400|ssv2|ucf101|davis|uvg)" >&2
        exit 1
        ;;
esac

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs

# NOTE (new users): Set CONDA_ENV if you named your conda environment something other than "gihnerv".
CONDA_ENV="${CONDA_ENV:-gihnerv}"
if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
fi
if command -v module >/dev/null 2>&1; then
    module load gcc/11.3.0 2>/dev/null || true
    module load cuda/12.4.1 2>/dev/null || true
fi

if [ ! -f "${CKPT}" ]; then
    echo "ERROR: checkpoint not found: ${CKPT}" >&2
    exit 1
fi

RUN_TAG="$(basename "$(dirname "${CKPT}")")"
# NOTE (new users): Default evaluation output directory (override with --output_dir / --results_json).
OUT_DIR="results_eval/${RUN_TAG}/${DATASET}"
mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "  HyperGS Eval | dataset=${DATASET}"
echo "  checkpoint : ${CKPT}"
echo "  extra args : $*"
echo "============================================================"

python eval_video.py \
    --checkpoint "${CKPT}" \
    --dataset "${DATASET}" \
    "${DEFAULT_ARGS[@]}" \
    --output_dir "${OUT_DIR}" \
    --results_json "${OUT_DIR}/metrics.json" \
    "$@"
