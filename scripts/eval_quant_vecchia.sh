#!/bin/bash --login
# NOTE (new users): Adjust the SLURM directives below (constraint, cpus-per-task,
# mem, and log paths) for your cluster, or run locally via `bash scripts/eval_quant_vecchia.sh`.
# Both A100 (`--constraint=a100`) and V100 (`--constraint=v100`) GPUs are supported.
#SBATCH --job-name=hypergs_vecchia
#SBATCH --time=06:00:00
#SBATCH --constraint=a100
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# NOTE (new users): Output directory for SLURM stdout/stderr logs.
#SBATCH --output=logs/vecchia_%x_%j.out
#SBATCH --error=logs/vecchia_%x_%j.err
#
# Post-training quantization with Vecchia covariate entropy coding at 4, 6,
# and/or 8 bits for any HyperGS checkpoint and evaluation dataset.
#
# Usage:
#   bash scripts/eval_quant_vecchia.sh <checkpoint.pth> <dataset> [4|6|8|all] [extra args...]
#   sbatch scripts/eval_quant_vecchia.sh <checkpoint.pth> <dataset> [4|6|8|all] [extra args...]
#
# Supported datasets:
#   k400       -> cfgs/eval/k400_val_subset.yaml (256x256)
#   k400_full  -> cfgs/eval/k400_val.yaml        (256x256)
#   ssv2       -> cfgs/eval/ssv2_val.yaml        (256x256)
#   ucf101     -> cfgs/eval/ucf101_test.yaml     (256x256)
#   davis      -> cfgs/eval/davis.yaml           (256x256)
#   uvg        -> cfgs/eval/uvg.yaml             (256x256)
#   uvg480     -> cfgs/eval/uvg_640x480.yaml     (640x480 native render)
#
# Examples:
#   # Sweep 4, 6, and 8 bits on K400 (256 clips) with Vecchia covariate model
#   bash scripts/eval_quant_vecchia.sh save_v3/.../epoch-400.pth k400 all --max-videos 256
#
#   # Single 6-bit evaluation on UVG @ 640x480
#   bash scripts/eval_quant_vecchia.sh save_v3/.../epoch-400.pth uvg480 6
#
# Environment overrides:
#   COV=full|temporal|none   (default: full)

set -euo pipefail

CKPT="${1:?usage: scripts/eval_quant_vecchia.sh <checkpoint.pth> <dataset> [4|6|8|all] [extra args...]}"
DATASET="${2:?usage: scripts/eval_quant_vecchia.sh <checkpoint.pth> <dataset> [4|6|8|all] [extra args...]}"
BITS_ARG="${3:-all}"
shift $(( $# >= 3 ? 3 : $# ))

COV="${COV:-full}"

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

# NOTE (new users): Each cfgs/eval/*.yaml points to a split CSV under
# datasets/annotations/<dataset>/ whose cluster video paths should be remapped
# via `python tools/remap_annotation_paths.py` (see README.md).
EXTRA_DS_ARGS=()
case "${DATASET}" in
    k400)      OVERRIDE_CFG="cfgs/eval/k400_val_subset.yaml" ;;
    k400_full) OVERRIDE_CFG="cfgs/eval/k400_val.yaml" ;;
    ssv2)      OVERRIDE_CFG="cfgs/eval/ssv2_val.yaml" ;;
    ucf101)    OVERRIDE_CFG="cfgs/eval/ucf101_test.yaml" ;;
    davis)     OVERRIDE_CFG="cfgs/eval/davis.yaml" ;;
    uvg)       OVERRIDE_CFG="cfgs/eval/uvg.yaml" ;;
    uvg480)    OVERRIDE_CFG="cfgs/eval/uvg_640x480.yaml"; EXTRA_DS_ARGS+=(--render_size 640x480) ;;
    *)
        echo "ERROR: unknown dataset '${DATASET}' (valid: k400|k400_full|ssv2|ucf101|davis|uvg|uvg480)" >&2
        exit 1
        ;;
esac

case "${BITS_ARG}" in
    all) BITS_LIST=(4 6 8) ;;
    4|6|8) BITS_LIST=("${BITS_ARG}") ;;
    *)
        echo "ERROR: bits must be 4, 6, 8, or all (got '${BITS_ARG}')" >&2
        exit 1
        ;;
esac

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

RUN_TAG="$(basename "$(dirname "${CKPT}")")"
# NOTE (new users): Default Vecchia PTQ output directory (override with --output).
OUT_DIR="results_vecchia/${RUN_TAG}/${DATASET}"
mkdir -p "${OUT_DIR}"

for BITS in "${BITS_LIST[@]}"; do
    echo
    echo "============================================================"
    echo "  Vecchia PTQ | dataset=${DATASET} | ${BITS}-bit | covariates=${COV}"
    echo "  checkpoint  : ${CKPT}"
    echo "============================================================"
    python eval_quant_vecchia.py \
        --checkpoint "${CKPT}" \
        --override_cfg "${OVERRIDE_CFG}" \
        --bits "${BITS}" \
        --covariates "${COV}" \
        "${EXTRA_DS_ARGS[@]}" \
        --output "${OUT_DIR}/vecchia_${BITS}bit_cov_${COV}.json" \
        "$@"
done
