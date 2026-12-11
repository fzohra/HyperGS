#!/bin/bash --login
# NOTE (new users): Adjust the SLURM directives below (constraint, cpus-per-task,
# mem, time, account, and log paths) for your cluster.
# Paper training always uses 4 nodes with 1 GPU per node (world size = 4,
# global batch_size = 32 -> 8 clips/GPU).
# On V100 GPUs, use `--constraint=v100` (and e.g. `--cpus-per-task=6` if required).
#SBATCH --job-name=hypergs_train
#SBATCH --time=48:00:00
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80GB
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
# NOTE (new users): Output directory for SLURM stdout/stderr logs.
#SBATCH --output=logs/train_%x_%j.out
#SBATCH --error=logs/train_%x_%j.err
#
# Train a HyperGS model for any Gaussian count N (e.g. 250, 500, 750, 1000,
# 2000, 3000, or any custom integer N) on 4 nodes x 1 GPU each.
#
# Usage:
#   sbatch scripts/train.sh 2000
#   sbatch scripts/train.sh 3000 --wandb-upload
#   sbatch scripts/train.sh 1500 --save-path save_v3/hypergs_1500p
#
# Environment overrides:
#   CONDA_ENV=gihnerv        (conda environment to activate if not already active)
#   ALLOW_NON_4NODE=1        (set only for local/single-GPU smoke tests)
#
# Extra arguments after <N> are forwarded directly to run_trainer.py.

set -euo pipefail

N="${1:?usage: sbatch scripts/train.sh <num_points> [run_trainer.py args...]}"
shift

if ! [[ "${N}" =~ ^[0-9]+$ ]] || [ "${N}" -le 0 ]; then
    echo "ERROR: num_points must be a positive integer (got '${N}')" >&2
    exit 1
fi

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

# Enforce 4 nodes x 1 GPU each for paper reproducibility unless explicitly overridden.
NNODES="${SLURM_NNODES:-0}"
NTASKS="${SLURM_NTASKS:-0}"
if [ "${ALLOW_NON_4NODE:-0}" != "1" ]; then
    if [ "${NNODES}" -ne 4 ] || [ "${NTASKS}" -ne 4 ]; then
        echo "ERROR: HyperGS training requires 4 nodes x 1 GPU each (SLURM_NNODES=4, SLURM_NTASKS=4; got nodes=${NNODES}, tasks=${NTASKS})." >&2
        echo "       Submit via SLURM: sbatch scripts/train.sh ${N} $*" >&2
        echo "       (For local debugging only, override with ALLOW_NON_4NODE=1.)" >&2
        exit 1
    fi
fi

# NOTE (new users): Each training config under cfgs/ references K400 annotation
# CSVs under datasets/annotations/k400/ (remap their cluster paths with
# tools/remap_annotation_paths.py) and sets a default save_path (override with --save-path).
EXTRA_ARGS=()
case "${N}" in
    250|500|750|1000|2000)
        CFG="cfgs/hypernet_gaussian_v3_kinetics_b32_${N}p_ps16_enc2_dec4_skip_adaptive.yaml"
        ;;
    3000)
        CFG="cfgs/hypernet_gaussian_v3_kinetics_b32_3000p_ps16_enc2_dec4_skip_adaptive_relaxed.yaml"
        ;;
    *)
        # For arbitrary N, start from the relaxed config for N >= 3000 or
        # standard adaptive config for N < 3000 and override --num-points.
        if [ "${N}" -ge 3000 ]; then
            CFG="cfgs/hypernet_gaussian_v3_kinetics_b32_3000p_ps16_enc2_dec4_skip_adaptive_relaxed.yaml"
        else
            CFG="cfgs/hypernet_gaussian_v3_kinetics_b32_2000p_ps16_enc2_dec4_skip_adaptive.yaml"
        fi
        EXTRA_ARGS+=(--num-points "${N}")
        ;;
esac

export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1800}"

if [ "${NNODES}" -gt 1 ]; then
    export MASTER_ADDR="$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)"
    export MASTER_PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')"
    echo "============================================================"
    echo "  HyperGS Training | N=${N} | 4-node x 1-GPU SLURM DDP"
    echo "  cfg         : ${CFG}"
    echo "  nodes/tasks : ${NNODES} / ${NTASKS}"
    echo "  master      : ${MASTER_ADDR}:${MASTER_PORT}"
    echo "============================================================"
    srun python run_trainer.py --cfg "${CFG}" "${EXTRA_ARGS[@]}" "$@"
else
    echo "Debug training (ALLOW_NON_4NODE=1): N=${N}, cfg=${CFG}"
    python run_trainer.py --cfg "${CFG}" "${EXTRA_ARGS[@]}" "$@"
fi
