#!/bin/bash
# NOTE (new users): Adjust the SLURM directives below (constraint, cpus-per-task,
# nodes, mem, and log paths) for your cluster, or run locally via `bash scripts/train.sh`.
# On V100 GPUs, use `--constraint=v100` (and e.g. `--cpus-per-task=6` if required).
#SBATCH --job-name=hypergs_train
#SBATCH --time=24:00:00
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
# 2000, 3000, or any custom integer N).
#
# Usage:
#   # Single node (uses all visible GPUs)
#   bash scripts/train.sh 2000
#   bash scripts/train.sh 1500 --save-path save_v3/hypergs_1500p
#
#   # Multi-node SLURM (4x A100, 1 task/node)
#   sbatch scripts/train.sh 2000
#   sbatch scripts/train.sh 3000 --wandb-upload
#
# Extra arguments after <N> are forwarded directly to run_trainer.py.

set -euo pipefail

N="${1:?usage: scripts/train.sh <num_points> [run_trainer.py args...]}"
shift

if ! [[ "${N}" =~ ^[0-9]+$ ]] || [ "${N}" -le 0 ]; then
    echo "ERROR: num_points must be a positive integer (got '${N}')" >&2
    exit 1
fi

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"
mkdir -p logs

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

if [ "${SLURM_NNODES:-1}" -gt 1 ]; then
    export MASTER_ADDR="$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)"
    export MASTER_PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')"
    echo "Multi-node SLURM: N=${N}, nodes=${SLURM_NNODES}, MASTER_ADDR=${MASTER_ADDR}:${MASTER_PORT}"
    srun python run_trainer.py --cfg "${CFG}" "${EXTRA_ARGS[@]}" "$@"
else
    echo "Single-node training: N=${N}, cfg=${CFG}"
    python run_trainer.py --cfg "${CFG}" "${EXTRA_ARGS[@]}" "$@"
fi
