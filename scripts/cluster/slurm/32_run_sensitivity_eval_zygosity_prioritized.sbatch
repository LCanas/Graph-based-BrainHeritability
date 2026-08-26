#!/bin/bash
#SBATCH --job-name=gnn_sens_zyg30
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/sens_eval_zyg_prio_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/sens_eval_zyg_prio_%j.err

# Eval-only demographic sensitivity for Run 30
# (twinsuk_zygosity_prioritized_xattn64):
#   - Uses fold_*_best_classification.pt (AUC-first)
#   - evaluate_run wires CrossModalAttentionBridge + pair_fusion
#   - 12 strata: age / education / BMI / activity

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/logs/slurm" "${REPO_ROOT}/results"

echo "CUDA preflight on $(hostname)"
"${PYTHON}" - <<'PY'
import torch
print(f"torch={torch.__version__}  cuda_build={torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA unavailable — this node driver is incompatible with cu130. "
        "Resubmit with --constraint=h200|l40s|b200"
    )
print(f"device={torch.cuda.get_device_name(0)}")
PY

POP_RUN="${REPO_ROOT}/runs/twinsuk_zygosity_prioritized_xattn64"
MASTER="${REPO_ROOT}/results/sensitivity_eval_only_zygosity_prioritized_master.json"

echo "=============================================="
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Run dir:   ${POP_RUN}"
echo "Checkpoints: fold_*_best_classification.pt"
echo "Master JSON: ${MASTER}"
echo "=============================================="

"${PYTHON}" scripts/evaluate_sensitivity_comorb.py \
  --python "${PYTHON}" \
  --population-run-dir "${POP_RUN}" \
  --master-json "${MASTER}" \
  --output-prefix zygprio \
  --checkpoint-kind classification \
  --device cuda \
  --continue-on-error

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Master:    ${MASTER}"
echo "Per-stratum eval under: runs/sensitivity_eval_only/zygprio_*/"
echo "=============================================="
