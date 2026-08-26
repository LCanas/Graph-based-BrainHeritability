#!/bin/bash
#SBATCH --job-name=xattn_audit
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/xattn_audit_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/xattn_audit_%j.err

# Cross-modal attention audit for Run 38 (classification checkpoints):
#   - Mean T1→DWI attention maps (68 × 48)
#   - Latent Δz across 5 OOF folds
#   - fig4_10_cross_attention_matrix.png

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/logs/slurm" \
  "${REPO_ROOT}/outputs/cross_attention_audit" \
  "${REPO_ROOT}/outputs/results_figures"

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

echo "=============================================="
echo "Job:     ${SLURM_JOB_ID:-local}"
echo "Host:    $(hostname)"
echo "Started: $(date -Is)"
echo "=============================================="

"${PYTHON}" scripts/audit_cross_attention.py \
  --config configs/run38.yaml \
  --checkpoint-kind classification \
  --device cuda \
  --out-dir "${REPO_ROOT}/outputs/cross_attention_audit" \
  --figure-out "${REPO_ROOT}/outputs/results_figures/fig4_10_cross_attention_matrix.png" \
  --log-level INFO

echo "=============================================="
echo "Finished: $(date -Is)"
echo "Summary:  ${REPO_ROOT}/outputs/cross_attention_audit/audit_summary.md"
echo "Fig4.10:  ${REPO_ROOT}/outputs/results_figures/fig4_10_cross_attention_matrix.png"
echo "=============================================="
