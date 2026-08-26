#!/bin/bash
#SBATCH --job-name=edge_h2_run38
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/edge_h2_run38_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/edge_h2_run38_%j.err

# Edge-wise Falconer heritability (DK-68) for Run 38.
# Uses fold_*_best_embedding.pt by default (override CHECKPOINT_KIND).
#
# Submit:
#   sbatch scripts/cluster/slurm/39_analyze_edge_heritability.sbatch
#
# Optional env overrides:
#   CHECKPOINT_KIND=classification|embedding|pareto|heritability
#   EDGE_REPR=concat|hadamard
#   OUT_DIR=/path/to/outputs/edge_analysis

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

CHECKPOINT_KIND="${CHECKPOINT_KIND:-embedding}"
EDGE_REPR="${EDGE_REPR:-concat}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/edge_analysis}"
CKPT_DIR="${REPO_ROOT}/runs/38_emb_auc_push"

mkdir -p "${REPO_ROOT}/logs/slurm" "${OUT_DIR}"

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
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Ckpt dir:  ${CKPT_DIR}"
echo "Kind:      ${CHECKPOINT_KIND}"
echo "Edge repr: ${EDGE_REPR}"
echo "Output:    ${OUT_DIR}"
echo "=============================================="

"${PYTHON}" analysis/analyze_edge_heritability.py \
  --config configs/run38.yaml \
  --checkpoint_dir "${CKPT_DIR}" \
  --out_dir "${OUT_DIR}" \
  --checkpoint-kind "${CHECKPOINT_KIND}" \
  --edge-repr "${EDGE_REPR}" \
  --device cuda \
  --min-pairs 5 \
  --log-level INFO

echo "Finished: $(date -Is)"
echo "Artifacts under: ${OUT_DIR}"
