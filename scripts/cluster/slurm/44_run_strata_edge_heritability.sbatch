#!/bin/bash
#SBATCH --job-name=edge_strata
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/edge_strata_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/edge_strata_%j.err

# Per-stratum / discordance edge heritability (Run 38 embedding ckpts) + figures.

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/logs/slurm" "${REPO_ROOT}/outputs/edge_analysis/strata" \
  "${REPO_ROOT}/outputs/results_figures" "${REPO_ROOT}/outputs/supplementary_figures"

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

"${PYTHON}" scripts/run_strata_edge_heritability.py \
  --python "${PYTHON}" \
  --config configs/run38.yaml \
  --checkpoint-kind embedding \
  --device cuda \
  --continue-on-error

echo "Building MZ/DZ + strata highlight figures..."

"${PYTHON}" analysis/generate_results_figures.py \
  --edge_csv "${REPO_ROOT}/outputs/edge_analysis/edge_heritability.csv" \
  --strata_edge_dir "${REPO_ROOT}/outputs/edge_analysis/strata" \
  --supplementary_dir "${REPO_ROOT}/outputs/supplementary_figures" \
  --out_dir "${REPO_ROOT}/outputs/results_figures" \
  --figures 4.5,4.6b,4.7b \
  --device cpu \
  --log-level INFO

echo "=============================================="
echo "Finished: $(date -Is)"
echo "Strata:   ${REPO_ROOT}/outputs/edge_analysis/strata/"
echo "Fig4.6b:  ${REPO_ROOT}/outputs/results_figures/fig4_6_mz_vs_dz_edge_networks.png"
echo "Fig4.7b:  ${REPO_ROOT}/outputs/results_figures/fig4_7_strata_edge_highlights.png"
echo "=============================================="
