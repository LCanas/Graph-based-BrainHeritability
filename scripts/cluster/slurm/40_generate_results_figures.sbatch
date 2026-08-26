#!/bin/bash
#SBATCH --job-name=ch4_figures
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/ch4_figures_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/ch4_figures_%j.err

# Chapter 4 publication figures (OOF re-encode + edge/sensitivity/atlas panels).
#
# Submit:
#   sbatch scripts/cluster/slurm/40_generate_results_figures.sbatch
#
# Optional:
#   FIGURES=4.4,4.5,4.6,4.7 sbatch ...   # skip GPU encode
#   FORCE_REENCODE=1 sbatch ...

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

FIGURES="${FIGURES:-all}"
FORCE_FLAG=()
if [[ "${FORCE_REENCODE:-0}" == "1" ]]; then
  FORCE_FLAG=(--force-reencode)
fi

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/results_figures}"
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
echo "Figures:   ${FIGURES}"
echo "Output:    ${OUT_DIR}"
echo "=============================================="

"${PYTHON}" analysis/generate_results_figures.py \
  --runs_dir "${REPO_ROOT}/runs" \
  --edge_csv "${REPO_ROOT}/outputs/edge_analysis/edge_heritability.csv" \
  --sensitivity_json "${REPO_ROOT}/results/sensitivity_eval_only_zygosity_prioritized_master.json" \
  --atlas_dir "${REPO_ROOT}/results/maps/zygosity_prioritized_xattn64" \
  --out_dir "${OUT_DIR}" \
  --device cuda \
  --figures "${FIGURES}" \
  "${FORCE_FLAG[@]}" \
  --log-level INFO

echo "Finished: $(date -Is)"
ls -la "${OUT_DIR}"/fig4_*.png "${OUT_DIR}"/fig4_*.pdf 2>/dev/null || true
