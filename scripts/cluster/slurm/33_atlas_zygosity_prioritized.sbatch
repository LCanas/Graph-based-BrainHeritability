#!/bin/bash
#SBATCH --job-name=gnn_atlas_zyg30
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/atlas_zyg_prio_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/atlas_zyg_prio_%j.err

# Heritability atlas for Run 30 (zygosity-prioritized + cross-attn).
# Uses fold_*_best_heritability.pt so region H maps reflect the
# genetic/environmental specialist checkpoint (not the zygosity head).

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/logs/slurm" "${REPO_ROOT}/results/maps"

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

RUN_DIR="${REPO_ROOT}/runs/twinsuk_zygosity_prioritized_xattn64"
MAP_DIR="${REPO_ROOT}/results/maps/zygosity_prioritized_xattn64"
PAIRS="pairs_valid.csv"
if [[ ! -f "${COHORT_DIR}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

echo "=============================================="
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Run dir:   ${RUN_DIR}"
echo "Checkpoints: fold_*_best_heritability.pt"
echo "Maps →:    ${MAP_DIR}"
echo "=============================================="

mkdir -p "${MAP_DIR}"

"${PYTHON}" scripts/generate_heritability_atlas.py \
  --checkpoints-dir "${RUN_DIR}" \
  --data-root "${COHORT_DIR}" \
  --pairs-csv "${PAIRS}" \
  --output-dir "${MAP_DIR}" \
  --twinsuk-root "${TWINSUK_ROOT}" \
  --checkpoint-kind heritability \
  --export-edge-saliency \
  --edge-saliency-mode both \
  --ig-steps 64 \
  --no-preload \
  --device cuda

echo "Atlas JSON/NIfTI written; generating surface + top/bottom bar charts..."

"${PYTHON}" scripts/plot_heritability_surface.py \
  --stat-map "${MAP_DIR}/heritability_atlas_3d.nii.gz" \
  --summary-json "${MAP_DIR}/heritability_regions_summary.json" \
  --output-dir "${MAP_DIR}"

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Summary:   ${MAP_DIR}/heritability_regions_summary.json"
echo "Volume:    ${MAP_DIR}/heritability_atlas_3d.nii.gz"
echo "Top H:     ${MAP_DIR}/heritability_top15_barchart.png"
echo "Bottom H:  ${MAP_DIR}/heritability_bottom15_barchart.png"
echo "Surface:   ${MAP_DIR}/heritability_surface_2x2.png"
echo "=============================================="
