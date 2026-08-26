#!/bin/bash
#SBATCH --job-name=atlas_run38
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/atlas_run38_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/atlas_run38_%j.err

# Heritability atlas for Run 38 (emb_auc_push).
# Uses fold_*_best_heritability.pt, MZ/DZ zygosity-split atlases (Option B),
# then regenerates Fig 4.7 from the new maps.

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

RUN_DIR="${REPO_ROOT}/runs/38_emb_auc_push"
MAP_DIR="${REPO_ROOT}/results/maps/38_emb_auc_push"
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
  --zygosity-split \
  --ig-steps 64 \
  --no-preload \
  --device cuda

echo "Atlas JSON/NIfTI written; generating surface + bar charts + MZ/DZ dual panel..."

"${PYTHON}" scripts/plot_heritability_surface.py \
  --stat-map "${MAP_DIR}/heritability_atlas_3d.nii.gz" \
  --summary-json "${MAP_DIR}/heritability_regions_summary.json" \
  --mz-stat-map "${MAP_DIR}/heritability_atlas_3d_mz.nii.gz" \
  --dz-stat-map "${MAP_DIR}/heritability_atlas_3d_dz.nii.gz" \
  --output-dir "${MAP_DIR}"

FIG_DIR="${REPO_ROOT}/outputs/results_figures"
mkdir -p "${FIG_DIR}"
if [[ -f "${MAP_DIR}/heritability_surface_mz_vs_dz.png" ]]; then
  cp -f "${MAP_DIR}/heritability_surface_mz_vs_dz.png" \
    "${FIG_DIR}/fig4_7c_mz_vs_dz_saliency_atlas.png"
  echo "Copied dual-panel → ${FIG_DIR}/fig4_7c_mz_vs_dz_saliency_atlas.png"
fi

echo "Regenerating Fig 4.7 from Run 38 atlas..."

"${PYTHON}" analysis/generate_results_figures.py \
  --runs_dir "${REPO_ROOT}/runs" \
  --edge_csv "${REPO_ROOT}/outputs/edge_analysis/edge_heritability.csv" \
  --atlas_dir "${MAP_DIR}" \
  --out_dir "${FIG_DIR}" \
  --figures 4.7 \
  --device cuda \
  --log-level INFO

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Summary:   ${MAP_DIR}/heritability_regions_summary.json"
echo "Volume:    ${MAP_DIR}/heritability_atlas_3d.nii.gz"
echo "MZ volume: ${MAP_DIR}/heritability_atlas_3d_mz.nii.gz"
echo "DZ volume: ${MAP_DIR}/heritability_atlas_3d_dz.nii.gz"
echo "Surface:   ${MAP_DIR}/heritability_surface_2x2.png"
echo "MZ vs DZ:  ${MAP_DIR}/heritability_surface_mz_vs_dz.png"
echo "Fig 4.7:   ${FIG_DIR}/fig4_7_3d_heritability_atlas.png"
echo "Fig 4.7c:  ${FIG_DIR}/fig4_7c_mz_vs_dz_saliency_atlas.png"
echo "=============================================="
