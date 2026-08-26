#!/bin/bash
#SBATCH --job-name=mzdz_surf38
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/mzdz_surf38_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/mzdz_surf38_%j.err

set -euo pipefail
REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"
source env_gnn/bin/activate
source scripts/cluster/create_env.sh
cd "${REPO_ROOT}"
mkdir -p logs/slurm outputs/results_figures

MAP_DIR="${REPO_ROOT}/results/maps/38_emb_auc_push"
"${PYTHON}" scripts/plot_heritability_surface.py \
  --skip-pooled \
  --mz-stat-map "${MAP_DIR}/heritability_atlas_3d_mz.nii.gz" \
  --dz-stat-map "${MAP_DIR}/heritability_atlas_3d_dz.nii.gz" \
  --output-dir "${MAP_DIR}" \
  --threshold 0.15

cp -f "${MAP_DIR}/heritability_surface_mz_vs_dz.png" \
  outputs/results_figures/fig4_7c_mz_vs_dz_saliency_atlas.png
echo "Done: ${MAP_DIR}/heritability_surface_mz_vs_dz.png"
