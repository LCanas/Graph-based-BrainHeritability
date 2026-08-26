#!/bin/bash
#SBATCH --job-name=neuro-gnn-comorb-g-post
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-comorb_graph_integrated_post_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-comorb_graph_integrated_post_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

RUN_DIR="${REPO_ROOT}/runs/twinsuk_comorb_graph_integrated_multitask"
MAP_DIR="${REPO_ROOT}/results/maps/comorb_graph_integrated_multitask"
PAIRS="pairs_valid.csv"
if [[ ! -f "${COHORT_DIR}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "Graph-integrated multitask post-train: eval + heritability atlas"
echo "Run dir: ${RUN_DIR}"
echo "Map dir: ${MAP_DIR}"
echo "Started: $(date)"

"${PYTHON}" scripts/evaluate_run.py \
  --run-dir "${RUN_DIR}" \
  --output-dir "${RUN_DIR}/eval" \
  --device cuda

mkdir -p "${MAP_DIR}"

"${PYTHON}" scripts/generate_heritability_atlas.py \
  --checkpoints-dir "${RUN_DIR}" \
  --data-root "${COHORT_DIR}" \
  --pairs-csv "${PAIRS}" \
  --output-dir "${MAP_DIR}" \
  --twinsuk-root "${TWINSUK_ROOT}" \
  --export-edge-saliency \
  --edge-saliency-mode both \
  --ig-steps 64 \
  --no-preload \
  --device cuda

echo "Wrote: ${RUN_DIR}/eval/metrics_summary.json"
echo "Wrote: ${MAP_DIR}/heritability_regions_summary.json"
echo "Finished: $(date)"
