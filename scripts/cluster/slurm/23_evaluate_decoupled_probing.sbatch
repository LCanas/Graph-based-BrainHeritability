#!/bin/bash
#SBATCH --job-name=neuro-gnn-decoupled-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-decoupled_probe_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-decoupled_probe_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

RUN_DIR="${REPO_ROOT}/runs/twinsuk_comorb_graph_integrated_pareto_focal_dropedge"

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "Started: $(date)"
echo "Decoupled zygosity probe on frozen GNN embeddings"
echo "Run dir: ${RUN_DIR}"
echo "Python: ${PYTHON}"

"${PYTHON}" scripts/evaluate_decoupled_probing.py \
  --run-dir "${RUN_DIR}" \
  --device cuda \
  --epochs 150

echo "Finished: $(date)"
echo "Outputs under: ${RUN_DIR}/decoupled_probe/"
