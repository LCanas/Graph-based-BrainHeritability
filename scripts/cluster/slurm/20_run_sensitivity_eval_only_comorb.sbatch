#!/bin/bash
#SBATCH --job-name=neuro-gnn-sens-comorb
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-sens_eval_comorb_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-sens_eval_comorb_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "Started: $(date)"
echo "Comorb graph-integrated multitask eval-only sensitivity"

"${PYTHON}" scripts/evaluate_sensitivity_comorb.py \
  --python "${PYTHON}" \
  --population-run-dir "${REPO_ROOT}/runs/twinsuk_comorb_graph_integrated_multitask" \
  --master-json "${REPO_ROOT}/results/sensitivity_eval_only_comorb_multitask_master.json" \
  --device cuda \
  --continue-on-error

echo "Finished: $(date)"
