#!/bin/bash
#SBATCH --job-name=neuro-gnn-ablation
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/%x_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/%x_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "Started: $(date)"

DATA_ROOT="${COHORT_DIR}" \
OUTPUT_DIR="${REPO_ROOT}/runs/twinsuk_100epoch_ablation" \
MAX_EPOCHS=50 \
DEVICE=cuda \
bash scripts/train_all.sh

echo "Finished: $(date)"
