#!/bin/bash
#SBATCH --job-name=neuro-gnn-gcn_baseline
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-gcn_baseline_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-gcn_baseline_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "GPU: $(nvidia-smi -L 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "Cohort: ${COHORT_DIR}"
echo "Started: $(date)"

"${PYTHON}" training_routine/train.py \
  --data-root "${COHORT_DIR}" \
  --pairs-csv pairs_valid.csv \
  --output-dir "${REPO_ROOT}/runs/twinsuk_gcn_baseline" \
  --in-channels 2 \
  --modality-parts 2 \
  --modality-names CT SA \
  --model-variant graph_only_concat \
  --no-region-aware-conv \
  --pooling mean+add \
  --use-triplet-loss \
  --include-zygosities MZ DZ \
  --gcn-channel-dims 64 32 16 \
  --num-layers 3 \
  --max-epochs 50 \
  --batch-size 8 \
  --n-splits 5 \
  --device cuda

echo "Finished: $(date)"
