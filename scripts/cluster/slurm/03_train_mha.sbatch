#!/bin/bash
#SBATCH --job-name=neuro-gnn-mha
# Deferred: full_mha_gcn requires image-domain MHA refactor for CT+SA cohort.
# Use 02_train_graphonly.sbatch for the Ra-GConv + TopK dissertation model.
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/%x_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/%x_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "GPU: $(nvidia-smi -L 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "Started: $(date)"

"${PYTHON}" training_routine/train.py \
  --data-root "${COHORT_DIR}" \
  --output-dir "${REPO_ROOT}/runs/twinsuk_full_mha" \
  --in-channels 6 \
  --modality-parts 2 \
  --model-variant full_mha_gcn \
  --use-image-domain-attention \
  --use-triplet-loss \
  --include-zygosities MZ DZ \
  --gcn-channel-dims 64 32 16 \
  --num-layers 3 \
  --max-epochs 50 \
  --batch-size 4 \
  --n-splits 5 \
  --device cuda

echo "Finished: $(date)"
