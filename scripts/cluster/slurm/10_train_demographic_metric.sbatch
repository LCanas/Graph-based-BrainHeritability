#!/bin/bash
#SBATCH --job-name=neuro-gnn-demographic_metric
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-demographic_metric_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-demographic_metric_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

RUN_NAME="twinsuk_ragconv_demographic_metric"
OUT="${REPO_ROOT}/runs/${RUN_NAME}"
PAIRS="pairs_valid.csv"
if [[ ! -f "${COHORT_DIR}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "GPU: $(nvidia-smi -L 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "Cohort: ${COHORT_DIR}"
echo "Pairs: ${PAIRS}"
echo "Output: ${OUT}"
echo "Started: $(date)"

"${PYTHON}" training_routine/train.py \
  --data-root "${COHORT_DIR}" \
  --pairs-csv "${PAIRS}" \
  --output-dir "${OUT}" \
  --in-channels 2 \
  --modality-parts 2 \
  --modality-names CT SA \
  --model-variant graph_only_concat \
  --pooling topk \
  --topk-ratio 0.5 \
  --num-communities 4 \
  --use-triplet-loss \
  --age-matched-triplets \
  --registry-path "${REGISTRY_CSV}" \
  --clinical-codebook "${REPO_ROOT}/data/clinical_data_20260513.json" \
  --covariate-conditioning \
  --covariate-fields Age Sex Education \
  --conditioning-mode concat \
  --learnable-edges \
  --include-zygosities MZ DZ \
  --gcn-channel-dims 64 32 16 \
  --num-layers 3 \
  --max-epochs 50 \
  --batch-size 8 \
  --n-splits 5 \
  --device cuda

echo "Finished: $(date)"
