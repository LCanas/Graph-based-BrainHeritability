#!/bin/bash
#SBATCH --job-name=neuro-gnn-diffusion_iso
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-diffusion_isolated_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-diffusion_isolated_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

PAIRS="pairs_valid.csv"
if [[ ! -f "${COHORT_FULL_DIR}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "Cohort: ${COHORT_FULL_DIR}"
echo "Started: $(date)"

KEPT=$("${PYTHON}" - <<'PY'
import pandas as pd
from pathlib import Path
from src.analysis.splits import filter_complete_case_pairs

root = Path("/scratch/users/k22030155/NeuroSpectral-GNN/data/structural/twinsuk_cohort_full")
pairs = pd.read_csv(root / "pairs.csv")
_, stats = filter_complete_case_pairs(pairs, root / "subjects")
print(stats["kept"])
PY
)

if [[ "${KEPT}" -lt 1 ]]; then
  echo "No complete diffusion pairs (kept=${KEPT}). Skipping — expected on T1-only TwinsUK."
  exit 0
fi

"${PYTHON}" training_routine/train.py \
  --data-root "${COHORT_FULL_DIR}" \
  --pairs-csv "${PAIRS}" \
  --modality diffusion \
  --pooling topk \
  --topk-ratio 0.5 \
  --num-communities 4 \
  --include-zygosities MZ DZ \
  --gcn-channel-dims 64 32 16 \
  --num-layers 3 \
  --max-epochs 50 \
  --batch-size 8 \
  --n-splits 5 \
  --device cuda

echo "Finished: $(date)"
