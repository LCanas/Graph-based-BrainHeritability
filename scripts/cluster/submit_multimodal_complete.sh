#!/bin/bash
# DISABLED on TwinsUK: structural_manifest_real_full has no diffusion paths;
# twinsuk_cohort_full FA/MD/AD/RD are zero-padded → --complete-cases-only keeps 0 pairs.
# Use scripts/cluster/submit_gcn_baseline.sh (Arm 3) instead.
# Re-enable this script when a cohort with real multi-sequence DWI is preprocessed.
#
#SBATCH --job-name=neuro-gnn-multimodal_complete
#SBATCH --partition=bmeis_teach_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-multimodal_complete_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-multimodal_complete_%j.err

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

cd "${REPO_ROOT}"

echo "ERROR: submit_multimodal_complete.sh is disabled for TwinsUK T1-only data." >&2
echo "  Complete-case filter retains 0 MZ/DZ pairs (zero-padded diffusion)." >&2
echo "  Use: sbatch scripts/cluster/submit_gcn_baseline.sh" >&2
echo "  Or when DWI exists: training_routine/train.py --modality diffusion ..." >&2
exit 1

# --- Re-enable block below when real DWI cohort is available ---
# COHORT_FULL="${COHORT_FULL_DIR:-${REPO_ROOT}/data/structural/twinsuk_cohort_full}"
#
# PAIR_STATS=$("${PYTHON}" - <<'PY'
# import pandas as pd
# from pathlib import Path
# from src.analysis.splits import filter_complete_case_pairs
# root = Path("${COHORT_FULL}")
# pairs = pd.read_csv(root / "pairs.csv")
# kept, stats = filter_complete_case_pairs(pairs, root / "subjects")
# print(stats["kept"])
# PY
# )
# if [ "${PAIR_STATS}" -lt 1 ]; then
#   echo "ERROR: diffusion modality has 0 complete-case pairs; aborting." >&2
#   exit 1
# fi
#
# "${PYTHON}" training_routine/train.py \
#   --data-root "${COHORT_FULL}" \
#   --modality diffusion \
#   --output-dir "${REPO_ROOT}/runs/twinsuk_diffusion_ragconv" \
#   --pooling topk \
#   --topk-ratio 0.5 \
#   --num-communities 4 \
#   --use-triplet-loss \
#   --include-zygosities MZ DZ \
#   --gcn-channel-dims 64 32 16 \
#   --num-layers 3 \
#   --max-epochs 50 \
#   --batch-size 8 \
#   --n-splits 5 \
#   --device cuda
#
# echo "Finished: $(date)"
