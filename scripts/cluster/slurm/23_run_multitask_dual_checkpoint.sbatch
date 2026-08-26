#!/bin/bash
#SBATCH --job-name=gnn_dual_chk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-comorb_dual_checkpoint_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/neuro-gnn-comorb_dual_checkpoint_%j.err

# Option 2: dual specialized checkpoints (heritability + classification)
# plus joint Pareto backup (fold_XX/best.pt).
# Entrypoint is training_routine/train.py (there is no src/training/run_multitask.py).

set -euo pipefail

SCRIPT_DIR="/scratch/users/k22030155/NeuroSpectral-GNN/scripts/cluster"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/runs" "${REPO_ROOT}/logs/slurm"

PAIRS="pairs_valid.csv"
if [[ ! -f "${COHORT_DIR}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

OUT_DIR="${REPO_ROOT}/runs/twinsuk_comorb_graph_integrated_dual_checkpointing"

echo "Job: ${SLURM_JOB_ID} on $(hostname)"
echo "Started: $(date)"
echo "Graph-integrated multitask — dual specialized checkpointing"
echo "  fold_XX_best_heritability.pt  (peak val h²)"
echo "  fold_XX_best_classification.pt (peak val zygAUC)"
echo "  fold_XX/best.pt + best_pareto.pt (joint Pareto backup)"
echo "  --use-pareto-selection --use-focal-loss --focal-gamma 2.0 --dropedge-prob 0.15"
echo "Output: ${OUT_DIR}"
echo "Python: ${PYTHON}"

"${PYTHON}" training_routine/train.py \
  --data-root "${COHORT_DIR}" \
  --pairs-csv "${PAIRS}" \
  --output-dir "${OUT_DIR}" \
  --in-channels 2 \
  --modality-parts 2 \
  --modality-names CT SA \
  --comorb-mode graph_integrated \
  --registry-path "${REGISTRY_CSV}" \
  --learnable-edges \
  --use-multitask-heads \
  --weight-zygosity 1.0 \
  --weight-kinship 1.0 \
  --weight-graph-reg 1.0 \
  --use-pareto-selection \
  --use-focal-loss \
  --focal-gamma 2.0 \
  --focal-alpha 1.0 \
  --dropedge-prob 0.15 \
  --pooling topk \
  --topk-ratio 0.5 \
  --num-communities 4 \
  --use-triplet-loss \
  --include-zygosities MZ DZ UNREL \
  --gcn-channel-dims 64 32 16 \
  --num-layers 3 \
  --max-epochs 50 \
  --batch-size 8 \
  --n-splits 5 \
  --device cuda

echo "Finished: $(date)"
echo "Checkpoints under: ${OUT_DIR}/"
