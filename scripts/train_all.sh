#!/usr/bin/env bash
# P65 structural Desikan–Killiany pipeline: 100-epoch ablation sweep.
#
# Cluster example (RunAI / Slurm):
#   runai submit --name neuro-gnn-100epochs \
#     --image aicregistry:5000/kuzoka/neuro-gnn:v1 \
#     --run-as-user --gpu 1 --volume /nfs:/nfs \
#     --command -- bash /nfs/home/kuzoka/NeuroSpectral-GNN/scripts/train_all.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/p65_structural/cohort}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/runs/100epoch_structural}"
MAX_EPOCHS="${MAX_EPOCHS:-50}"
N_SPLITS="${N_SPLITS:-5}"
BATCH_SIZE="${BATCH_SIZE:-8}"
IN_CHANNELS="${IN_CHANNELS:-2}"
MODALITY_PARTS="${MODALITY_PARTS:-2}"
MODALITY_NAMES="${MODALITY_NAMES:-CT SA}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"

VARIANTS=(
  graph_only_concat
)

echo "Repo:        ${REPO_ROOT}"
echo "Data root:   ${DATA_ROOT}"
echo "Output dir:  ${OUTPUT_DIR}"
echo "Max epochs:  ${MAX_EPOCHS}"
echo "Device:      ${DEVICE}"
echo "In channels: ${IN_CHANNELS} (${MODALITY_NAMES})"
echo

for variant in "${VARIANTS[@]}"; do
  run_dir="${OUTPUT_DIR}/${variant}"
  echo "=== Training variant: ${variant} -> ${run_dir} ==="
  python scripts/train.py \
    --data-root "${DATA_ROOT}" \
    --output-dir "${run_dir}" \
    --model-variant "${variant}" \
    --modality-parts "${MODALITY_PARTS}" \
    --in-channels "${IN_CHANNELS}" \
    --gcn-channel-dims 256 128 64 \
    --num-layers 3 \
    --pooling topk \
    --topk-ratio 0.5 \
    --num-communities 4 \
    --use-triplet-loss \
    --modality-names ${MODALITY_NAMES} \
    --max-epochs "${MAX_EPOCHS}" \
    --n-splits "${N_SPLITS}" \
    --batch-size "${BATCH_SIZE}" \
    --device "${DEVICE}" \
    --seed "${SEED}"
  echo
done

echo "All ${#VARIANTS[@]} variants finished. Results under ${OUTPUT_DIR}/"
