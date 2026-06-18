#!/usr/bin/env bash
# Sequentially train the three P65 ablation variants for 100 epochs each.
#
# Cluster example (RunAI):
#   runai submit --name neuro-gnn-100epochs \
#     --image aicregistry:5000/kuzoka/neuro-gnn:v1 \
#     --run-as-user --gpu 1 --volume /nfs:/nfs \
#     --command -- bash /nfs/home/kuzoka/NeuroSpectral-GNN/scripts/train_all.sh
#
# Override defaults via environment variables, e.g.:
#   DATA_ROOT=/nfs/home/kuzoka/NeuroSpectral-GNN/data/p65_quicktest/cohort_graph_only \
#   DEVICE=cuda bash scripts/train_all.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/p65_quicktest/cohort_graph_only}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/runs/100epoch_ablation}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
N_SPLITS="${N_SPLITS:-5}"
BATCH_SIZE="${BATCH_SIZE:-8}"
IN_CHANNELS="${IN_CHANNELS:-64}"
MODALITY_PARTS="${MODALITY_PARTS:-4}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"

VARIANTS=(
  graph_only_concat
  full_mha_gcn
  attention_node_mlp_no_gcn
)

echo "Repo:        ${REPO_ROOT}"
echo "Data root:   ${DATA_ROOT}"
echo "Output dir:  ${OUTPUT_DIR}"
echo "Max epochs:  ${MAX_EPOCHS}"
echo "Device:      ${DEVICE}"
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
    --max-epochs "${MAX_EPOCHS}" \
    --n-splits "${N_SPLITS}" \
    --batch-size "${BATCH_SIZE}" \
    --device "${DEVICE}" \
    --seed "${SEED}"
  echo
done

echo "All ${#VARIANTS[@]} variants finished. Results under ${OUTPUT_DIR}/"
