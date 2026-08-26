#!/bin/bash
#SBATCH --job-name=gnn_diff_gmae
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/diffusion_gmae_ace_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/diffusion_gmae_ace_%j.err

# Tract FA/MD diffusion multitask (48 tracts + preintegrated clinical) with
# experimental auxiliaries: --enable-gmae --enable-ace-loss --enable-line-graph
# Cross-attention left OFF (T1↔tract bridge is covered by 28_run_cross_attention).

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/runs" "${REPO_ROOT}/logs/slurm"

echo "CUDA preflight on $(hostname)"
"${PYTHON}" - <<'PY'
import torch
print(f"torch={torch.__version__}  cuda_build={torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA unavailable — this node driver is incompatible with cu130. "
        "Resubmit with --constraint=h200|l40s|b200"
    )
print(f"device={torch.cuda.get_device_name(0)}")
PY

DATA_ROOT="${REPO_ROOT}/data/processed/diffusion_pipeline"
OUT_DIR="${REPO_ROOT}/runs/twinsuk_tract_diffusion_gmae_ace_linegraph"

if [[ ! -d "${DATA_ROOT}/subjects" ]]; then
  echo "ERROR: missing staged subjects dir: ${DATA_ROOT}/subjects" >&2
  exit 1
fi
if [[ ! -f "${DATA_ROOT}/pairs.csv" ]]; then
  echo "ERROR: missing pairs table: ${DATA_ROOT}/pairs.csv" >&2
  exit 1
fi

echo "=============================================="
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Repo:      ${REPO_ROOT}"
echo "Data root: ${DATA_ROOT}"
echo "Output:    ${OUT_DIR}"
echo "Python:    ${PYTHON:-$(which python)}"
echo "Modality:  tract_diffusion (48 FA/MD + clinical)"
echo "Extras:    GMAE + ACE + higher-order line graph"
echo "=============================================="

"${PYTHON}" training_routine/train.py \
  --data-root "${DATA_ROOT}" \
  --pairs-csv pairs.csv \
  --output-dir "${OUT_DIR}" \
  --modality tract_diffusion \
  --num-structural 48 \
  --in-channels 2 \
  --preintegrated-clinical-nodes \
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
  --batch-size 16 \
  --n-splits 5 \
  --enable-gmae \
  --gmae-loss-weight 0.1 \
  --gmae-mask-ratio 0.3 \
  --enable-ace-loss \
  --ace-loss-weight 0.1 \
  --enable-line-graph \
  --device cuda

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Checkpoints under: ${OUT_DIR}/"
echo "=============================================="
