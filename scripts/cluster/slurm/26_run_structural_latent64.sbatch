#!/bin/bash
#SBATCH --job-name=gnn_struct_l64
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/structural_latent64_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/structural_latent64_%j.err

# Structural CT/SA multitask — 64-D encoder latent (128-D twin concat).
# Entrypoint is training_routine/train.py (there is no src/training/run_multitask.py).
# Latent width is the final GCN channel (--gcn-channel-dims … 64).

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

# Real CT/SA cohort (there is no data/processed/structural_pipeline).
DATA_ROOT="${COHORT_DIR}"
OUT_DIR="${REPO_ROOT}/runs/twinsuk_structural_pareto_focal_dropedge_latent64"

PAIRS="pairs_valid.csv"
if [[ ! -f "${DATA_ROOT}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

echo "=============================================="
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Repo:      ${REPO_ROOT}"
echo "Data root: ${DATA_ROOT}"
echo "Pairs:     ${PAIRS}"
echo "Output:    ${OUT_DIR}"
echo "Python:    ${PYTHON:-$(which python)}"
echo "Latent:    64-D encoder / 128-D twin concat (gcn 256→128→64)"
echo "Upgrades:  Pareto + Focal + DropEdge + dual specialized checkpoints"
echo "=============================================="

"${PYTHON}" training_routine/train.py \
  --data-root "${DATA_ROOT}" \
  --pairs-csv "${PAIRS}" \
  --output-dir "${OUT_DIR}" \
  --modality structural \
  --num-structural 68 \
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
  --gcn-channel-dims 256 128 64 \
  --projection-dim 64 \
  --num-layers 3 \
  --max-epochs 50 \
  --batch-size 16 \
  --n-splits 5 \
  --device cuda

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Checkpoints under: ${OUT_DIR}/"
echo "=============================================="
