#!/bin/bash
#SBATCH --job-name=mlp_mm_sp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/multimodal_mlp_sparsity_baseline_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/multimodal_mlp_sparsity_baseline_%j.err

# Multimodal MLP baseline (no GNN):
#   - Flatten 68×2 CT/SA + 48×2 FA/MD → 232-D per twin
#   - MLP 232→128→64 with L1 sparsity on input weights (--weight-sparsity 1e-4)
#   - Dual-modality token collate (same overlap filter as xattn; no bridge)
#   - Asymmetric zygosity Focal Loss + multitask heads + triplet
#
# Submit:
#   sbatch scripts/cluster/slurm/36_run_multimodal_mlp_sparsity_baseline.sbatch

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

STRUCT_ROOT="${COHORT_DIR}"
TRACT_ROOT="${REPO_ROOT}/data/processed/diffusion_pipeline"
OUT_DIR="${REPO_ROOT}/runs/multimodal_mlp_sparsity_baseline"

PAIRS="pairs_valid.csv"
if [[ ! -f "${STRUCT_ROOT}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

if [[ ! -d "${STRUCT_ROOT}/subjects" ]]; then
  echo "ERROR: missing structural subjects: ${STRUCT_ROOT}/subjects" >&2
  exit 1
fi
if [[ ! -d "${TRACT_ROOT}/subjects" ]]; then
  echo "ERROR: missing tract subjects: ${TRACT_ROOT}/subjects" >&2
  exit 1
fi

echo "=============================================="
echo "Experiment: multimodal_mlp_sparsity_baseline"
echo "Job:        ${SLURM_JOB_ID:-local}"
echo "Host:       $(hostname)"
echo "Started:    $(date -Is)"
echo "Struct:     ${STRUCT_ROOT}"
echo "Tract:      ${TRACT_ROOT}"
echo "Output:     ${OUT_DIR}"
echo "Model:      mlp 232→128→64, L1 weight_sparsity=1e-4"
echo "Focal:      γ=2.0 α_dz=2.0 α_mz=1.0"
echo "=============================================="

"${PYTHON}" training_routine/train.py \
  --data-root "${STRUCT_ROOT}" \
  --pairs-csv "${PAIRS}" \
  --output-dir "${OUT_DIR}" \
  --model-type mlp \
  --weight-sparsity 1e-4 \
  --modality structural \
  --in-channels 2 \
  --num-structural 68 \
  --structural-data-root "${STRUCT_ROOT}" \
  --tract-data-root "${TRACT_ROOT}" \
  --enable-cross-attention \
  --use-multitask-heads \
  --weight-zygosity 3.0 \
  --weight-kinship 0.5 \
  --weight-graph-reg 1.0 \
  --use-pareto-selection \
  --use-focal-loss \
  --focal-gamma 2.0 \
  --focal-alpha 1.0 \
  --focal-alpha-dz 2.0 \
  --focal-alpha-mz 1.0 \
  --dropedge-prob 0.0 \
  --use-triplet-loss \
  --include-zygosities MZ DZ UNREL \
  --projection-dim 64 \
  --projection-hidden 64 \
  --max-epochs 50 \
  --batch-size 8 \
  --n-splits 5 \
  --device cuda

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Checkpoints under: ${OUT_DIR}/"
echo "=============================================="
