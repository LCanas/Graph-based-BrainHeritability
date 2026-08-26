#!/bin/bash
#SBATCH --job-name=latent_herit_reg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/latent_heritability_regularized_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/latent_heritability_regularized_%j.err

# T1 structural + cross-attn zygosity-prioritised run with:
#   - Latent heritability regularizer (MZ→1, DZ→0.5, UNREL→0)
#   - Adaptive triplet margins (MZ→0.7, DZ→0.3)
#   - Same core recipe as 34 (256→128→64, γ_zyg=3, focal α_dz=2, DropEdge, Pareto)
# Report fold_*_best_classification.pt for embAUC / zygAUC; treat h² as secondary.
#
# Submit:
#   sbatch scripts/cluster/slurm/37_run_latent_heritability_regularized.sbatch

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

DATA_ROOT="${COHORT_DIR}"
TRACT_ROOT="${REPO_ROOT}/data/processed/diffusion_pipeline"
OUT_DIR="${REPO_ROOT}/runs/37_latent_heritability_regularized"

PAIRS="pairs_valid.csv"
if [[ ! -f "${DATA_ROOT}/${PAIRS}" ]]; then
  PAIRS="pairs.csv"
fi

echo "=============================================="
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Data root: ${DATA_ROOT}"
echo "Tract root:${TRACT_ROOT}"
echo "Output:    ${OUT_DIR}"
echo "Priority:  embAUC / zygAUC (γ_zyg=3, γ_kin=0.5, 64-D, xattn→heads)"
echo "Herit reg: weight=0.5 (MZ→1, DZ→0.5, UNREL→0)"
echo "Triplet:   m_dz=0.3, m_unrel=0.7 (legacy m=0.5)"
echo "Focal:     γ=2.0, α=1.0, α_dz=2.0, α_mz=1.0"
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
  --weight-zygosity 3.0 \
  --weight-kinship 0.5 \
  --weight-graph-reg 1.0 \
  --weight-herit-reg 0.5 \
  --use-pareto-selection \
  --use-focal-loss \
  --focal-gamma 2.0 \
  --focal-alpha 1.0 \
  --focal-alpha-dz 2.0 \
  --focal-alpha-mz 1.0 \
  --dropedge-prob 0.15 \
  --pooling topk \
  --topk-ratio 0.5 \
  --num-communities 4 \
  --use-triplet-loss \
  --triplet-margin 0.5 \
  --triplet-margin-dz 0.3 \
  --triplet-margin-unrel 0.7 \
  --include-zygosities MZ DZ UNREL \
  --gcn-channel-dims 256 128 64 \
  --projection-dim 64 \
  --num-layers 3 \
  --max-epochs 50 \
  --batch-size 8 \
  --n-splits 5 \
  --enable-cross-attention \
  --tract-data-root "${TRACT_ROOT}" \
  --structural-data-root "${DATA_ROOT}" \
  --device cuda

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Checkpoints under: ${OUT_DIR}/"
echo "Use fold_*_best_classification.pt for zyg/emb AUC reporting."
echo "=============================================="
