#!/bin/bash
#SBATCH --job-name=diff_mm_af
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=16:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/diffusion_primary_multimodal_asym_focal_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/diffusion_primary_multimodal_asym_focal_%j.err

# Experiment tag: diffusion_primary_multimodal_asym_focal
#
# Diffusion-primary multimodal twin GNN:
#   - GNN trunk: 48-tract FA/MD graphs (--modality tract_diffusion)
#   - Cross-attention: 68 CT/SA queries ← 48 tract FA/MD keys/values
#   - Asymmetric zygosity Focal Loss: α_dz=2.0, α_mz=1.0 (DZ=0, MZ=1)
#   - Zygosity-prioritised heads (γ_zyg=3.0, γ_kin=0.5), 64-D, no GMAE/ACE
#
# Submit:
#   sbatch scripts/cluster/slurm/35_run_diffusion_primary_multimodal_asym_focal.sbatch
# Tail:
#   tail -f logs/slurm/diffusion_primary_multimodal_asym_focal_<JOBID>.out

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

TRACT_ROOT="${REPO_ROOT}/data/processed/diffusion_pipeline"
STRUCT_ROOT="${COHORT_DIR}"
OUT_DIR="${REPO_ROOT}/runs/diffusion_primary_multimodal_asym_focal"
EXP_TAG="diffusion_primary_multimodal_asym_focal"

if [[ ! -d "${TRACT_ROOT}/subjects" ]]; then
  echo "ERROR: missing staged tract subjects dir: ${TRACT_ROOT}/subjects" >&2
  exit 1
fi
if [[ ! -f "${TRACT_ROOT}/pairs.csv" ]]; then
  echo "ERROR: missing pairs table: ${TRACT_ROOT}/pairs.csv" >&2
  exit 1
fi
if [[ ! -d "${STRUCT_ROOT}/subjects" ]]; then
  echo "ERROR: missing structural subjects dir: ${STRUCT_ROOT}/subjects" >&2
  exit 1
fi

echo "=============================================="
echo "Experiment: ${EXP_TAG}"
echo "Job:        ${SLURM_JOB_ID:-local}"
echo "Host:       $(hostname)"
echo "Started:    $(date -Is)"
echo "Tract root: ${TRACT_ROOT}  (GNN trunk + tract tokens)"
echo "Struct root:${STRUCT_ROOT}  (CT/SA bridge tokens)"
echo "Output:     ${OUT_DIR}"
echo "Trunk:      tract_diffusion (48 FA/MD, preintegrated clinical)"
echo "Bridge:     CrossModalAttention (struct Q ← tract K/V)"
echo "Focal:      γ=2.0, α=1.0, α_dz=2.0, α_mz=1.0 (DZ upweighted)"
echo "Heads:      γ_zyg=3.0, γ_kin=0.5, 64-D, Pareto, DropEdge"
echo "=============================================="

"${PYTHON}" training_routine/train.py \
  --data-root "${TRACT_ROOT}" \
  --pairs-csv pairs.csv \
  --output-dir "${OUT_DIR}" \
  --modality tract_diffusion \
  --num-structural 48 \
  --in-channels 2 \
  --preintegrated-clinical-nodes \
  --learnable-edges \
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
  --batch-size 8 \
  --n-splits 5 \
  --enable-cross-attention \
  --tract-data-root "${TRACT_ROOT}" \
  --structural-data-root "${STRUCT_ROOT}" \
  --device cuda

echo "=============================================="
echo "Experiment: ${EXP_TAG}"
echo "Finished:   $(date -Is)"
echo "Checkpoints under: ${OUT_DIR}/"
echo "Use fold_*_best_classification.pt for zyg AUC reporting."
echo "TensorBoard: ${OUT_DIR}/fold_XX/tb"
echo "=============================================="
