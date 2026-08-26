#!/bin/bash
#SBATCH --job-name=disc_run38
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/disc_eval_run38_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/disc_eval_run38_%j.err

# Pairwise environmental discordance sensitivity for Run 38 (38_emb_auc_push):
#   - Uses fold_*_best_classification.pt (AUC-first)
#   - 9 discordance bins: education / BMI / activity (Low/Mid/High)
#   - Regenerates Fig 4.4d absolute-vs-discordance comparison forest

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/logs/slurm" "${REPO_ROOT}/results"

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

POP_RUN="${REPO_ROOT}/runs/38_emb_auc_push"
ABS_MASTER="${REPO_ROOT}/results/sensitivity_eval_only_run38_emb_auc_push_master.json"
DISC_MASTER="${REPO_ROOT}/results/sensitivity_eval_only_run38_emb_auc_push_discordance_master.json"
FIG_DIR="${REPO_ROOT}/outputs/results_figures"

echo "=============================================="
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Run dir:   ${POP_RUN}"
echo "Checkpoints: fold_*_best_classification.pt"
echo "Discordance master: ${DISC_MASTER}"
echo "=============================================="

"${PYTHON}" scripts/evaluate_sensitivity_comorb.py \
  --python "${PYTHON}" \
  --slice-mode discordance \
  --population-run-dir "${POP_RUN}" \
  --master-json "${DISC_MASTER}" \
  --output-prefix run38_disc \
  --checkpoint-kind classification \
  --min-pairs 5 \
  --skip-atlas \
  --device cuda \
  --continue-on-error

echo "Regenerating Fig 4.4d absolute vs discordance comparison..."

"${PYTHON}" analysis/generate_results_figures.py \
  --runs_dir "${REPO_ROOT}/runs" \
  --edge_csv "${REPO_ROOT}/outputs/edge_analysis/edge_heritability.csv" \
  --sensitivity_json "${ABS_MASTER}" \
  --discordance_json "${DISC_MASTER}" \
  --out_dir "${FIG_DIR}" \
  --figures 4.4d \
  --device cuda \
  --log-level INFO

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Master:    ${DISC_MASTER}"
echo "Per-stratum eval under: runs/sensitivity_eval_only/run38_disc_*/"
echo "Fig 4.4d:  ${FIG_DIR}/fig4_4_sensitivity_forest_discordance_comparison.png"
echo "=============================================="
