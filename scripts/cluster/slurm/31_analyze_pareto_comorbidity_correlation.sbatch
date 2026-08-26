#!/bin/bash
#SBATCH --job-name=gnn_pareto_comorb_corr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Avoid A100 nodes with CUDA 12.2 drivers — env_gnn is torch 2.11+cu130.
#SBATCH --constraint=h200|l40s|b200
#SBATCH --exclude=erc-hpc-comp[031-040],erc-hpc-comp034
#SBATCH --output=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/pareto_comorb_corr_%j.out
#SBATCH --error=/scratch/users/k22030155/NeuroSpectral-GNN/logs/slurm/pareto_comorb_corr_%j.err

# Encode MZ/DZ pairs from Pareto checkpoints and correlate latent twin
# distance with absolute twin comorbidity deltas. Writes:
#   {run_dir}/plots/pareto_comorbidity_distance_correlation.png
#   {run_dir}/plots/pareto_comorbidity_distance_correlations.json
#   {run_dir}/plots/pareto_comorbidity_latent_deltas.csv
#
# Fixes prior failed jobs:
#   35857365 — source: not found (must run under bash, not sh)
#   35862230 — CUDA 12.2 A100 incompatible with env_gnn cu130

set -euo pipefail

REPO_ROOT="/scratch/users/k22030155/NeuroSpectral-GNN"
cd "${REPO_ROOT}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/env_gnn/bin/activate"
# shellcheck source=/dev/null
source "${REPO_ROOT}/scripts/cluster/create_env.sh"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/logs/slurm"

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

RUN_DIR="${REPO_ROOT}/runs/twinsuk_comorb_graph_integrated_pareto_focal_dropedge"

echo "=============================================="
echo "Job:       ${SLURM_JOB_ID:-local}"
echo "Host:      $(hostname)"
echo "Started:   $(date -Is)"
echo "Run dir:   ${RUN_DIR}"
echo "Plots →:   ${RUN_DIR}/plots/"
echo "=============================================="

"${PYTHON}" scripts/analyze_pareto_comorbidity_correlation.py \
  --run-dir "${RUN_DIR}" \
  --device cuda \
  --split val

echo "=============================================="
echo "Finished:  $(date -Is)"
echo "Chart:     ${RUN_DIR}/plots/pareto_comorbidity_distance_correlation.png"
echo "=============================================="
