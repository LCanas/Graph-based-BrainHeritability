#!/usr/bin/env bash
# Submit zygosity-prioritized multitask retrain (γ_zyg=1.5, γ_kin=0.5, λ_reg=2.0).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
mkdir -p "${LOG_DIR}/slurm"

sbatch "${SCRIPT_DIR}/slurm/19_train_comorb_graph_zygosity_prior.sbatch"

echo "Submitted 19 (graph_integrated zygosity-prioritized multitask weights)."
