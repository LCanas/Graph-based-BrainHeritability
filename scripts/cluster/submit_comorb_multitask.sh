#!/usr/bin/env bash
# Submit comorbidity multi-task trains: late fusion + graph-integrated.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
mkdir -p "${LOG_DIR}/slurm"

sbatch "${SCRIPT_DIR}/slurm/18_train_comorb_late_fusion.sbatch"
sbatch "${SCRIPT_DIR}/slurm/18b_train_comorb_graph_integrated.sbatch"

echo "Submitted 18 (late_fusion) and 18b (graph_integrated) comorbidity multitask jobs."
