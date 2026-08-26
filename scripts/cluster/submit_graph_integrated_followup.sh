#!/usr/bin/env bash
# Submit graph-integrated follow-up: posttrain atlas first, then zygosity-prior retrain.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/create_env.sh"
mkdir -p "${LOG_DIR}/slurm"

# Posttrain uses existing twinsuk_comorb_graph_integrated_multitask checkpoints.
sbatch "${SCRIPT_DIR}/slurm/19b_posttrain_graph_integrated_multitask.sbatch"

# Tuned retrain can start independently (QOS may serialize GPUs).
sbatch "${SCRIPT_DIR}/slurm/19_train_comorb_graph_zygosity_prior.sbatch"

echo "Submitted 19b (graph-integrated posttrain atlas) then 19 (zygosity-prior retrain)."
