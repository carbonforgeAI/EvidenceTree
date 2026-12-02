#!/bin/bash
#SBATCH --job-name=et-lss-eval-reduce
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail
PROJECT_ROOT="${1:?project root is required}"
RUN_ROOT="${2:?run root is required}"
SETUP_ROOT="${3:?verified simulator setup root is required}"
PREREGISTRATION="${4:?global evaluator preregistration is required}"
[[ "$PROJECT_ROOT" == /* && "$RUN_ROOT" == /* && "$SETUP_ROOT" == /* \
   && "$PREREGISTRATION" == /* ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "project root"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$SETUP_ROOT" "setup root"
[[ -f "$PREREGISTRATION" && ! -L "$PREREGISTRATION" ]] || exit 64
require_compute_node

HOST_PYTHON="$SETUP_ROOT/host-agent-python/bin/python3.10"
PUBLISH_ROOT="$RUN_ROOT/interleaved-evaluator"
CELLS="$PUBLISH_ROOT/cells"
LOCAL_OUTPUT="$EVIDENCETREE_TASK_TMPDIR/evaluator-bank.json"
[[ -d "$CELLS" ]] || exit 65

PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.interleaved_oracle reduce \
    --preregistration "$PREREGISTRATION" \
    --cells-root "$CELLS" --output "$LOCAL_OUTPUT" >/dev/null

DESTINATION="$PUBLISH_ROOT/evaluator-bank.json"
INCOMING="$PUBLISH_ROOT/.evaluator-bank.json.incoming-${SLURM_JOB_ID}"
if [[ -e "$DESTINATION" ]]; then
    cmp -s "$LOCAL_OUTPUT" "$DESTINATION" || exit 65
elif [[ ! -e "$INCOMING" ]]; then
    install -m 600 "$LOCAL_OUTPUT" "$INCOMING"
    mv "$INCOMING" "$DESTINATION"
fi
