#!/bin/bash

set -euo pipefail
PROJECT_ROOT="${1:?project root is required}"
RUN_ROOT="${2:?run root is required}"
SETUP_ROOT="${3:?verified simulator setup root is required}"
PRECOMMIT="${4:?concrete two-turn precommit is required}"
FROZEN_EVALUATOR_SOURCE="${5:?separately frozen evaluator source is required}"
EVALUATOR_SETUP_ROOT="${6:?frozen evaluator setup root is required}"
MAX_PARALLEL="${7:-8}"
[[ "$PROJECT_ROOT" == /* && "$RUN_ROOT" == /* && "$SETUP_ROOT" == /* \
   && "$PRECOMMIT" == /* && "$FROZEN_EVALUATOR_SOURCE" == /* \
   && "$EVALUATOR_SETUP_ROOT" == /* ]] || exit 64
[[ "$MAX_PARALLEL" =~ ^[1-8]$ ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "project root"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$SETUP_ROOT" "setup root"
require_absolute_directory "$FROZEN_EVALUATOR_SOURCE" "frozen evaluator source"
require_absolute_directory "$EVALUATOR_SETUP_ROOT" "evaluator setup root"
[[ -f "$PRECOMMIT" && ! -L "$PRECOMMIT" ]] || exit 64

HOST_PYTHON="$SETUP_ROOT/host-agent-python/bin/python3.10"
[[ -x "$HOST_PYTHON" ]] || exit 65
env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit verify \
    --staged-source "$PROJECT_ROOT" \
    --run-root "$RUN_ROOT" \
    --precommit "$PRECOMMIT" >/dev/null

PUBLISH_ROOT="$RUN_ROOT/two-turn-fallback"
[[ ! -e "$PUBLISH_ROOT/evidencetree" && ! -e "$PUBLISH_ROOT/no_evidencetree" ]] || {
    echo "two-turn fallback already has episode output" >&2
    exit 65
}
mkdir -p "$PUBLISH_ROOT/logs"
chmod 700 "$PUBLISH_ROOT" "$PUBLISH_ROOT/logs"
LAUNCH_RECEIPT="$RUN_ROOT/two-turn-fallback-launch-receipt.json"
[[ ! -e "$LAUNCH_RECEIPT" && ! -L "$LAUNCH_RECEIPT" ]] || exit 65
ARRAY_JOB_ID="$(sbatch --parsable --hold --export=NONE --chdir="$PUBLISH_ROOT" \
    --array="0-7%${MAX_PARALLEL}" \
    --output="$PUBLISH_ROOT/logs/slurm-%A_%a.out" \
    --error="$PUBLISH_ROOT/logs/slurm-%A_%a.err" \
    "$PROJECT_ROOT/slurm/llmservingsim_mcp_pilot/two_turn_fallback.sbatch" \
    "$PROJECT_ROOT" "$RUN_ROOT" "$SETUP_ROOT" "$PRECOMMIT" \
    "$LAUNCH_RECEIPT" "$FROZEN_EVALUATOR_SOURCE" "$EVALUATOR_SETUP_ROOT")"
[[ "$ARRAY_JOB_ID" =~ ^[0-9]+$ ]] || exit 65
env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit \
    write-launch-receipt \
    --staged-source "$PROJECT_ROOT" \
    --run-root "$RUN_ROOT" \
    --precommit "$PRECOMMIT" \
    --array-job-id "$ARRAY_JOB_ID" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --evaluator-setup-root "$EVALUATOR_SETUP_ROOT" \
    --output "$LAUNCH_RECEIPT" >/dev/null
scontrol release "$ARRAY_JOB_ID"
echo "$ARRAY_JOB_ID"
