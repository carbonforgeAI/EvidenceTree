#!/bin/bash

# Submit a fresh fallback evaluator DAG. The cancelled primary jobs are never
# dependencies of this DAG.
set -euo pipefail
PROJECT_ROOT="${1:?staged fallback source root is required}"
RUN_ROOT="${2:?run root is required}"
FROZEN_EVALUATOR_SOURCE="${3:?separately frozen evaluator source is required}"
EVALUATOR_SETUP_ROOT="${4:?evaluator setup root is required}"
PREREGISTRATION="${5:?global evaluator preregistration is required}"
PRECOMMIT="${6:?two-turn precommit is required}"
SCIENTIST_RECEIPT="${7:?scientist launch receipt is required}"
FALLBACK_ARRAY_JOB_ID="${8:?fallback scientist array job id is required}"
MAX_PARALLEL="${9:-64}"
[[ "$PROJECT_ROOT" == /* && "$RUN_ROOT" == /* \
   && "$FROZEN_EVALUATOR_SOURCE" == /* && "$EVALUATOR_SETUP_ROOT" == /* \
   && "$PREREGISTRATION" == /* && "$PRECOMMIT" == /* \
   && "$SCIENTIST_RECEIPT" == /* ]] || exit 64
[[ "$FALLBACK_ARRAY_JOB_ID" =~ ^[0-9]+$ ]] || exit 64
[[ "$MAX_PARALLEL" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "staged fallback source"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$FROZEN_EVALUATOR_SOURCE" "frozen evaluator source"
require_absolute_directory "$EVALUATOR_SETUP_ROOT" "evaluator setup root"
[[ -f "$PREREGISTRATION" && ! -L "$PREREGISTRATION" \
   && -f "$PRECOMMIT" && ! -L "$PRECOMMIT" \
   && -f "$SCIENTIST_RECEIPT" && ! -L "$SCIENTIST_RECEIPT" ]] || exit 64

HOST_PYTHON="$EVALUATOR_SETUP_ROOT/host-agent-python/bin/python3.10"
VERIFY=(env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
    PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src"
    "$HOST_PYTHON" -B -m
    benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit)
"${VERIFY[@]}" verify-launch-receipt \
    --staged-source "$PROJECT_ROOT" --run-root "$RUN_ROOT" \
    --precommit "$PRECOMMIT" --receipt "$SCIENTIST_RECEIPT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --evaluator-setup-root "$EVALUATOR_SETUP_ROOT" \
    --array-job-id "$FALLBACK_ARRAY_JOB_ID" >/dev/null

SCHEDULER_ROOT="$RUN_ROOT/two-turn-fallback-evaluation/logs"
mkdir -p "$SCHEDULER_ROOT"
chmod 700 "$RUN_ROOT/two-turn-fallback-evaluation" "$SCHEDULER_ROOT"
EVALUATION_RECEIPT="$RUN_ROOT/two-turn-fallback-evaluation-launch-receipt.json"
[[ ! -e "$EVALUATION_RECEIPT" && ! -L "$EVALUATION_RECEIPT" ]] || exit 65

submit() {
    local held="$1" dependency="$2" name="$3"
    shift 3
    local hold_args=()
    [[ "$held" == no ]] || hold_args=(--hold)
    sbatch --parsable --export=NONE --chdir="$SCHEDULER_ROOT" \
        "${hold_args[@]}" --dependency="$dependency" \
        --output="$SCHEDULER_ROOT/$name-%A_%a.out" \
        --error="$SCHEDULER_ROOT/$name-%A_%a.err" "$@"
}

FALLBACK_DEPENDENCY="afterok:$FALLBACK_ARRAY_JOB_ID"
EVALUATOR_JOB_ID="$(submit yes "$FALLBACK_DEPENDENCY" evaluator \
    --array="0-127%${MAX_PARALLEL}" \
    "$FROZEN_EVALUATOR_SOURCE/slurm/llmservingsim_mcp_pilot/interleaved_evaluator_cell.sbatch" \
    "$FROZEN_EVALUATOR_SOURCE" "$RUN_ROOT" "$EVALUATOR_SETUP_ROOT" \
    "$PREREGISTRATION")"
[[ "$EVALUATOR_JOB_ID" =~ ^[0-9]+$ ]] || exit 65
AUDIT_JOB_ID="$(submit yes "$FALLBACK_DEPENDENCY" audit \
    "$PROJECT_ROOT/slurm/llmservingsim_mcp_pilot/audit_two_turn_fallback.sbatch" \
    "$PROJECT_ROOT" "$RUN_ROOT" "$EVALUATOR_SETUP_ROOT")"
[[ "$AUDIT_JOB_ID" =~ ^[0-9]+$ ]] || exit 65
REDUCER_DEPENDENCY="afterok:$EVALUATOR_JOB_ID"
REDUCER_JOB_ID="$(submit no "$REDUCER_DEPENDENCY" reduce \
    "$PROJECT_ROOT/slurm/llmservingsim_mcp_pilot/reduce_two_turn_fallback_evaluator.sbatch" \
    "$PROJECT_ROOT" "$RUN_ROOT" "$EVALUATOR_SETUP_ROOT" "$PREREGISTRATION" \
    "$FROZEN_EVALUATOR_SOURCE" "$PRECOMMIT" "$SCIENTIST_RECEIPT" \
    "$EVALUATION_RECEIPT")"
[[ "$REDUCER_JOB_ID" =~ ^[0-9]+$ ]] || exit 65
SCORE_DEPENDENCY="afterok:$REDUCER_JOB_ID:$AUDIT_JOB_ID"
SCORE_JOB_ID="$(submit no "$SCORE_DEPENDENCY" score \
    "$PROJECT_ROOT/slurm/llmservingsim_mcp_pilot/score_two_turn_fallback.sbatch" \
    "$PROJECT_ROOT" "$RUN_ROOT" "$EVALUATOR_SETUP_ROOT" "$PREREGISTRATION" \
    "$FROZEN_EVALUATOR_SOURCE" "$PRECOMMIT" "$SCIENTIST_RECEIPT" \
    "$EVALUATION_RECEIPT")"
[[ "$SCORE_JOB_ID" =~ ^[0-9]+$ ]] || exit 65

"${VERIFY[@]}" write-evaluation-launch-receipt \
    --staged-source "$PROJECT_ROOT" --run-root "$RUN_ROOT" \
    --precommit "$PRECOMMIT" --receipt "$SCIENTIST_RECEIPT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --evaluator-setup-root "$EVALUATOR_SETUP_ROOT" \
    --preregistration "$PREREGISTRATION" \
    --fallback-array-job-id "$FALLBACK_ARRAY_JOB_ID" \
    --evaluator-array-job-id "$EVALUATOR_JOB_ID" --audit-job-id "$AUDIT_JOB_ID" \
    --reducer-job-id "$REDUCER_JOB_ID" --score-job-id "$SCORE_JOB_ID" \
    --evaluator-dependency "$FALLBACK_DEPENDENCY" \
    --audit-dependency "$FALLBACK_DEPENDENCY" \
    --reducer-dependency "$REDUCER_DEPENDENCY" \
    --score-dependency "$SCORE_DEPENDENCY" --output "$EVALUATION_RECEIPT" >/dev/null

scontrol release "$EVALUATOR_JOB_ID"
scontrol release "$AUDIT_JOB_ID"
printf 'evaluator=%s\naudit=%s\nreduce=%s\nscore=%s\nreceipt=%s\n' \
    "$EVALUATOR_JOB_ID" "$AUDIT_JOB_ID" "$REDUCER_JOB_ID" "$SCORE_JOB_ID" \
    "$EVALUATION_RECEIPT"
