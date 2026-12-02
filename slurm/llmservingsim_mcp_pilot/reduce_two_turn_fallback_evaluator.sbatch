#!/bin/bash
#SBATCH --job-name=et-lss-two-turn-reduce
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail
PROJECT_ROOT="${1:?staged fallback source is required}"
RUN_ROOT="${2:?run root is required}"
EVALUATOR_SETUP_ROOT="${3:?evaluator setup root is required}"
PREREGISTRATION="${4:?global evaluator preregistration is required}"
FROZEN_EVALUATOR_SOURCE="${5:?frozen evaluator source is required}"
PRECOMMIT="${6:?two-turn precommit is required}"
SCIENTIST_RECEIPT="${7:?scientist launch receipt is required}"
EVALUATION_RECEIPT="${8:?evaluation launch receipt is required}"
[[ "$PROJECT_ROOT" == /* && "$RUN_ROOT" == /* && "$EVALUATOR_SETUP_ROOT" == /* \
   && "$PREREGISTRATION" == /* && "$FROZEN_EVALUATOR_SOURCE" == /* \
   && "$PRECOMMIT" == /* && "$SCIENTIST_RECEIPT" == /* \
   && "$EVALUATION_RECEIPT" == /* ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "staged fallback source"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$EVALUATOR_SETUP_ROOT" "evaluator setup root"
require_absolute_directory "$FROZEN_EVALUATOR_SOURCE" "frozen evaluator source"
[[ -f "$PREREGISTRATION" && ! -L "$PREREGISTRATION" ]] || exit 64

HOST_PYTHON="$EVALUATOR_SETUP_ROOT/host-agent-python/bin/python3.10"
VERIFY=(env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
    PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src"
    "$HOST_PYTHON" -B -m
    benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit)
"${VERIFY[@]}" verify-evaluation-launch-receipt \
    --staged-source "$PROJECT_ROOT" --precommit "$PRECOMMIT" \
    --scientist-receipt "$SCIENTIST_RECEIPT" \
    --evaluation-receipt "$EVALUATION_RECEIPT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --evaluator-setup-root "$EVALUATOR_SETUP_ROOT" >/dev/null

# Execute the committed reducer from the separately frozen evaluator tree.
bash "$FROZEN_EVALUATOR_SOURCE/slurm/llmservingsim_mcp_pilot/reduce_interleaved_evaluator.sbatch" \
    "$FROZEN_EVALUATOR_SOURCE" "$RUN_ROOT" "$EVALUATOR_SETUP_ROOT" \
    "$PREREGISTRATION"

POST_RECEIPT="$RUN_ROOT/interleaved-evaluator/frozen-evaluator-source-post.json"
"${VERIFY[@]}" verify-frozen-evaluator-source \
    --staged-source "$PROJECT_ROOT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --output "$POST_RECEIPT" >/dev/null
