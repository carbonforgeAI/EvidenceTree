#!/bin/bash
#SBATCH --job-name=et-lss-two-turn-score
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail
PROJECT_ROOT="${1:?staged source root is required}"
RUN_ROOT="${2:?run root is required}"
SETUP_ROOT="${3:?verified simulator setup root is required}"
PREREGISTRATION="${4:?global evaluator preregistration is required}"
FROZEN_EVALUATOR_SOURCE="${5:?frozen evaluator source is required}"
PRECOMMIT="${6:?two-turn precommit is required}"
SCIENTIST_RECEIPT="${7:?scientist launch receipt is required}"
EVALUATION_RECEIPT="${8:?evaluation launch receipt is required}"
[[ "$PROJECT_ROOT" == /* && "$RUN_ROOT" == /* && "$SETUP_ROOT" == /* \
   && "$PREREGISTRATION" == /* && "$FROZEN_EVALUATOR_SOURCE" == /* \
   && "$PRECOMMIT" == /* && "$SCIENTIST_RECEIPT" == /* \
   && "$EVALUATION_RECEIPT" == /* ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "staged source root"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$SETUP_ROOT" "setup root"
require_absolute_directory "$FROZEN_EVALUATOR_SOURCE" "frozen evaluator source"
[[ -f "$PREREGISTRATION" && ! -L "$PREREGISTRATION" ]] || exit 64
require_compute_node

HOST_PYTHON="$SETUP_ROOT/host-agent-python/bin/python3.10"
EPISODES_ROOT="$RUN_ROOT/two-turn-fallback"
BANK_ROOT="$RUN_ROOT/interleaved-evaluator"
EVALUATOR_BANK="$BANK_ROOT/evaluator-bank.json"
FALLBACK_AUDIT="$RUN_ROOT/two-turn-fallback-audit/two-turn-campaign-audit.json"
LOCAL_GATE="$EVIDENCETREE_TASK_TMPDIR/verified-two-turn-campaign-audit.json"
LOCAL_REAUDIT="$EVIDENCETREE_TASK_TMPDIR/recomputed-two-turn-campaign-audit.json"
LOCAL_OUTPUT="$EVIDENCETREE_TASK_TMPDIR/two-turn-fallback-score.json"
LOCAL_SOURCE_POST="$EVIDENCETREE_TASK_TMPDIR/frozen-evaluator-source-post.json"
SOURCE_POST="$BANK_ROOT/frozen-evaluator-source-post.json"
[[ -f "$EVALUATOR_BANK" && ! -L "$EVALUATOR_BANK" ]] || exit 65
[[ -f "$FALLBACK_AUDIT" && ! -L "$FALLBACK_AUDIT" ]] || exit 65
[[ -f "$SOURCE_POST" && ! -L "$SOURCE_POST" ]] || exit 65

env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit \
    verify-evaluation-launch-receipt --staged-source "$PROJECT_ROOT" \
    --precommit "$PRECOMMIT" --scientist-receipt "$SCIENTIST_RECEIPT" \
    --evaluation-receipt "$EVALUATION_RECEIPT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --evaluator-setup-root "$SETUP_ROOT" >/dev/null
env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit \
    verify-frozen-evaluator-source --staged-source "$PROJECT_ROOT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --output "$LOCAL_SOURCE_POST" >/dev/null
cmp -s "$LOCAL_SOURCE_POST" "$SOURCE_POST" || exit 65

# This deliberately rejects the primary published_bundle_audit schema.  Only
# eight successful two_turn_bundle_audit checks authorize this scorer.
env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.two_turn_bundle_audit \
    --verify-campaign-audit "$FALLBACK_AUDIT" --output "$LOCAL_GATE" >/dev/null
env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.two_turn_bundle_audit \
    --episodes-root "$EPISODES_ROOT" --staged-source "$PROJECT_ROOT" \
    --output "$LOCAL_REAUDIT" >/dev/null
cmp -s "$LOCAL_GATE" "$LOCAL_REAUDIT" || exit 65

env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.interleaved_oracle score-campaign \
    --episodes-root "$EPISODES_ROOT" --preregistration "$PREREGISTRATION" \
    --evaluator-bank "$EVALUATOR_BANK" \
    --expected-pairs 4 --output "$LOCAL_OUTPUT" >/dev/null

DESTINATION="$BANK_ROOT/two-turn-fallback-score.json"
INCOMING="$BANK_ROOT/.two-turn-fallback-score.json.incoming-${SLURM_JOB_ID}"
if [[ -e "$DESTINATION" ]]; then
    cmp -s "$LOCAL_OUTPUT" "$DESTINATION" || exit 65
elif [[ ! -e "$INCOMING" ]]; then
    install -m 600 "$LOCAL_OUTPUT" "$INCOMING"
    mv "$INCOMING" "$DESTINATION"
fi
