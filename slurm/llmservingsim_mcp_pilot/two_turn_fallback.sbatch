#!/bin/bash
#SBATCH --job-name=et-lss-two-turn
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=18:00:00
#SBATCH --array=0-7%8
#SBATCH --no-requeue
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail
PROJECT_ROOT="${1:?project root is required}"
RUN_ROOT="${2:?run root is required}"
SETUP_ROOT="${3:?verified simulator setup root is required}"
PRECOMMIT="${4:?concrete two-turn precommit is required}"
LAUNCH_RECEIPT="${5:?held-job launch receipt is required}"
FROZEN_EVALUATOR_SOURCE="${6:?separately frozen evaluator source is required}"
EVALUATOR_SETUP_ROOT="${7:?frozen evaluator setup root is required}"
[[ "$PROJECT_ROOT" == /* && "$RUN_ROOT" == /* && "$SETUP_ROOT" == /* \
   && "$PRECOMMIT" == /* && "$LAUNCH_RECEIPT" == /* \
   && "$FROZEN_EVALUATOR_SOURCE" == /* && "$EVALUATOR_SETUP_ROOT" == /* ]] || exit 64
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-7]$ ]] || exit 64
[[ "${SLURM_ARRAY_JOB_ID:-}" =~ ^[0-9]+$ ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "project root"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$SETUP_ROOT" "setup root"
require_absolute_directory "$FROZEN_EVALUATOR_SOURCE" "frozen evaluator source"
require_absolute_directory "$EVALUATOR_SETUP_ROOT" "evaluator setup root"
[[ -f "$PRECOMMIT" && ! -L "$PRECOMMIT" ]] || exit 64
[[ -f "$LAUNCH_RECEIPT" && ! -L "$LAUNCH_RECEIPT" ]] || exit 64
require_compute_node

HOST_PYTHON="$SETUP_ROOT/host-agent-python/bin/python3.10"
env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit \
    verify-launch-receipt \
    --staged-source "$PROJECT_ROOT" \
    --run-root "$RUN_ROOT" \
    --precommit "$PRECOMMIT" \
    --receipt "$LAUNCH_RECEIPT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --evaluator-setup-root "$EVALUATOR_SETUP_ROOT" \
    --array-job-id "$SLURM_ARRAY_JOB_ID" >/dev/null
load_singularity

PAIR_INDEX=$((SLURM_ARRAY_TASK_ID % 4))
if (( SLURM_ARRAY_TASK_ID < 4 )); then
    CONDITION="evidencetree"
else
    CONDITION="no_evidencetree"
fi
CONFIRMATION_SEED=$((100 + PAIR_INDEX))

ROOT="$EVIDENCETREE_TASK_TMPDIR/two-turn-fallback"
LOCAL_RUNTIME="$ROOT/runtime"
CAMPAIGN_ROOT="$ROOT/campaign"
WORKSPACE="$ROOT/workspace"
TURNS_ROOT="$ROOT/turns"
LOCAL_SUMMARY="$ROOT/result.json"
LOCAL_AUTHENTICATION="$ROOT/two-turn-authentication.json"
TRACE="$CAMPAIGN_ROOT/trace.jsonl"
mkdir -p "$ROOT" "$CAMPAIGN_ROOT" "$WORKSPACE"
chmod 700 "$ROOT" "$CAMPAIGN_ROOT" "$WORKSPACE"
stage_simulator_setup "$SETUP_ROOT" "$LOCAL_RUNTIME"

CODEX_NATIVE="$("$HOST_PYTHON" -B -I -m \
    benchmarks.llmservingsim_discovery.contained_runtime find-codex-native \
    --codex-root "$SETUP_ROOT/codex")"
[[ -x "$CODEX_NATIVE" ]] || exit 65
[[ "$("$CODEX_NATIVE" --version)" == "codex-cli 0.148.0" ]] || exit 65
USER_HOME="$(getent passwd "$(id -u)" | cut -d: -f6)"
SECRET_FILE="$USER_HOME/.config/evidencetree/openai-api-key"

PUBLISH_ROOT="$RUN_ROOT/two-turn-fallback/$CONDITION/episode-${PAIR_INDEX}-${SLURM_JOB_ID}"
mkdir -p "$PUBLISH_ROOT"
chmod 700 "$PUBLISH_ROOT"
LEDGER="$PUBLISH_ROOT/authorization-ledger.json"
RUNNER="$PROJECT_ROOT/slurm/llmservingsim_mcp_pilot/run_two_turn_fallback.py"

set +e
env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B "$RUNNER" \
    --condition "$CONDITION" \
    --codex "$CODEX_NATIVE" \
    --python "$HOST_PYTHON" \
    --secret-file "$SECRET_FILE" \
    --ledger "$LEDGER" \
    --summary "$LOCAL_SUMMARY" \
    --project-root "$PROJECT_ROOT" \
    --workspace "$WORKSPACE" \
    --runtime-root "$LOCAL_RUNTIME" \
    --campaign-root "$CAMPAIGN_ROOT" \
    --trace "$TRACE" \
    --turns-root "$TURNS_ROOT" \
    --authentication "$LOCAL_AUTHENTICATION" \
    --precommit "$PRECOMMIT" \
    --launch-receipt "$LAUNCH_RECEIPT" \
    --frozen-evaluator-source "$FROZEN_EVALUATOR_SOURCE" \
    --evaluator-setup-root "$EVALUATOR_SETUP_ROOT" \
    --run-root "$RUN_ROOT" \
    --array-job-id "$SLURM_ARRAY_JOB_ID" \
    --confirmation-seed "$CONFIRMATION_SEED"
STATUS=$?
set -e

publish_once() {
    local source="$1"
    local destination="$2"
    local incoming="$PUBLISH_ROOT/.${destination##*/}.incoming-${SLURM_JOB_ID}"
    [[ -f "$source" && ! -e "$destination" && ! -e "$incoming" ]] || return 0
    install -m 600 "$source" "$incoming"
    mv "$incoming" "$destination"
}
publish_tree() {
    local source="$1"
    local destination="$2"
    local incoming="$PUBLISH_ROOT/.${destination##*/}.incoming-${SLURM_JOB_ID}"
    [[ -d "$source" && ! -e "$destination" && ! -e "$incoming" ]] || return 0
    mkdir "$incoming"
    cp -R "$source/." "$incoming/"
    chmod -R u=rwX,go= "$incoming"
    mv "$incoming" "$destination"
}
publish_once "$LOCAL_SUMMARY" "$PUBLISH_ROOT/result.json"
publish_once "$LOCAL_AUTHENTICATION" "$PUBLISH_ROOT/two-turn-authentication.json"
publish_once "$ROOT/model-call-audit.jsonl" "$PUBLISH_ROOT/model-call-audit.jsonl"
publish_once "$ROOT/summary-error.txt" "$PUBLISH_ROOT/summary-error.txt"
publish_once "$PRECOMMIT" "$PUBLISH_ROOT/two-turn-precommit.json"
publish_once "$LAUNCH_RECEIPT" "$PUBLISH_ROOT/two-turn-launch-receipt.json"
publish_once "$TRACE" "$PUBLISH_ROOT/trace.jsonl"
publish_once "$WORKSPACE/analysis.py" "$PUBLISH_ROOT/analysis.py"
publish_once "$WORKSPACE/study_manifest.json" "$PUBLISH_ROOT/study-manifest.json"
publish_once "$WORKSPACE/analysis.json" "$PUBLISH_ROOT/analysis.json"
publish_once "$WORKSPACE/REPORT.md" "$PUBLISH_ROOT/REPORT.md"
publish_once "$CAMPAIGN_ROOT/private/campaign-actions.jsonl" \
    "$PUBLISH_ROOT/campaign-actions.jsonl"
publish_once "$CAMPAIGN_ROOT/private/two-turn-facade-state.json" \
    "$PUBLISH_ROOT/two-turn-facade-state.json"
publish_once "$CAMPAIGN_ROOT/private/control-submission.json" \
    "$PUBLISH_ROOT/control-submission.json"
publish_once "$CAMPAIGN_ROOT/private/evaluator-commitment.json" \
    "$PUBLISH_ROOT/evaluator-commitment.json"
publish_once "$CAMPAIGN_ROOT/private/sealed-evaluator-design.json" \
    "$PUBLISH_ROOT/sealed-evaluator-design.json"
publish_tree "$TURNS_ROOT" "$PUBLISH_ROOT/turns"
publish_tree "$CAMPAIGN_ROOT/public" "$PUBLISH_ROOT/artifacts"
publish_tree "$CAMPAIGN_ROOT/private/evidence-tree" "$PUBLISH_ROOT/evidence-tree"
publish_tree "$CAMPAIGN_ROOT/private/sealed-confirmation" \
    "$PUBLISH_ROOT/confirmation-receipts"
exit "$STATUS"
