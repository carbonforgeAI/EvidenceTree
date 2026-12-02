#!/bin/bash
#SBATCH --job-name=et-lss-two-turn-audit
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail
PROJECT_ROOT="${1:?staged source root is required}"
RUN_ROOT="${2:?run root is required}"
SETUP_ROOT="${3:?verified simulator setup root is required}"
[[ "$PROJECT_ROOT" == /* && "$RUN_ROOT" == /* && "$SETUP_ROOT" == /* ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "staged source root"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$SETUP_ROOT" "setup root"
require_compute_node

HOST_PYTHON="$SETUP_ROOT/host-agent-python/bin/python3.10"
EPISODES_ROOT="$RUN_ROOT/two-turn-fallback"
PUBLISH_ROOT="$RUN_ROOT/two-turn-fallback-audit"
LOCAL_OUTPUT="$EVIDENCETREE_TASK_TMPDIR/two-turn-campaign-audit.json"
[[ -d "$EPISODES_ROOT" && ! -L "$EPISODES_ROOT" ]] || exit 65

env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.two_turn_bundle_audit \
    --episodes-root "$EPISODES_ROOT" --staged-source "$PROJECT_ROOT" \
    --output "$LOCAL_OUTPUT" >/dev/null

mkdir -p "$PUBLISH_ROOT"
chmod 700 "$PUBLISH_ROOT"
DESTINATION="$PUBLISH_ROOT/two-turn-campaign-audit.json"
INCOMING="$PUBLISH_ROOT/.two-turn-campaign-audit.json.incoming-${SLURM_JOB_ID}"
if [[ -e "$DESTINATION" ]]; then
    cmp -s "$LOCAL_OUTPUT" "$DESTINATION" || exit 65
elif [[ ! -e "$INCOMING" ]]; then
    install -m 600 "$LOCAL_OUTPUT" "$INCOMING"
    mv "$INCOMING" "$DESTINATION"
fi
