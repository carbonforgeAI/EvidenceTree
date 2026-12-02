#!/bin/bash
#SBATCH --job-name=et-lss-evaluator
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --array=0-127%64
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
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^([0-9]|[1-9][0-9]|1[01][0-9]|12[0-7])$ ]] || exit 64

source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_absolute_directory "$PROJECT_ROOT" "project root"
require_persistent_run_root "$RUN_ROOT"
require_absolute_directory "$SETUP_ROOT" "setup root"
[[ -f "$PREREGISTRATION" && ! -L "$PREREGISTRATION" ]] || exit 64
require_compute_node
load_singularity

CELL_INDEX="$SLURM_ARRAY_TASK_ID"
ROOT="$EVIDENCETREE_TASK_TMPDIR/interleaved-evaluator"
LOCAL_RUNTIME="$ROOT/runtime"
LOCAL_OUTPUT="$ROOT/cell.json"
mkdir -p "$ROOT"
chmod 700 "$ROOT"
stage_simulator_setup "$SETUP_ROOT" "$LOCAL_RUNTIME"
HOST_PYTHON="$SETUP_ROOT/host-agent-python/bin/python3.10"

PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" \
    "$HOST_PYTHON" -B -m \
    benchmarks.llmservingsim_mcp_pilot.interleaved_oracle run-cell \
    --preregistration "$PREREGISTRATION" \
    --cell-index "$CELL_INDEX" --run-root "$ROOT" \
    --runtime-root "$LOCAL_RUNTIME" --output "$LOCAL_OUTPUT" \
    --engine singularity >/dev/null

PUBLISH_ROOT="$RUN_ROOT/interleaved-evaluator/cells"
DESTINATION="$PUBLISH_ROOT/cell-$(printf '%03d' "$CELL_INDEX").json"
INCOMING="$PUBLISH_ROOT/.${DESTINATION##*/}.incoming-${SLURM_JOB_ID}"
mkdir -p "$PUBLISH_ROOT"
chmod 700 "$RUN_ROOT/interleaved-evaluator" \
    "$PUBLISH_ROOT"
if [[ -e "$DESTINATION" ]]; then
    cmp -s "$LOCAL_OUTPUT" "$DESTINATION" || exit 65
elif [[ ! -e "$INCOMING" ]]; then
    install -m 600 "$LOCAL_OUTPUT" "$INCOMING"
    mv "$INCOMING" "$DESTINATION"
fi
