#!/bin/bash
#SBATCH --job-name=et-lss-auth
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00

set -euo pipefail
PROJECT_ROOT="${1:?project root argument is required}"
RUN_ROOT="${2:?run root argument is required}"
if [[ "$PROJECT_ROOT" != /* || "$RUN_ROOT" != /* ]]; then
    echo "project root and run root must be absolute paths" >&2
    exit 64
fi
source "$PROJECT_ROOT/slurm/llmservingsim/common.sh"
require_compute_node
require_absolute_directory "$PROJECT_ROOT" "project root"
require_absolute_directory "$RUN_ROOT" "run root"
mkdir -p "$RUN_ROOT/probes"

ATTESTATION="$RUN_ROOT/probes/authenticated-codex.json"
REDACTED_LOG="$RUN_ROOT/probes/authenticated-codex-redacted.json"
if [[ -f "$ATTESTATION" ]]; then
    PYTHONPATH="$PROJECT_ROOT" python3 -m \
        benchmarks.llmservingsim_discovery.infra.auth_probe verify \
        --attestation "$ATTESTATION"
    exit 0
fi
if [[ -f "$REDACTED_LOG" ]]; then
    # safe_codex settles the reservation before publishing its redacted log.
    # Recover the attestation from those durable records without a second call.
    PYTHONPATH="$PROJECT_ROOT" python3 -m \
        benchmarks.llmservingsim_discovery.infra.auth_probe recover \
        --log "$REDACTED_LOG" \
        --ledger "$RUN_ROOT/authorization-ledger.json" \
        --output "$ATTESTATION"
    exit 0
fi

# This inexpensive probe deliberately precedes the simulator build. It installs
# only the hash-pinned official native Codex asset into allocation-local storage
# and makes one minimal authenticated request, so bad credentials fail before
# hours of setup work. Mila does not provide a JavaScript package runtime on
# CPU nodes.
PROBE_CODEX_ROOT="$EVIDENCETREE_TASK_TMPDIR/codex-probe"
CODEX="$(PYTHONPATH="$PROJECT_ROOT" python3 -m \
    benchmarks.llmservingsim_discovery.infra.codex_asset install \
    --destination "$PROBE_CODEX_ROOT")"
[[ -x "$CODEX" ]] || exit 65
[[ "$("$CODEX" --version)" == "codex-cli 0.148.0" ]] || {
    echo "Installed Codex native CLI differs from the pinned version" >&2
    exit 65
}

# The key location is fixed policy and is resolved only inside the allocation.
USER_HOME="$(getent passwd "$(id -u)" | cut -d: -f6)"
SECRET_FILE="$USER_HOME/.config/evidencetree/openai-api-key"
WORKSPACE="$EVIDENCETREE_TASK_TMPDIR/auth-probe-workspace"
mkdir -p "$WORKSPACE"
PROMPT='Reply with exactly EVIDENCETREE_AUTH_PROBE_OK and nothing else. Do not use tools.'

PYTHONPATH="$PROJECT_ROOT" python3 -m \
    benchmarks.llmservingsim_discovery.infra.safe_codex \
    --codex "$CODEX" \
    --secret-file "$SECRET_FILE" \
    --ledger "$RUN_ROOT/authorization-ledger.json" \
    --stage smoke \
    --episode-id authenticated-compute-probe \
    --reservation-usd 0.25 \
    --local-tmp "$EVIDENCETREE_TASK_TMPDIR" \
    --log "$REDACTED_LOG" \
    -- "$CODEX" exec \
    --ignore-user-config \
    --strict-config \
    --ephemeral \
    --model gpt-5.6-terra \
    -c 'model_reasoning_effort="high"' \
    -c 'features.plugins=false' \
    -c 'features.multi_agent=false' \
    --sandbox read-only \
    --cd "$WORKSPACE" \
    --skip-git-repo-check \
    --json \
    "$PROMPT"

PYTHONPATH="$PROJECT_ROOT" python3 -m \
    benchmarks.llmservingsim_discovery.infra.auth_probe finalize \
    --log "$REDACTED_LOG" \
    --output "$ATTESTATION"
