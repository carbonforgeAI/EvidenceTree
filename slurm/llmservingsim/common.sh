#!/bin/bash

# Shared fail-closed helpers. This file is sourced only from Slurm allocations.
set -euo pipefail

# Trusted orchestration must never import from an ambient user site or write
# bytecode into the immutable reviewed project.  Every standalone-Python
# invocation below also uses -I; these exports provide a fail-closed default
# for any future call site and for the system-Python bootstrap paths.
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

readonly MILA_SYSTEM_PYTHON="/usr/bin/python3"
readonly MILA_SYSTEM_GIT="/usr/bin/git"
readonly MILA_SYSTEM_CURL="/usr/bin/curl"
readonly MILA_CA_BUNDLE="/etc/ssl/certs/ca-certificates.crt"
readonly MILA_SINGULARITY_BIN="/cvmfs/ai.mila.quebec/apps/x86_64/debian/singularity/3.7.1/bin/singularity"

_validate_task_tmpdir() {
    local target="${EVIDENCETREE_TASK_TMPDIR:-}"
    local parent="${EVIDENCETREE_TASK_TMP_PARENT:-}"
    local task_id="${EVIDENCETREE_TASK_TMP_TASK_ID:-}"
    local owner_pid="${EVIDENCETREE_TASK_TMP_OWNER_PID:-}"
    local marker name prefix suffix expected
    [[ -n "$target" && -n "$parent" && -n "$task_id" \
       && "$owner_pid" =~ ^[0-9]+$ && "${BASH_SUBSHELL:-0}" -eq 0 \
       && "$$" == "$owner_pid" ]] || return 1
    [[ "$target" == /* && -d "$target" && ! -L "$target" && -O "$target" ]] \
        || return 1
    [[ "$(find "$target" -prune -type d -perm 0700 -print)" == "$target" ]] \
        || return 1
    [[ "$(readlink -f "$target")" == "$target" ]] || return 1
    [[ "$(readlink -f "$(dirname "$target")")" == "$parent" ]] || return 1
    [[ "${SINGULARITY_CACHEDIR:-}" == "$target/singularity-cache" \
       && "${SINGULARITY_TMPDIR:-}" == "$target/singularity-tmp" \
       && "${TMPDIR:-}" == "$target/tmp" ]] || return 1
    local child
    for child in "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$TMPDIR"; do
        [[ -d "$child" && ! -L "$child" \
           && "$(readlink -f "$child")" == "$child" ]] || return 1
    done
    name="$(basename "$target")"
    prefix="evidencetree-${SLURM_JOB_ID}-${task_id}."
    [[ "$name" == "$prefix"* ]] || return 1
    suffix="${name#"$prefix"}"
    [[ "$suffix" =~ ^[A-Za-z0-9]{8}$ ]] || return 1
    marker="$target/.evidencetree-task-tmp-v1"
    [[ -f "$marker" && ! -L "$marker" ]] || return 1
    expected="job_id=${SLURM_JOB_ID}"$'\n'"task_id=${task_id}"$'\n'"parent=${parent}"$'\n'"owner_pid=${owner_pid}"
    [[ "$(cat "$marker")" == "$expected" ]] || return 1
}

cleanup_task_tmpdir() {
    local target="${EVIDENCETREE_TASK_TMPDIR:-}"
    [[ -n "$target" ]] || return 0
    if ! _validate_task_tmpdir; then
        echo "Refusing to remove an invalid EvidenceTree task directory: $target" >&2
        return 70
    fi
    find -P "$target" -type d -exec chmod u+rwx {} \; || return 70
    _validate_task_tmpdir || return 70
    rm -rf -- "$target" || return 70
    [[ ! -e "$target" && ! -L "$target" ]] || return 70
    unset EVIDENCETREE_TASK_TMPDIR EVIDENCETREE_TASK_TMP_PARENT \
        EVIDENCETREE_TASK_TMP_TASK_ID EVIDENCETREE_TASK_TMP_OWNER_PID \
        SINGULARITY_CACHEDIR SINGULARITY_TMPDIR TMPDIR
}

evidencetree_task_tmpdir_exit() {
    local exit_status=$?
    if [[ "$#" -eq 1 ]]; then
        exit_status="$1"
    fi
    trap - EXIT
    if ! cleanup_task_tmpdir && [[ "$exit_status" -eq 0 ]]; then
        exit_status=70
    fi
    exit "$exit_status"
}

initialize_task_tmpdir() {
    local base task_id task_dir marker
    if [[ -n "${EVIDENCETREE_TASK_TMPDIR:-}" ]]; then
        _validate_task_tmpdir || {
            echo "Existing EvidenceTree task directory failed validation" >&2
            exit 70
        }
        trap evidencetree_task_tmpdir_exit EXIT
        return
    fi
    [[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]] || {
        echo "SLURM_JOB_ID must be numeric" >&2
        exit 64
    }
    task_id="${SLURM_ARRAY_TASK_ID:-single}"
    [[ "$task_id" == "single" || "$task_id" =~ ^[0-9]+$ ]] || {
        echo "SLURM_ARRAY_TASK_ID must be numeric when set" >&2
        exit 64
    }
    [[ "$SLURM_TMPDIR" == /* && -d "$SLURM_TMPDIR" ]] || {
        echo "SLURM_TMPDIR must be an existing absolute directory" >&2
        exit 64
    }
    base="$(readlink -f "$SLURM_TMPDIR")"
    [[ "$base" == /* && "$base" != "/" && -d "$base" \
       && -w "$base" && -x "$base" ]] || exit 64
    task_dir="$(mktemp -d "${base%/}/evidencetree-${SLURM_JOB_ID}-${task_id}.XXXXXXXX")"
    chmod 700 "$task_dir"
    export EVIDENCETREE_TASK_TMPDIR="$task_dir"
    export EVIDENCETREE_TASK_TMP_PARENT="$base"
    export EVIDENCETREE_TASK_TMP_TASK_ID="$task_id"
    export EVIDENCETREE_TASK_TMP_OWNER_PID="$$"
    export SINGULARITY_CACHEDIR="$task_dir/singularity-cache"
    export SINGULARITY_TMPDIR="$task_dir/singularity-tmp"
    export TMPDIR="$task_dir/tmp"
    mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$TMPDIR"
    chmod 700 "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$TMPDIR"
    marker="$task_dir/.evidencetree-task-tmp-v1"
    printf 'job_id=%s\ntask_id=%s\nparent=%s\nowner_pid=%s\n' \
        "$SLURM_JOB_ID" "$task_id" "$base" "$$" > "$marker"
    chmod 600 "$marker"
    _validate_task_tmpdir || {
        echo "New EvidenceTree task directory failed validation" >&2
        exit 70
    }
    trap evidencetree_task_tmpdir_exit EXIT
}

require_compute_node() {
    if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_TMPDIR:-}" ]]; then
        echo "Refusing to run outside a Slurm compute allocation" >&2
        exit 64
    fi
    if [[ "${HOSTNAME:-}" == *login* ]]; then
        echo "Refusing to run on a login node" >&2
        exit 64
    fi
    initialize_task_tmpdir
    # Never let Python's implicit sys.path[0] resolve to the submission
    # checkout. All reviewed/project paths below are absolute, and trusted
    # standalone invocations additionally use isolated mode.
    cd "$EVIDENCETREE_TASK_TMPDIR"
}

require_absolute_directory() {
    local value="$1"
    local label="$2"
    if [[ "$value" != /* || ! -d "$value" ]]; then
        echo "$label must be an existing absolute directory: $value" >&2
        exit 64
    fi
}

require_persistent_run_root() {
    local value="$1"
    local resolved
    local account_home

    require_absolute_directory "$value" "run root"
    resolved="$(readlink -f "$value")"
    account_home=""
    if command -v getent >/dev/null 2>&1; then
        account_home="$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)"
    fi
    if [[ -z "$account_home" ]]; then
        account_home="$(cd && pwd -P)"
    else
        account_home="$(readlink -f "$account_home")"
    fi

    if [[ "$resolved" == "$account_home" || "$resolved" == "$account_home/"* ]]; then
        echo "run root must never be in the account home: $resolved" >&2
        exit 64
    fi
    if [[ "$resolved" == /network/scratch/* ]]; then
        return 0
    fi
    if [[ "${EVIDENCETREE_ALLOW_LOCAL_TEST_RUN_ROOT:-0}" == 1 \
       && "$resolved" == /private/tmp/* ]]; then
        return 0
    fi
    echo "run root must be a child of /network/scratch" >&2
    exit 64
}

load_singularity() {
    local resolved_bin
    if [[ -x "$MILA_SINGULARITY_BIN" ]]; then
        # `sbatch --export=NONE` deliberately omits Mila's interactive Lmod
        # function. The immutable CVMFS binary runs without module state, so
        # prefer that reviewed path and retain Lmod only as a fallback.
        export PATH="${MILA_SINGULARITY_BIN%/*}:${PATH:-/usr/bin:/bin}"
    elif command -v module >/dev/null 2>&1; then
        module load singularity/3.7.1
    fi
    command -v singularity >/dev/null 2>&1 || {
        echo "Mila Singularity 3.7.1 is required" >&2
        exit 69
    }
    resolved_bin="$(readlink -f "$(command -v singularity)")"
    [[ "$resolved_bin" == "$MILA_SINGULARITY_BIN" ]] || {
        echo "Singularity does not resolve to the reviewed Mila CVMFS binary" >&2
        exit 69
    }
    [[ "$(singularity --version)" == "singularity version 3.7.1" ]] || {
        echo "Singularity differs from the reviewed Mila 3.7.1 runtime" >&2
        exit 69
    }
}

verify_shared_setup() {
    local shared_setup="$1"
    local verifier="$shared_setup/host-agent-python/bin/python3.10"
    local reviewed="$shared_setup/reviewed-project"
    [[ -x "$verifier" && -d "$reviewed" ]] || {
        echo "Shared setup lacks its verified host runtime" >&2
        exit 65
    }
    PYTHONNOUSERSITE=1 "$verifier" -B -I -m \
        benchmarks.llmservingsim_discovery.infra.setup verify \
        --setup-root "$shared_setup" >/dev/null
}

stage_simulator_setup() {
    local shared_setup="$1"
    local local_setup="$2"
    verify_shared_setup "$shared_setup"
    mkdir -p "$local_setup"
    cp -a --reflink=auto "$shared_setup/source" "$local_setup/source"
    cp -a --reflink=auto "$shared_setup/python" "$local_setup/python"
    cp -a --reflink=auto \
        "$shared_setup/reviewed-project" "$local_setup/reviewed-project"
    cp -a --reflink=auto "$shared_setup/llmservingsim.sif" "$local_setup/llmservingsim.sif"
    cp -a "$shared_setup/FINALIZED" "$local_setup/FINALIZED"
    cp -a "$shared_setup/setup-manifest.json" "$local_setup/setup-manifest.json"
    cp -a "$shared_setup/simulator-python-lock.txt" "$local_setup/simulator-python-lock.txt"
    [[ -f "$local_setup/reviewed-project/.evidencetree-tracked-source.json" ]] \
        || exit 65
    "$shared_setup/host-agent-python/bin/python3.10" -B -I -m \
        benchmarks.llmservingsim_discovery.infra.setup verify-simulator \
        --setup-root "$local_setup" >/dev/null
    chmod -R u+w "$local_setup/source"
}

stage_agent_runtime() {
    local shared_setup="$1"
    local local_runtime="$2"
    verify_shared_setup "$shared_setup"
    mkdir -p "$local_runtime"
    cp -a --reflink=auto \
        "$shared_setup/host-agent-python" "$local_runtime/host-agent-python"
    cp -a --reflink=auto "$shared_setup/codex" "$local_runtime/codex"
    cp -a --reflink=auto \
        "$shared_setup/reviewed-project" "$local_runtime/reviewed-project"
    cp -a "$shared_setup/host-agent-lock.txt" \
        "$local_runtime/host-agent-lock.txt"
    cp -a "$shared_setup/contained-agent-requirements.txt" \
        "$local_runtime/contained-agent-requirements.txt"
    cp -a "$shared_setup/FINALIZED" "$local_runtime/FINALIZED"
    cp -a "$shared_setup/setup-manifest.json" \
        "$local_runtime/setup-manifest.json"
    [[ -x "$local_runtime/host-agent-python/bin/python3.10" ]] || exit 65
    [[ -x "$local_runtime/codex/bin/codex" ]] || exit 65
    [[ -f "$local_runtime/reviewed-project/.evidencetree-tracked-source.json" ]] \
        || exit 65
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
        "$local_runtime/host-agent-python/bin/python3.10" -B -I -m \
        benchmarks.llmservingsim_discovery.infra.setup verify-agent \
        --setup-root "$local_runtime" >/dev/null
}

stage_contained_runtime() {
    local shared_setup="$1"
    local local_runtime="$2"
    stage_agent_runtime "$shared_setup" "$local_runtime"
    cp -a --reflink=auto \
        "$shared_setup/contained-agent-venv" "$local_runtime/contained-agent-venv"
    cp -a --reflink=auto \
        "$shared_setup/llmservingsim.sif" "$local_runtime/llmservingsim.sif"
    cp -a "$shared_setup/setup-manifest.json" "$local_runtime/setup-manifest.json"
    [[ -s "$local_runtime/llmservingsim.sif" ]] || exit 65
    [[ -s "$local_runtime/setup-manifest.json" ]] || exit 65
    [[ -x "$local_runtime/contained-agent-venv/bin/python" ]] || exit 65
}

stage_continuous_lab_runtime() {
    # A v2 episode owns one allocation and needs both sides of the laboratory:
    # the trusted simulator/provider outside the investigator namespace and the
    # contained Codex client. Copy shared assets exactly once into node-local
    # scratch, rather than composing the two older staging helpers and
    # duplicating the reviewed project and container image.
    local shared_setup="$1"
    local local_runtime="$2"
    stage_agent_runtime "$shared_setup" "$local_runtime"
    cp -a --reflink=auto \
        "$shared_setup/contained-agent-venv" "$local_runtime/contained-agent-venv"
    cp -a --reflink=auto "$shared_setup/source" "$local_runtime/source"
    cp -a --reflink=auto "$shared_setup/python" "$local_runtime/python"
    cp -a --reflink=auto \
        "$shared_setup/llmservingsim.sif" "$local_runtime/llmservingsim.sif"
    cp -a "$shared_setup/simulator-python-lock.txt" \
        "$local_runtime/simulator-python-lock.txt"
    "$shared_setup/host-agent-python/bin/python3.10" -B -I -m \
        benchmarks.llmservingsim_discovery.infra.setup verify-simulator \
        --setup-root "$local_runtime" >/dev/null
    chmod -R u+w "$local_runtime/source"
    [[ -x "$local_runtime/contained-agent-venv/bin/python" \
       && -s "$local_runtime/llmservingsim.sif" \
       && -d "$local_runtime/source" \
       && -d "$local_runtime/python" ]] || exit 65
}
