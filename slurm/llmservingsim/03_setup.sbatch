#!/bin/bash
#SBATCH --job-name=et-lss-setup
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eEuo pipefail
report_setup_error() {
    local status=$?
    local line="${BASH_LINENO[0]:-unknown}"
    trap - ERR
    echo "LLMServingSim setup failed at line $line with status $status" >&2
    return "$status"
}
trap report_setup_error ERR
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
mkdir -p "$RUN_ROOT"
PYTHONPATH="$PROJECT_ROOT" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.infra.auth_probe verify \
    --attestation "$RUN_ROOT/probes/authenticated-codex.json"

if [[ -f "$RUN_ROOT/setup/FINALIZED" ]]; then
    verify_shared_setup "$RUN_ROOT/setup"
    exit 0
fi

load_singularity
STAGING="$EVIDENCETREE_TASK_TMPDIR/setup-stage"
mkdir -p "$STAGING/python"

# Export only committed bytes. This reviewed tree, rather than the live
# checkout (which may contain .env or unrelated work), is the sole source tree
# ever mounted into an investigator namespace.
PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.contained_runtime stage-tracked-project \
    --source "$PROJECT_ROOT" \
    --destination "$STAGING/reviewed-project"
REVIEWED_PROJECT="$STAGING/reviewed-project"
# The tracked export must remain byte-for-byte identical to its marker until
# publication. Suppress pyc creation for every subsequent reviewed-tree import.
export PYTHONDONTWRITEBYTECODE=1

git clone --branch v1.1.0 --depth 1 --recurse-submodules --shallow-submodules \
    https://github.com/casys-kaist/LLMServingSim.git "$STAGING/source"

PYTHONPATH="$REVIEWED_PROJECT" "$MILA_SYSTEM_PYTHON" -c \
    'from pathlib import Path; from benchmarks.llmservingsim_discovery.infra.pins import verify_git_checkout, verify_upstream_checkout; p=Path("'"$STAGING/source"'"); verify_git_checkout(p); verify_upstream_checkout(p)'

singularity pull "$STAGING/llmservingsim.sif" \
    docker://astrasim/tutorial-micro2024@sha256:567a0f020f18de9b7391d620041d2fd10120d6e0f1485b5110e0db79c2849305

# Install uv before simulator compilation and prove that the exact pinned GNU
# executable, CA bundle, bootstrap tools, and pip-free venv path all work in
# the pinned SIF. A compatibility failure therefore costs minutes, not hours.
UV_BOOTSTRAP="$(PYTHONPATH="$REVIEWED_PROJECT" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.infra.uv_asset install \
    --destination "$STAGING/uv-bootstrap")"
"$UV_BOOTSTRAP" --version > "$STAGING/uv-version.txt"
grep -Fxq 'uv 0.8.4' "$STAGING/uv-version.txt" || {
    echo "Installed uv native CLI differs from the pinned release" >&2
    exit 65
}
export UV_PYTHON_DOWNLOADS=never
export UV_NO_PROGRESS=1
export UV_CACHE_DIR="$EVIDENCETREE_TASK_TMPDIR/uv-cache"
mkdir -p "$UV_CACHE_DIR" "$EVIDENCETREE_TASK_TMPDIR/sif-venv-preflight"
: > "$STAGING/uv-contained-version.txt"
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$UV_BOOTSTRAP:/runtime/uv:ro" \
    --bind "$EVIDENCETREE_TASK_TMPDIR/sif-venv-preflight:/runtime/venv-preflight" \
    --bind "$STAGING/uv-contained-version.txt:/runtime/uv-version" \
    "$STAGING/llmservingsim.sif" \
    bash -ceu '
        command -v git
        command -v wget
        test -s /etc/ssl/certs/ca-certificates.crt
        git --version
        wget --version
        python3 --version
        test "$(protoc --version)" = "libprotoc 28.3"
        python3 -c \
            "import google.protobuf; assert google.protobuf.__version__ == \"5.28.3\""
        /runtime/uv --version > /runtime/uv-version
        python3 -m venv --copies --without-pip /runtime/venv-preflight
        test -x /runtime/venv-preflight/bin/python
        test ! -e /runtime/venv-preflight/bin/pip
    ' > "$STAGING/contained-runtime-preflight.txt"
cmp -s "$STAGING/uv-version.txt" "$STAGING/uv-contained-version.txt" || {
    echo "Pinned uv executable is not compatible with the pinned SIF" >&2
    exit 65
}

singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/python:/runtime/python" \
    --bind "$REVIEWED_PROJECT/benchmarks/llmservingsim_discovery/infra:/infra:ro" \
    --bind "$TMPDIR:/tmp" \
    "$STAGING/llmservingsim.sif" \
    python3 -m pip install --disable-pip-version-check --no-input \
    --no-cache-dir --no-compile --no-deps --ignore-installed \
    --only-binary=:all: --require-hashes --target /runtime/python \
    --requirement /infra/requirements-simulator.lock.txt
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/python:/runtime/python:ro" \
    --bind "$REVIEWED_PROJECT/benchmarks/llmservingsim_discovery/infra:/infra:ro" \
    --env PYTHONPATH=/runtime/python \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --pwd /infra \
    "$STAGING/llmservingsim.sif" \
    python3 -c '
import re
from importlib.metadata import distributions
from pathlib import Path
canonical = lambda name: re.sub(r"[-_.]+", "-", name).lower()
expected = {}
for raw_line in Path("/infra/requirements-simulator.lock.txt").read_text().splitlines():
    line = raw_line.strip()
    if not line or line.startswith(("#", "--hash=")):
        continue
    if line.endswith("\\"):
        line = line[:-1].rstrip()
    assert line.count("==") == 1
    name, version = line.split("==", 1)
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", name)
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", version)
    expected[canonical(name)] = version
observed = {
    canonical(distribution.metadata["Name"]): distribution.version
    for distribution in distributions(path=["/runtime/python"])
}
assert observed == expected
import dateutil, markdown_it, mdurl, msgspec, numpy, pandas, pygments
import pyinstrument, pytz, rich, six, typing_extensions, yaml
'

# Upstream scripts/compile.sh first installs the full Chakra package into the
# container. That Docker-oriented step is both read-only under Singularity and
# unnecessary here: the LLM converter uses only the pinned converter sources,
# protolib, and the protobuf module generated by ASTRA-Sim's native build.
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/source:/workspace" \
    --bind "$TMPDIR:/tmp" \
    --pwd /workspace/astra-sim \
    "$STAGING/llmservingsim.sif" \
    bash ./build/astra_analytical/build.sh

# ASTRA-Sim emits absolute compatibility links into its build tree. Rewrite
# only links that resolve inside that exact tree so the published setup remains
# relocatable and the setup verifier can reject every escaping link.
PYTHONPATH="$REVIEWED_PROJECT" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.infra.setup normalize-astra-links \
    --source "$STAGING/source"

PYTHONPATH="$REVIEWED_PROJECT" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.infra.setup stage-chakra-runtime \
    --source "$STAGING/source" \
    --python-root "$STAGING/python"

singularity exec --cleanenv \
    --bind "$STAGING/python:/runtime/python:ro" \
    --env PYTHONPATH=/runtime/python \
    "$STAGING/llmservingsim.sif" \
    python3 -m pip freeze --path /runtime/python > "$STAGING/simulator-python-lock.txt"

# Exercise the exact staged converter and generated protobuf module while the
# runtime tree is read-only. EVENT is the smallest valid LLM trace grammar and
# still forces a protobuf metadata/node serialization round trip.
CHAKRA_SMOKE="$STAGING/chakra-smoke"
mkdir -p "$CHAKRA_SMOKE"
printf 'EVENT\n1\nname compute input weight output communication misc\nprobe 1 LOCAL 1 LOCAL 1 LOCAL 1 NONE 0 NONE\n' \
    > "$CHAKRA_SMOKE/event.txt"
printf 'COLOCATED model_parallel_NPU_group: 1\n2\nname compute input weight output communication misc\nfirst 1 LOCAL 1 LOCAL 1 LOCAL 1 ALLREDUCE:1 1 NONE\nsecond 1 LOCAL 1 LOCAL 1 LOCAL 1 NONE 0 NONE\n' \
    > "$CHAKRA_SMOKE/colocated.txt"
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/python:/runtime/python:ro" \
    --bind "$CHAKRA_SMOKE:/runtime/chakra-smoke" \
    --bind "$TMPDIR:/tmp" \
    --env PYTHONPATH=/runtime/python \
    --env PYTHONDONTWRITEBYTECODE=1 \
    --pwd /runtime/chakra-smoke \
    "$STAGING/llmservingsim.sif" \
    bash -ceu '
        python3 -m chakra.src.converter.converter \
            --log-filename /runtime/chakra-smoke/event.log \
            LLM --input /runtime/chakra-smoke/event.txt \
            --output /runtime/chakra-smoke/event --num-npus 1
        python3 -m chakra.src.converter.converter \
            --log-filename /runtime/chakra-smoke/colocated.log \
            LLM --input /runtime/chakra-smoke/colocated.txt \
            --output /runtime/chakra-smoke/colocated --num-npus 2
    '
if [[ ! -s "$CHAKRA_SMOKE/event.0.et" \
      || ! -s "$CHAKRA_SMOKE/colocated.0.et" \
      || ! -s "$CHAKRA_SMOKE/colocated.1.et" ]]; then
    echo "Staged Chakra converter did not emit all execution traces" >&2
    exit 65
fi
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/python:/runtime/python:ro" \
    --bind "$CHAKRA_SMOKE:/runtime/chakra-smoke:ro" \
    --env PYTHONPATH=/runtime/python \
    --env PYTHONDONTWRITEBYTECODE=1 \
    "$STAGING/llmservingsim.sif" \
    python3 -c \
    'from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, GlobalMetadata, Node; from chakra.src.third_party.utils.protolib import decodeMessage; handle=open("/runtime/chakra-smoke/event.0.et", "rb"); metadata=GlobalMetadata(); node=Node(); assert decodeMessage(handle, metadata); assert decodeMessage(handle, node); assert node.name == "COMP_NODE_probe" and node.type == COMP_NODE; handle.close()'
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/python:/runtime/python:ro" \
    --bind "$CHAKRA_SMOKE:/runtime/chakra-smoke:ro" \
    --env PYTHONPATH=/runtime/python \
    --env PYTHONDONTWRITEBYTECODE=1 \
    "$STAGING/llmservingsim.sif" \
    python3 -c '
from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node
from chakra.src.third_party.utils.protolib import decodeMessage
handle = open("/runtime/chakra-smoke/colocated.0.et", "rb")
metadata = GlobalMetadata()
assert decodeMessage(handle, metadata)
found = False
while True:
    node = Node()
    if not decodeMessage(handle, node):
        break
    found = found or any(
        attribute.name == "involved_dim"
        and list(attribute.bool_list.values) == [True]
        for attribute in node.attr
    )
handle.close()
assert found
'
rm -rf -- "$CHAKRA_SMOKE"

INSTALLED_CODEX_NATIVE="$(PYTHONPATH="$REVIEWED_PROJECT" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.infra.codex_asset install \
    --destination "$STAGING/codex")"

# Export one hash-bearing dependency closure for both trusted host orchestration
# and the narrower investigator environment. Project source remains the exact
# tracked read-only export and is never installed from an ambient checkout.
"$UV_BOOTSTRAP" export \
    --project "$REVIEWED_PROJECT" \
    --frozen --extra mcp --no-dev --no-emit-project \
    --output-file "$STAGING/contained-agent-requirements.txt"

# Mila node images do not share one system Python prefix: some nodes have only
# Python 3.12 and no /usr/lib/python3.10. Install the exact self-contained
# python-build-standalone asset embedded in the reviewed uv 0.8.4 registry,
# verify its archive/tree pins, then add only the hash-locked dependency
# closure. The resulting prefix relocates with the task-local setup copy and
# invokes no host-node stdlib or virtual-environment base prefix. PBS retains
# `/install` placeholders in build-only sysconfig metadata, so this runtime is
# wheel-only by contract: no source build is permitted after extraction.
HOST_PYTHON="$(PYTHONPATH="$REVIEWED_PROJECT" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.infra.python_asset install-runtime \
    --destination "$STAGING/host-agent-python")"
HOST_SITE_PACKAGES="$STAGING/host-agent-python/lib/python3.10/site-packages"
[[ -d "$HOST_SITE_PACKAGES" ]] || {
    echo "Pinned standalone Python has an unexpected site-packages path" >&2
    exit 65
}
"$UV_BOOTSTRAP" pip install \
    --python "$HOST_PYTHON" --target "$HOST_SITE_PACKAGES" \
    --require-hashes --no-deps \
    --only-binary=:all: --exact --strict --link-mode=copy --no-config \
    --requirement "$STAGING/contained-agent-requirements.txt"
# Verify the protected standalone-Python core with the bootstrap interpreter
# before executing the dependency-populated runtime itself. This makes an
# accidental or malicious wheel write outside site-packages fail closed.
VERIFIED_HOST_PYTHON="$(PYTHONPATH="$REVIEWED_PROJECT" "$MILA_SYSTEM_PYTHON" -m \
    benchmarks.llmservingsim_discovery.infra.python_asset verify-runtime \
    --root "$STAGING/host-agent-python")"
[[ "$VERIFIED_HOST_PYTHON" == "$HOST_PYTHON" ]] || {
    echo "Standalone Python verifier returned an unexpected executable" >&2
    exit 65
}
# Relative .pth entries keep the reviewed project importable after the whole
# setup is atomically renamed and after the runtime/project are copied together
# into an allocation-local directory. `-I` below proves this works without an
# ambient PYTHONPATH or user site.
printf '%s\n' \
    '../../../../reviewed-project' \
    '../../../../reviewed-project/src' \
    > "$HOST_SITE_PACKAGES/evidencetree-reviewed-project.pth"
PYTHONNOUSERSITE=1 "$HOST_PYTHON" -B -I -c \
    'import evidence_tree, mcp, carbonforge_minilab_host; from evidence_tree.codex_runner import run_discovery; import platform; assert callable(run_discovery); assert platform.python_version() == "3.10.18"'
"$UV_BOOTSTRAP" pip freeze --python "$HOST_PYTHON" --system --no-config \
    > "$STAGING/host-agent-lock.txt"

# Build a second Python environment inside the exact pinned SIF. --copies is
# mandatory: the investigator binding must not depend on a host Python symlink.
# Only dependencies are installed here; reviewed source is imported from the
# tracked read-only project binding through PYTHONPATH.
mkdir -p "$STAGING/contained-agent-venv"
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/contained-agent-venv:/runtime/agent-venv" \
    "$STAGING/llmservingsim.sif" \
    python3 -m venv --copies --without-pip /runtime/agent-venv
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/contained-agent-venv:/runtime/agent-venv" \
    --bind "$STAGING/contained-agent-requirements.txt:/runtime/requirements.txt:ro" \
    --bind "$UV_BOOTSTRAP:/runtime/uv:ro" \
    --bind "$UV_CACHE_DIR:/runtime/uv-cache" \
    --env UV_CACHE_DIR=/runtime/uv-cache \
    --env UV_PYTHON_DOWNLOADS=never \
    --env UV_NO_PROGRESS=1 \
    "$STAGING/llmservingsim.sif" \
    /runtime/uv pip install --python /runtime/agent-venv/bin/python \
    --require-hashes \
    --requirement /runtime/requirements.txt
[[ ! -L "$STAGING/contained-agent-venv/bin/python" ]] || {
    echo "Contained agent Python must be a copied ELF, not a symlink" >&2
    exit 65
}
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/contained-agent-venv:/runtime/agent-venv:ro" \
    --bind "$REVIEWED_PROJECT:/opt/evidence-tree:ro" \
    --env PYTHONPATH=/opt/evidence-tree:/opt/evidence-tree/src \
    "$STAGING/llmservingsim.sif" \
    /runtime/agent-venv/bin/python -c \
    'import evidence_tree, mcp, carbonforge_minilab_host; from evidence_tree.codex_runner import run_discovery; import platform; assert callable(run_discovery); print(platform.python_version())' \
    > "$STAGING/contained-agent-python-version.txt"
singularity exec --containall --cleanenv --no-home --no-mount hostfs \
    --bind "$STAGING/contained-agent-venv:/runtime/agent-venv:ro" \
    --bind "$UV_BOOTSTRAP:/runtime/uv:ro" \
    --bind "$UV_CACHE_DIR:/runtime/uv-cache" \
    --env UV_CACHE_DIR=/runtime/uv-cache \
    --env UV_PYTHON_DOWNLOADS=never \
    --env UV_NO_PROGRESS=1 \
    "$STAGING/llmservingsim.sif" \
    /runtime/uv pip freeze --python /runtime/agent-venv/bin/python \
    > "$STAGING/contained-agent-lock.txt"

# The live contained runtime invokes the release asset's native Linux executable
# directly. Verify that exact ELF inside the pinned image, then bind its version
# record into the immutable setup manifest.
CODEX_NATIVE="$("$HOST_PYTHON" -B -I -m \
    benchmarks.llmservingsim_discovery.contained_runtime find-codex-native \
    --codex-root "$STAGING/codex")"
[[ "$CODEX_NATIVE" == "$INSTALLED_CODEX_NATIVE" ]] || {
    echo "Codex native locator differs from the installed pinned asset" >&2
    exit 65
}
singularity exec --cleanenv \
    --bind "$STAGING/codex:/runtime/codex-package:ro" \
    "$STAGING/llmservingsim.sif" \
    /runtime/codex-package/bin/codex --version \
    > "$STAGING/codex-native-version.txt"

rm -rf "$STAGING/uv-bootstrap"

"$HOST_PYTHON" -B -I -m \
    benchmarks.llmservingsim_discovery.infra.setup publish \
    --staging "$STAGING" \
    --destination "$RUN_ROOT/setup"
