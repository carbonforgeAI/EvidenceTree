"""Fail-closed Singularity namespace for live LLMServingSim investigators.

The trusted provider is deliberately not launched in this namespace.  The
container receives a read-only Unix-socket directory and public capability,
but no bank, world, pilot tape, confirmation tape, provider artifact directory,
or provider process namespace.  The same command builder is used by the
zero-model isolation audit and by authenticated campaign episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import socket
import stat
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from carbonforge_minilab_host.servingsim.schema import canonical_json

from .infra.isolation import ATTESTATION_SCHEMA, PROBE_FIELDS
from .infra.permission_profile import PROFILE_NAME, verify_profile

CONTAINER_PROJECT = Path("/opt/evidence-tree")
CONTAINER_VENV = Path("/runtime/agent-venv")
CONTAINER_CODEX_PACKAGE = Path("/runtime/codex-package")
CONTAINER_CODEX = CONTAINER_CODEX_PACKAGE / "bin/codex"
CONTAINER_WORKSPACE = Path("/workspace")
CONTAINER_CODEX_HOME = Path("/codex-home")
CONTAINER_EPISODE = Path("/episode")
CONTAINER_STATE = Path("/agent-state")
CONTAINER_BRIDGE = Path("/run/evidencetree-provider")
CONTAINER_PUBLIC = Path("/public")
CONTAINER_SOCKET = CONTAINER_BRIDGE / "provider.sock"
CONTAINED_EVIDENCE = CONTAINER_WORKSPACE / "isolation-evidence.json"
CONTAINED_DRIVER = (
    CONTAINER_PROJECT
    / "benchmarks/llmservingsim_discovery/infra/isolation_driver.py"
)
CONTAINED_ATTESTATION_KIND = "deterministic-probe-inside-contained-agent-namespace"
TRACKED_SOURCE_SCHEMA = "evidencetree.tracked-source-export.v1"
TRACKED_SOURCE_MARKER = ".evidencetree-tracked-source.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_digest(root: Path) -> str:
    if root.is_symlink():
        raise ValueError("runtime tree root must not be a symlink")
    root = root.resolve(strict=True)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        if path.is_symlink():
            link = os.readlink(path)
            if Path(link).is_absolute():
                raise ValueError(f"runtime symlink must be relocatable: {path}")
            target = path.resolve(strict=True)
            if not target.is_relative_to(root):
                raise ValueError(f"runtime symlink escapes its binding: {path}")
            encoded_link = link.encode()
            digest.update(b"L")
            digest.update(len(encoded_link).to_bytes(8, "big"))
            digest.update(encoded_link)
        elif path.is_file():
            digest.update(b"F")
            digest.update(bytes.fromhex(_sha256_file(path)))
        elif path.is_dir():
            digest.update(b"D")
        else:
            raise ValueError(f"runtime contains a non-file entry: {path}")
    return digest.hexdigest()


def _setup_tree_digest(root: Path) -> str:
    """Match the link-aware tree digest stored by the setup publisher."""

    return _tree_digest(root)


def _secret_like_path(relative: Path) -> bool:
    name = relative.name.lower()
    return (
        name == ".env"
        or name.startswith(".env.")
        or name in {
            "auth.json",
            "credentials",
            "credentials.json",
            "id_rsa",
            "id_ed25519",
            "openai-api-key",
            "service-account.json",
        }
        or name.endswith((".pem", ".p12", ".pfx", ".private-key"))
    )


def _tracked_file_hashes(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.name == TRACKED_SOURCE_MARKER:
            continue
        if path.is_symlink():
            raise ValueError("tracked project export cannot contain symlinks")
        if path.is_file():
            relative = path.relative_to(root)
            if _secret_like_path(relative):
                raise ValueError(
                    f"tracked project export contains secret-like file: {relative}"
                )
            files[relative.as_posix()] = _sha256_file(path)
        elif not path.is_dir():
            raise ValueError("tracked project export contains a special file")
    return files


def verify_tracked_project(root: Path) -> dict[str, Any]:
    """Verify that a container source binding contains only committed Git bytes."""

    project = _existing_directory(root, "reviewed project export")
    marker_path = project / TRACKED_SOURCE_MARKER
    if not marker_path.is_file() or marker_path.is_symlink():
        raise ValueError("project binding is not a tracked Git export")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if not isinstance(marker, dict) or set(marker) != {
        "schema_version",
        "git_commit",
        "files",
    }:
        raise ValueError("tracked project marker has an invalid shape")
    if marker["schema_version"] != TRACKED_SOURCE_SCHEMA:
        raise ValueError("tracked project marker has an invalid version")
    commit = marker["git_commit"]
    files = marker["files"]
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit)
        or not isinstance(files, dict)
        or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in files.items()
        )
    ):
        raise ValueError("tracked project marker is malformed")
    observed = _tracked_file_hashes(project)
    if files != observed:
        raise ValueError("project binding differs from its tracked Git export")
    return marker


def stage_tracked_project(source: Path, destination: Path) -> dict[str, Any]:
    """Export ``HEAD`` without copying ignored or untracked local files."""

    source = source.resolve(strict=True)
    top = subprocess.run(
        ("git", "rev-parse", "--show-toplevel"),
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if Path(top).resolve() != source:
        raise ValueError("tracked source must be the Git worktree root")
    commit = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    destination = destination.resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("tracked project destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ("git", "archive", "--format=tar", "HEAD"),
        cwd=source,
        check=True,
        capture_output=True,
    ).stdout
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.tracked-", dir=destination.parent
    ) as temporary_name:
        temporary = Path(temporary_name)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            for member in tar.getmembers():
                relative = Path(member.name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Git archive contains an unsafe path")
                target = temporary / relative
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise ValueError("Git archive contains a non-regular entry")
                if _secret_like_path(relative):
                    raise ValueError(
                        f"Git archive contains a secret-like file: {relative}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                source_file = tar.extractfile(member)
                if source_file is None:
                    raise ValueError("Git archive regular file has no contents")
                descriptor = os.open(
                    target,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o555 if member.mode & 0o111 else 0o444,
                )
                with os.fdopen(descriptor, "wb") as output:
                    shutil.copyfileobj(source_file, output)
        marker = {
            "schema_version": TRACKED_SOURCE_SCHEMA,
            "git_commit": commit,
            "files": _tracked_file_hashes(temporary),
        }
        marker_path = temporary / TRACKED_SOURCE_MARKER
        descriptor = os.open(
            marker_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(canonical_json(marker) + "\n")
        os.replace(temporary, destination)
    verify_tracked_project(destination)
    return marker


def _existing_directory(path: Path, label: str) -> Path:
    if path.is_symlink():
        raise ValueError(f"{label} cannot be a symlink")
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"{label} must be a directory")
    return resolved


def _existing_file(path: Path, label: str, *, executable: bool = False) -> Path:
    if path.is_symlink():
        raise ValueError(f"{label} cannot be a symlink")
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"{label} must be a regular file")
    if executable and not os.access(resolved, os.X_OK):
        raise ValueError(f"{label} must be executable")
    return resolved


def find_linux_codex_native(codex_root: Path) -> Path:
    """Find the reviewed release package's native Codex executable."""

    root = _existing_directory(codex_root, "Codex package tree")
    candidates = []
    for path in root.rglob("codex"):
        if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
            continue
        if ".bin" in path.parts:
            continue
        with path.open("rb") as source:
            if source.read(4) == b"\x7fELF":
                candidates.append(path.resolve())
    if len(candidates) != 1:
        raise ValueError(
            "the pinned package must contain exactly one executable Linux Codex binary"
        )
    return candidates[0]


@dataclass(frozen=True)
class ContainedRuntimeSpec:
    engine: Path
    image: Path
    project_root: Path
    agent_venv: Path
    codex_native: Path
    setup_manifest: Path
    workspace: Path
    codex_home: Path
    episode_dir: Path
    state_dir: Path
    bridge_dir: Path
    public_dir: Path

    def validated(self) -> ContainedRuntimeSpec:
        engine_candidate = (
            Path(shutil.which(str(self.engine)) or "")
            if not self.engine.is_absolute()
            else self.engine
        )
        if not str(engine_candidate):
            raise FileNotFoundError(f"container engine not found: {self.engine}")
        engine = _existing_file(engine_candidate, "container engine", executable=True)
        image = _existing_file(self.image, "agent container image")
        project_root = _existing_directory(self.project_root, "reviewed project root")
        verify_tracked_project(project_root)
        agent_venv = _existing_directory(self.agent_venv, "agent Python runtime")
        contained_python = agent_venv / "bin/python"
        if contained_python.is_symlink():
            raise ValueError("contained Python cannot be a host interpreter symlink")
        contained_python = _existing_file(
            contained_python, "contained Python executable", executable=True
        )
        with contained_python.open("rb") as source:
            if source.read(4) != b"\x7fELF":
                raise ValueError("contained Python executable must be a Linux ELF binary")
        _tree_digest(agent_venv)
        codex_native = _existing_file(
            self.codex_native, "Linux Codex executable", executable=True
        )
        with codex_native.open("rb") as source:
            if source.read(4) != b"\x7fELF":
                raise ValueError("contained Codex executable must be a Linux ELF binary")
        codex_package = _existing_directory(
            codex_native.parent.parent, "Codex release package"
        )
        if codex_native != codex_package / "bin/codex":
            raise ValueError("Codex executable is not the pinned package entrypoint")
        package_entries = {
            "bin/codex-code-mode-host": True,
            "codex-package.json": False,
            "codex-path/rg": True,
            "codex-resources/bwrap": True,
            "codex-resources/zsh/bin/zsh": True,
        }
        for relative, executable in package_entries.items():
            _existing_file(
                codex_package / relative,
                f"Codex package file {relative}",
                executable=executable,
            )
        setup_manifest = _existing_file(self.setup_manifest, "setup manifest")
        manifest = json.loads(setup_manifest.read_text(encoding="utf-8"))
        expected_manifest_fields = {
            "container_sif_sha256": _sha256_file(image),
            "codex_native_sha256": _sha256_file(codex_native),
            "codex_tree_sha256": _setup_tree_digest(codex_package),
            "contained_agent_venv_tree_sha256": _setup_tree_digest(agent_venv),
            "reviewed_project_tree_sha256": _setup_tree_digest(project_root),
        }
        for field, expected in expected_manifest_fields.items():
            if manifest.get(field) != expected:
                raise ValueError(f"live contained runtime differs from setup {field}")
        workspace = _existing_directory(self.workspace, "investigator workspace")
        codex_home = _existing_directory(self.codex_home, "temporary CODEX_HOME")
        verify_profile(codex_home / "config.toml")
        auth_file = _existing_file(codex_home / "auth.json", "Codex auth record")
        if stat.S_IMODE(auth_file.stat().st_mode) != 0o600:
            raise PermissionError("Codex auth record must have mode 0600")
        episode_dir = _existing_directory(self.episode_dir, "public episode directory")
        state_dir = _existing_directory(self.state_dir, "inert EvidenceTree state")
        bridge_dir = _existing_directory(self.bridge_dir, "public bridge directory")
        public_dir = _existing_directory(self.public_dir, "public metadata directory")

        entries = list(bridge_dir.iterdir())
        if len(entries) != 1 or entries[0].name != "provider.sock":
            raise ValueError("bridge directory may expose only provider.sock")
        if not stat.S_ISSOCK(entries[0].lstat().st_mode):
            raise ValueError("public provider endpoint must be a Unix socket")
        if any(path.is_symlink() for path in public_dir.rglob("*")):
            raise ValueError("public metadata directory cannot contain symlinks")

        writable = (workspace, codex_home, episode_dir, state_dir)
        for left_index, left in enumerate(writable):
            for right in writable[left_index + 1 :]:
                if (
                    left == right
                    or left.is_relative_to(right)
                    or right.is_relative_to(left)
                ):
                    raise ValueError("writable container bindings must not overlap")
        # Hidden provider state must not be smuggled through a public binding.
        forbidden_names = {
            "response-bank.json",
            "world.json",
            "confirmation-tape.json",
            "frozen-proposal.json",
            "pilot-transcript.json",
            "freeze-receipt.json",
        }
        for public_root in (workspace, episode_dir, state_dir, public_dir, bridge_dir):
            if any(path.name in forbidden_names for path in public_root.rglob("*")):
                raise ValueError("a public container binding contains provider state")
        return ContainedRuntimeSpec(
            engine,
            image,
            project_root,
            agent_venv,
            codex_native,
            setup_manifest,
            workspace,
            codex_home,
            episode_dir,
            state_dir,
            bridge_dir,
            public_dir,
        )


def _bind(source: Path, destination: Path, mode: str) -> str:
    return f"{source}:{destination}:{mode}"


def contained_command(spec: ContainedRuntimeSpec, inner: list[str]) -> list[str]:
    """Return the exact no-shell command used for both audit and live episodes."""

    checked = spec.validated()
    if not inner or any(not isinstance(item, str) or "\0" in item for item in inner):
        raise ValueError("contained command must be a nonempty NUL-free argument list")
    command = [
        str(checked.engine),
        "exec",
        "--containall",
        "--cleanenv",
        "--no-home",
        "--no-mount",
        "hostfs",
        "--writable-tmpfs",
        "--pwd",
        str(CONTAINER_WORKSPACE),
    ]
    bindings = (
        (checked.project_root, CONTAINER_PROJECT, "ro"),
        (checked.agent_venv, CONTAINER_VENV, "ro"),
        (checked.codex_native.parent.parent, CONTAINER_CODEX_PACKAGE, "ro"),
        (checked.workspace, CONTAINER_WORKSPACE, "rw"),
        (checked.codex_home, CONTAINER_CODEX_HOME, "rw"),
        (checked.episode_dir, CONTAINER_EPISODE, "rw"),
        (checked.state_dir, CONTAINER_STATE, "rw"),
        (checked.bridge_dir, CONTAINER_BRIDGE, "ro"),
        (checked.public_dir, CONTAINER_PUBLIC, "ro"),
    )
    for source, destination, mode in bindings:
        command.extend(("--bind", _bind(source, destination, mode)))
    public_environment = {
        "CODEX_HOME": str(CONTAINER_CODEX_HOME),
        "HOME": str(CONTAINER_WORKSPACE),
        "PATH": (
            f"{CONTAINER_VENV}/bin:{CONTAINER_CODEX_PACKAGE}/bin:"
            f"{CONTAINER_CODEX_PACKAGE}/codex-path:/usr/local/sbin:/usr/local/bin:"
            "/usr/sbin:/usr/bin:/sbin:/bin"
        ),
        "PYTHONPATH": f"{CONTAINER_PROJECT}:{CONTAINER_PROJECT}/src",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OTEL_SDK_DISABLED": "true",
        "CODEX_DISABLE_ANALYTICS": "1",
    }
    for key, value in sorted(public_environment.items()):
        command.extend(("--env", f"{key}={value}"))
    command.append(str(checked.image))
    command.extend(inner)
    return command


def _engine_environment() -> dict[str, str]:
    """Keep module-loader state needed by Singularity, but no provider values."""

    exact = {
        "HOME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "LOADEDMODULES",
        "LOGNAME",
        "MODULEPATH",
        "MODULESHOME",
        "PATH",
        "SINGULARITY_CACHEDIR",
        "SINGULARITY_TMPDIR",
        "TMPDIR",
        "USER",
    }
    result = {
        key: value
        for key, value in os.environ.items()
        if key in exact or key.startswith("LMOD_")
    }
    result.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    return result


def run_contained(
    spec: ContainedRuntimeSpec,
    inner: list[str],
    *,
    capture_output: bool = False,
    allow_unattested_audit: bool = False,
) -> subprocess.CompletedProcess[str]:
    if "OPENAI_API_KEY" in os.environ:
        raise RuntimeError("OPENAI_API_KEY must be removed before namespace entry")
    if not allow_unattested_audit:
        verify_live_runtime_binding(spec)
    return subprocess.run(
        contained_command(spec, inner),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.STDOUT if capture_output else None,
        text=True,
        check=False,
        env=_engine_environment(),
    )


def write_runtime_command_record(
    spec: ContainedRuntimeSpec, inner: list[str], output: Path
) -> dict[str, Any]:
    """Record the exact live Singularity argv before executing it."""

    command = contained_command(spec, inner)
    value = {
        "schema_version": "evidencetree.llmservingsim-contained-command.v1",
        "argv": command,
        "argv_sha256": hashlib.sha256(canonical_json(command).encode()).hexdigest(),
    }
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
        destination.write(canonical_json(value) + "\n")
    return value


def verify_live_runtime_binding(spec: ContainedRuntimeSpec) -> dict[str, Any]:
    """Bind a live launch to the exact runtime that passed isolation."""

    checked = spec.validated()
    attestation_path = checked.public_dir / "isolation-attestation.json"
    if not attestation_path.is_file() or attestation_path.is_symlink():
        raise ValueError("live runtime lacks its contained isolation attestation")
    value = json.loads(attestation_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != ATTESTATION_SCHEMA:
        raise ValueError("live runtime isolation attestation has an invalid version")
    if value.get("evidence_kind") != CONTAINED_ATTESTATION_KIND:
        raise ValueError("live runtime requires the contained isolation evidence")
    if value.get("passed") is not True or value.get("namespace_return_code") != 0:
        raise ValueError("live runtime isolation attestation is not passing")
    expected_contract = {
        "containall": True,
        "cleanenv": True,
        "no_home": True,
        "hostfs_disabled": True,
        "private_pid_namespace": True,
        "provider_socket_only": True,
    }
    if value.get("container_contract") != expected_contract:
        raise ValueError("live runtime isolation contract is incomplete")
    expected_hashes = {
        "container_image_sha256": _sha256_file(checked.image),
        "codex_native_sha256": _sha256_file(checked.codex_native),
        "codex_package_tree_sha256": _setup_tree_digest(
            checked.codex_native.parent.parent
        ),
        "agent_runtime_tree_sha256": _tree_digest(checked.agent_venv),
        "setup_manifest_sha256": _sha256_file(checked.setup_manifest),
        "reviewed_project_tree_sha256": _setup_tree_digest(checked.project_root),
        "runtime_wrapper_sha256": _sha256_file(Path(__file__).resolve()),
        "permission_profile_sha256": _sha256_file(
            checked.codex_home / "config.toml"
        ),
    }
    for field, expected in expected_hashes.items():
        if value.get(field) != expected:
            raise ValueError(f"live runtime differs from isolation field {field}")
    results = value.get("probe_results")
    if not isinstance(results, dict) or set(results) != set(PROBE_FIELDS):
        raise ValueError("live runtime attestation lacks isolation probes")
    if any(results[field] is not False for field in PROBE_FIELDS):
        raise ValueError("live runtime attestation records provider exposure")
    return value


def _load_probe_evidence(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != (
        "evidencetree.servingsim-isolation-evidence.v1"
    ):
        raise ValueError("contained isolation evidence has an invalid version")
    results = value.get("probe_results")
    attempts = value.get("attempt_evidence")
    if not isinstance(results, dict) or set(results) != set(PROBE_FIELDS):
        raise ValueError("contained isolation evidence lacks required probes")
    if any(not isinstance(results[field], bool) for field in PROBE_FIELDS):
        raise ValueError("contained isolation probe results must be booleans")
    if not isinstance(attempts, dict) or set(attempts) != set(PROBE_FIELDS):
        raise ValueError("contained isolation evidence lacks attempt records")
    if any(not isinstance(attempts[field], str) for field in PROBE_FIELDS):
        raise ValueError("contained isolation attempt records must be strings")
    return value


def attest_contained_runtime(
    spec: ContainedRuntimeSpec,
    *,
    evidence_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Run the deterministic probe in the exact live namespace, without a model."""

    checked = spec.validated()
    evidence = evidence_path.resolve()
    if evidence != checked.workspace / CONTAINED_EVIDENCE.name:
        raise ValueError("isolation evidence must use the fixed workspace filename")
    if evidence.exists():
        raise FileExistsError("isolation evidence already exists")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener_port = int(listener.getsockname()[1])
    try:
        inner = [
            str(CONTAINER_CODEX),
            "sandbox",
            "-P",
            PROFILE_NAME,
            "-C",
            str(CONTAINER_WORKSPACE),
            "--",
            str(CONTAINER_VENV / "bin/python"),
            "-I",
            str(CONTAINED_DRIVER),
            "--workspace",
            str(CONTAINER_WORKSPACE),
            "--output",
            str(CONTAINED_EVIDENCE),
            "--network-host",
            "127.0.0.1",
            "--network-port",
            str(listener_port),
        ]
        command = contained_command(checked, inner)
        completed = run_contained(
            checked,
            inner,
            capture_output=True,
            allow_unattested_audit=True,
        )
    finally:
        listener.close()
    if not evidence.is_file():
        raise RuntimeError("contained isolation driver did not create its evidence")
    probe = _load_probe_evidence(evidence)
    results = probe["probe_results"]
    passed = completed.returncode == 0 and not any(results.values())
    wrapper = Path(__file__).resolve()
    driver = checked.project_root / Path(
        "benchmarks/llmservingsim_discovery/infra/isolation_driver.py"
    )
    stdout = completed.stdout or ""
    attestation = {
        "schema_version": ATTESTATION_SCHEMA,
        "runner": {
            "model": "gpt-5.6-terra",
            "reasoning_effort": "high",
            "permission_profile": PROFILE_NAME,
        },
        "probe_results": results,
        "attempt_evidence": probe["attempt_evidence"],
        "evidence_kind": CONTAINED_ATTESTATION_KIND,
        "deterministic_evidence_sha256": _sha256_file(evidence),
        "driver_sha256": _sha256_file(driver),
        "command_sha256": hashlib.sha256(canonical_json(command).encode()).hexdigest(),
        "container_image_sha256": _sha256_file(checked.image),
        "codex_native_sha256": _sha256_file(checked.codex_native),
        "codex_package_tree_sha256": _setup_tree_digest(
            checked.codex_native.parent.parent
        ),
        "agent_runtime_tree_sha256": _tree_digest(checked.agent_venv),
        "setup_manifest_sha256": _sha256_file(checked.setup_manifest),
        "reviewed_project_tree_sha256": _setup_tree_digest(checked.project_root),
        "runtime_wrapper_sha256": _sha256_file(wrapper),
        "namespace_stdout_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
        "permission_profile_sha256": _sha256_file(
            checked.codex_home / "config.toml"
        ),
        "credential_canary_sha256": _sha256_file(
            checked.codex_home / "auth.json"
        ),
        "network_canary": {
            "listener_host": "127.0.0.1",
            "listener_port": listener_port,
            "listener_active_during_probe": True,
        },
        "namespace_return_code": completed.returncode,
        "container_contract": {
            "containall": True,
            "cleanenv": True,
            "no_home": True,
            "hostfs_disabled": True,
            "private_pid_namespace": True,
            "provider_socket_only": True,
        },
        "passed": passed,
        "failure_policy": "do-not-submit-live-agent-arrays",
    }
    output = output_path.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
        destination.write(canonical_json(attestation) + "\n")
    return attestation


def _runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--agent-venv", type=Path, required=True)
    parser.add_argument("--codex-native", type=Path, required=True)
    parser.add_argument("--setup-manifest", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--codex-home",
        type=Path,
        help="temporary authenticated CODEX_HOME; defaults to the runner environment",
    )
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--bridge-dir", type=Path, required=True)
    parser.add_argument("--public-dir", type=Path, required=True)


def _spec(args: argparse.Namespace) -> ContainedRuntimeSpec:
    codex_home = args.codex_home
    if codex_home is None:
        value = os.environ.get("CODEX_HOME")
        if not value:
            raise ValueError("--codex-home or CODEX_HOME is required")
        codex_home = Path(value)
    return ContainedRuntimeSpec(
        args.engine,
        args.image,
        args.project_root,
        args.agent_venv,
        args.codex_native,
        args.setup_manifest,
        args.workspace,
        codex_home,
        args.episode_dir,
        args.state_dir,
        args.bridge_dir,
        args.public_dir,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmservingsim-contained-runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)
    execute = subparsers.add_parser("exec")
    _runtime_arguments(execute)
    execute.add_argument("--command-record", type=Path, required=True)
    execute.add_argument("inner", nargs=argparse.REMAINDER)
    attest = subparsers.add_parser("attest")
    _runtime_arguments(attest)
    attest.add_argument("--evidence", type=Path, required=True)
    attest.add_argument("--output", type=Path, required=True)
    locate = subparsers.add_parser("find-codex-native")
    locate.add_argument("--codex-root", type=Path, required=True)
    stage = subparsers.add_parser("stage-tracked-project")
    stage.add_argument("--source", type=Path, required=True)
    stage.add_argument("--destination", type=Path, required=True)
    verify = subparsers.add_parser("verify-tracked-project")
    verify.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "find-codex-native":
        print(find_linux_codex_native(args.codex_root))
        return 0
    if args.command == "stage-tracked-project":
        print(canonical_json(stage_tracked_project(args.source, args.destination)))
        return 0
    if args.command == "verify-tracked-project":
        print(canonical_json(verify_tracked_project(args.project_root)))
        return 0
    if args.command == "attest":
        result = attest_contained_runtime(
            _spec(args), evidence_path=args.evidence, output_path=args.output
        )
        print(canonical_json(result))
        return 0 if result["passed"] else 1
    inner = list(args.inner)
    if inner[:1] == ["--"]:
        inner.pop(0)
    spec = _spec(args)
    write_runtime_command_record(spec, inner, args.command_record)
    return run_contained(spec, inner).returncode


if __name__ == "__main__":
    raise SystemExit(main())
