"""Validate and atomically publish the compute-built simulator runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import uuid
from pathlib import Path
from typing import Any

from .codex_asset import verify_codex_asset
from .pins import (
    load_pins,
    sha256_file,
    verify_git_checkout,
    verify_upstream_checkout,
)
from .python_asset import MANIFEST_NAME as PYTHON_ASSET_MANIFEST_NAME
from .python_asset import verify_python_runtime

CHAKRA_SUBMODULE = Path("astra-sim/extern/graph_frontend/chakra")
CHAKRA_RUNTIME_FILES = (
    Path("schema/protobuf/et_def.proto"),
    Path("schema/protobuf/et_def_pb2.py"),
    Path("src/converter/converter.py"),
    Path("src/converter/llm_converter.py"),
    Path("src/converter/pytorch_converter.py"),
    Path("src/converter/pytorch_node.py"),
    Path("src/converter/pytorch_tensor.py"),
    Path("src/converter/text_converter.py"),
    Path("src/third_party/utils/protolib.py"),
)
ASTRA_BUILD_ROOT = Path("astra-sim/build/astra_analytical/build")
ASTRA_ABSOLUTE_BUILD_LINKS = {
    Path("AnalyticalAstra/bin/AnalyticalAstra"): Path(
        "/workspace/astra-sim/build/astra_analytical/build/bin/"
        "AstraSim_Analytical_Congestion_Unaware"
    ),
    Path("AstraCongestion/bin/AstraCongestion"): Path(
        "/workspace/astra-sim/build/astra_analytical/build/bin/"
        "AstraSim_Analytical_Congestion_Aware"
    ),
}


def _tree_digest(root: Path) -> str:
    if root.is_symlink():
        raise ValueError("setup tree root must not be a symlink")
    root = root.resolve(strict=True)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        if path.is_symlink():
            link = os.readlink(path)
            if Path(link).is_absolute():
                raise ValueError(f"setup symlink must be relocatable: {path}")
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(f"setup symlink cannot be resolved: {path}") from error
            if not target.is_relative_to(root):
                raise ValueError(f"setup symlink escapes its tree: {path}")
            encoded_link = link.encode()
            digest.update(b"L")
            digest.update(len(encoded_link).to_bytes(8, "big"))
            digest.update(encoded_link)
        elif path.is_file():
            digest.update(b"F")
            digest.update(bytes.fromhex(sha256_file(path)))
        elif path.is_dir():
            digest.update(b"D")
        else:
            raise ValueError(f"setup contains a non-file entry: {path}")
    return digest.hexdigest()


def normalize_in_tree_symlinks(
    root: Path,
    *,
    container_root: Path | None = None,
    host_root: Path | None = None,
) -> None:
    """Rewrite absolute build links as relocatable links within ``root``.

    The pinned ASTRA-Sim build creates compatibility symlinks whose targets are
    absolute paths in the allocation-local checkout.  Published setup trees
    must be relocatable, so normalize only links that resolve inside the exact
    build tree and reject every escaping or dangling link.
    """

    if root.is_symlink():
        raise ValueError("symlink-normalization root must not be a symlink")
    root = root.resolve(strict=True)
    if (container_root is None) != (host_root is None):
        raise ValueError("container and host roots must be supplied together")
    resolved_host_root: Path | None = None
    if container_root is not None:
        if not container_root.is_absolute():
            raise ValueError("container root must be absolute")
        if host_root is None:
            raise AssertionError("host root validation is inconsistent")
        resolved_host_root = host_root.resolve(strict=True)
    for path in sorted(root.rglob("*")):
        if not path.is_symlink():
            continue
        raw_target = Path(os.readlink(path))
        try:
            if raw_target.is_absolute():
                if container_root is None or resolved_host_root is None:
                    raise ValueError("absolute build symlink lacks a container mapping")
                relative_target = raw_target.relative_to(container_root)
                target = (resolved_host_root / relative_target).resolve(strict=True)
            else:
                target = path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ValueError("build symlink cannot be resolved") from error
        except ValueError as error:
            raise ValueError("build symlink escapes the container mapping") from error
        if not target.is_relative_to(root):
            raise ValueError("build symlink escapes the pinned build tree")
        if raw_target.is_absolute():
            relative_target = os.path.relpath(target, start=path.parent.resolve())
            target_is_directory = target.is_dir()
            path.unlink()
            path.symlink_to(relative_target, target_is_directory=target_is_directory)
    _tree_digest(root)


def normalize_pinned_astra_build_links(source: Path) -> None:
    """Require and normalize the exact links emitted by the pinned ASTRA build."""

    if source.is_symlink():
        raise ValueError("pinned simulator source must not be a symlink")
    source = source.resolve(strict=True)
    build = source / ASTRA_BUILD_ROOT
    observed = {
        path.relative_to(build): Path(os.readlink(path))
        for path in sorted(build.rglob("*"))
        if path.is_symlink() and Path(os.readlink(path)).is_absolute()
    }
    if observed != ASTRA_ABSOLUTE_BUILD_LINKS:
        raise ValueError("pinned ASTRA build emitted unexpected absolute links")
    normalize_in_tree_symlinks(
        build,
        container_root=Path("/workspace"),
        host_root=source,
    )


def _verify_chakra_tree(chakra_source: Path, runtime: Path) -> str:
    observed = {
        path.relative_to(runtime)
        for path in runtime.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if observed != set(CHAKRA_RUNTIME_FILES):
        raise ValueError("staged Chakra runtime has an unexpected file inventory")
    for relative in CHAKRA_RUNTIME_FILES:
        source_path = chakra_source / relative
        runtime_path = runtime / relative
        if (
            not source_path.is_file()
            or source_path.is_symlink()
            or not runtime_path.is_file()
            or runtime_path.is_symlink()
            or sha256_file(source_path) != sha256_file(runtime_path)
        ):
            raise ValueError("staged Chakra runtime differs from the pinned submodule")
    return _tree_digest(runtime)


def stage_chakra_runtime(source: Path, python_root: Path) -> Path:
    """Stage only the pinned Chakra modules used by the LLM converter."""

    if source.is_symlink() or python_root.is_symlink():
        raise ValueError("Chakra staging roots must not be symlinks")
    source = source.resolve(strict=True)
    python_root = python_root.resolve(strict=True)
    chakra_source = source / CHAKRA_SUBMODULE
    if chakra_source.is_symlink():
        raise ValueError("pinned Chakra source must not be a symlink")
    runtime = python_root / "chakra"
    if runtime.exists() or runtime.is_symlink():
        raise FileExistsError("Chakra runtime destination already exists")
    incoming = python_root / f".chakra-incoming-{uuid.uuid4().hex}"
    incoming.mkdir(mode=0o700)
    try:
        for relative in CHAKRA_RUNTIME_FILES:
            source_path = chakra_source / relative
            if not source_path.is_file() or source_path.is_symlink():
                raise ValueError("pinned Chakra runtime source is incomplete")
            destination = incoming / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
        _verify_chakra_tree(chakra_source, incoming)
        os.replace(incoming, runtime)
    finally:
        if incoming.exists():
            shutil.rmtree(incoming)
    verify_chakra_runtime(source, python_root)
    return runtime


def verify_chakra_runtime(source: Path, python_root: Path) -> str:
    """Bind the staged converter exactly to the verified Chakra submodule."""

    if source.is_symlink() or python_root.is_symlink():
        raise ValueError("Chakra verification roots must not be symlinks")
    source = source.resolve(strict=True)
    python_root = python_root.resolve(strict=True)
    chakra_source = source / CHAKRA_SUBMODULE
    runtime = python_root / "chakra"
    return _verify_chakra_tree(chakra_source, runtime)


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _require_clean_tracked_checkout(root: Path) -> None:
    completed = subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=no",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout.strip():
        raise ValueError("pinned simulator checkout has tracked modifications")


def _verify_agent_runtime(agent_python: Path) -> dict[str, str]:
    python = verify_python_runtime(agent_python)
    completed = subprocess.run(
        [
            str(python),
            "-B",
            "-I",
            "-c",
            (
                "import evidence_tree, mcp, carbonforge_minilab_host; "
                "from evidence_tree.codex_runner import run_discovery; "
                "import cffi, cryptography, encodings, json, platform, site, "
                "pydantic_core, sqlite3, ssl, sys, sysconfig; "
                "from pathlib import Path; "
                "root=Path(sys.argv[1]).resolve(); "
                "prefixes=(sys.prefix,sys.base_prefix,sys.exec_prefix,"
                "sys.base_exec_prefix); "
                "assert all(Path(value).resolve()==root for value in prefixes); "
                "assert Path(sys.executable).resolve()==root/'bin/python3.10'; "
                "assert Path(sysconfig.get_path('stdlib')).resolve()=="
                "root/'lib/python3.10'; "
                "assert Path(sysconfig.get_path('purelib')).resolve()=="
                "root/'lib/python3.10/site-packages'; "
                "assert site.ENABLE_USER_SITE is False; "
                "allowed=(root,root.parent/'reviewed-project'); "
                "assert all(not value or any(Path(value).resolve().is_relative_to(base) "
                "for base in allowed) for value in sys.path); "
                "assert Path(evidence_tree.__file__).resolve().is_relative_to("
                "root.parent/'reviewed-project/src'); "
                "assert callable(run_discovery); "
                "print(json.dumps({'python': platform.python_version(), "
                "'openssl': ssl.OPENSSL_VERSION, 'sqlite': sqlite3.sqlite_version}, "
                "sort_keys=True, separators=(',', ':')))"
            ),
            str(agent_python),
        ],
        check=False,
        capture_output=True,
        text=True,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
        },
    )
    if completed.returncode != 0:
        raise ValueError(
            "agent runtime import/MCP preflight failed: " + completed.stderr[-1000:]
        )
    try:
        versions = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("agent runtime preflight did not report exact versions") from error
    pins = load_pins()["python"]
    expected = {
        "python": pins["version"],
        "openssl": pins["openssl_version"],
        "sqlite": pins["sqlite_version"],
    }
    if versions != expected:
        raise ValueError("agent runtime versions differ from the pinned standalone Python")
    return expected


def _find_linux_codex_native(codex_root: Path) -> Path:
    candidates: list[Path] = []
    for path in codex_root.rglob("codex"):
        if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
            continue
        if ".bin" in path.parts:
            continue
        with path.open("rb") as source:
            if source.read(4) == b"\x7fELF":
                candidates.append(path.resolve())
    if len(candidates) != 1:
        raise ValueError(
            "pinned Codex asset tree must contain exactly one native Linux executable"
        )
    return candidates[0]


def _codex_native_version(staging: Path) -> tuple[Path, str, Path]:
    native = _find_linux_codex_native(staging / "codex")
    version_record = staging / "codex-native-version.txt"
    if not version_record.is_file():
        raise ValueError("setup lacks the contained native Codex version preflight")
    version = version_record.read_text(encoding="utf-8").strip()
    pinned_version = load_pins()["codex"]["version"]
    if version != f"codex-cli {pinned_version}":
        raise ValueError("contained native Codex version differs from the pinned release")
    return native, version, version_record


def _contained_agent_runtime(staging: Path) -> tuple[Path, str, Path, Path]:
    runtime = staging / "contained-agent-venv"
    python = runtime / "bin/python"
    version_record = staging / "contained-agent-python-version.txt"
    lock = staging / "contained-agent-lock.txt"
    requirements = staging / "contained-agent-requirements.txt"
    if (
        not python.is_file()
        or python.is_symlink()
        or not os.access(python, os.X_OK)
    ):
        raise ValueError("contained agent Python must be one copied executable")
    with python.open("rb") as source:
        if source.read(4) != b"\x7fELF":
            raise ValueError("contained agent Python must be a Linux ELF executable")
    if not version_record.is_file() or not lock.is_file() or not requirements.is_file():
        raise ValueError("contained agent runtime lacks its preflight or lock records")
    version = version_record.read_text(encoding="utf-8").strip()
    if not version or "\n" in version:
        raise ValueError("contained agent Python preflight lacks one exact version")
    if not lock.read_text(encoding="utf-8").strip():
        raise ValueError("contained agent runtime lock is empty")
    if not requirements.read_text(encoding="utf-8").strip():
        raise ValueError("contained agent requirements export is empty")
    return python, version, lock, requirements


def _reviewed_project(staging: Path) -> tuple[Path, dict[str, Any]]:
    project = staging / "reviewed-project"
    marker_path = project / ".evidencetree-tracked-source.json"
    if not marker_path.is_file() or marker_path.is_symlink():
        raise ValueError("setup lacks its tracked-only reviewed project export")
    if any(path.is_symlink() for path in project.rglob("*")):
        raise ValueError("reviewed project export cannot contain symlinks")
    marker = _read(marker_path)
    if (
        marker.get("schema_version") != "evidencetree.tracked-source-export.v1"
        or not isinstance(marker.get("git_commit"), str)
        or len(marker["git_commit"]) != 40
        or not isinstance(marker.get("files"), dict)
    ):
        raise ValueError("reviewed project marker has an invalid shape")
    observed = {
        path.relative_to(project).as_posix(): sha256_file(path)
        for path in sorted(project.rglob("*"))
        if path.is_file() and path != marker_path
    }
    if observed != marker["files"]:
        raise ValueError("reviewed project bytes differ from the tracked export")
    return project, marker


def _uv_version(staging: Path) -> tuple[str, Path, Path]:
    host_record = staging / "uv-version.txt"
    contained_record = staging / "uv-contained-version.txt"
    if not host_record.is_file() or not contained_record.is_file():
        raise ValueError("setup lacks its host or contained uv native preflight")
    host_version = host_record.read_text(encoding="utf-8").strip()
    contained_version = contained_record.read_text(encoding="utf-8").strip()
    if (
        host_version != load_pins()["uv"]["version_output"]
        or contained_version != host_version
    ):
        raise ValueError("setup uv executable differs from the pinned 0.8.4 release")
    return host_version, host_record, contained_record


def prepare_setup(staging: Path) -> dict[str, Any]:
    source = staging / "source"
    image = staging / "llmservingsim.sif"
    python = staging / "python"
    codex = staging / "codex"
    host_agent_python = staging / "host-agent-python"
    host_agent_lock = staging / "host-agent-lock.txt"
    python_lock = staging / "simulator-python-lock.txt"
    verify_git_checkout(source)
    verify_upstream_checkout(source)
    _require_clean_tracked_checkout(source)
    if not image.is_file() or image.stat().st_size == 0:
        raise ValueError("setup lacks a non-empty Singularity image")
    if not python.is_dir() or not any(python.iterdir()):
        raise ValueError("setup lacks simulator Python dependencies")
    if not python_lock.is_file() or not python_lock.read_text(encoding="utf-8").strip():
        raise ValueError("setup lacks the resolved simulator Python lock")
    chakra_runtime_tree_sha256 = verify_chakra_runtime(source, python)
    verify_codex_asset(codex)
    codex_native, codex_native_version, codex_native_version_record = (
        _codex_native_version(staging)
    )
    host_agent_versions = _verify_agent_runtime(host_agent_python)
    if not host_agent_lock.is_file() or not host_agent_lock.read_text(
        encoding="utf-8"
    ).strip():
        raise ValueError("setup lacks the standalone host-agent dependency lock")
    contained_python, contained_python_version, contained_lock, contained_requirements = (
        _contained_agent_runtime(staging)
    )
    reviewed_project, reviewed_marker = _reviewed_project(staging)
    uv_version, uv_version_record, uv_contained_version_record = _uv_version(staging)
    binary = source / (
        "astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
    )
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("pinned ASTRA-Sim analytical backend was not compiled")
    pins = load_pins()
    manifest = {
        "schema_version": "evidencetree.llmservingsim-setup-manifest.v1",
        "llmservingsim_commit": pins["llmservingsim"]["commit"],
        "recursive_submodules": pins["llmservingsim"]["submodules"],
        "container_manifest_digest": pins["container"]["manifest_digest"],
        "container_sif_sha256": sha256_file(image),
        "simulator_source_tree_sha256": _tree_digest(source),
        "simulator_python_tree_sha256": _tree_digest(python),
        "simulator_python_lock_sha256": sha256_file(python_lock),
        "chakra_runtime_tree_sha256": chakra_runtime_tree_sha256,
        "codex_tree_sha256": _tree_digest(codex),
        "codex_native_relative_path": codex_native.relative_to(codex).as_posix(),
        "codex_native_sha256": sha256_file(codex_native),
        "codex_native_version": codex_native_version,
        "codex_native_version_record_sha256": sha256_file(
            codex_native_version_record
        ),
        "host_agent_python_tree_sha256": _tree_digest(host_agent_python),
        "host_agent_python_version": host_agent_versions["python"],
        "host_agent_python_openssl_version": host_agent_versions["openssl"],
        "host_agent_python_sqlite_version": host_agent_versions["sqlite"],
        "host_agent_python_asset_manifest_sha256": sha256_file(
            host_agent_python / PYTHON_ASSET_MANIFEST_NAME
        ),
        "host_agent_python_archive_sha256": pins["python"]["asset"]["sha256"],
        "host_agent_python_payload_tree_sha256": pins["python"]["asset"][
            "tree_sha256"
        ],
        "host_agent_python_core_tree_sha256": pins["python"]["asset"][
            "core_tree_sha256"
        ],
        "host_agent_python_binary_sha256": sha256_file(
            host_agent_python / pins["python"]["asset"]["python_relative_path"]
        ),
        "host_agent_lock_sha256": sha256_file(host_agent_lock),
        "host_agent_requirements_sha256": sha256_file(contained_requirements),
        "contained_agent_venv_tree_sha256": _tree_digest(
            staging / "contained-agent-venv"
        ),
        "contained_agent_python_sha256": sha256_file(contained_python),
        "contained_agent_python_version": contained_python_version,
        "contained_agent_lock_sha256": sha256_file(contained_lock),
        "contained_agent_requirements_sha256": sha256_file(contained_requirements),
        "reviewed_project_tree_sha256": _tree_digest(reviewed_project),
        "reviewed_project_marker_sha256": sha256_file(
            reviewed_project / ".evidencetree-tracked-source.json"
        ),
        "reviewed_project_git_commit": reviewed_marker["git_commit"],
        "project_uv_lock_sha256": sha256_file(reviewed_project / "uv.lock"),
        "project_pyproject_sha256": sha256_file(reviewed_project / "pyproject.toml"),
        "agent_uv_version": pins["uv"]["version"],
        "agent_uv_archive_sha256": pins["uv"]["asset"]["sha256"],
        "agent_uv_binary_sha256": pins["uv"]["asset"]["files"]["uv"]["sha256"],
        "agent_uv_version_output": uv_version,
        "agent_uv_version_record_sha256": sha256_file(uv_version_record),
        "agent_uv_contained_version_record_sha256": sha256_file(
            uv_contained_version_record
        ),
        "analytical_backend_sha256": sha256_file(binary),
    }
    manifest_path = staging / "setup-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    marker = {
        "schema_version": "evidencetree.llmservingsim-setup-finalized.v1",
        "manifest_sha256": sha256_file(manifest_path),
    }
    (staging / "FINALIZED").write_text(
        json.dumps(marker, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_setup(path: Path) -> dict[str, Any]:
    marker_path = path / "FINALIZED"
    manifest_path = path / "setup-manifest.json"
    if not marker_path.is_file() or not manifest_path.is_file():
        raise ValueError("simulator setup is not finalized")
    marker = _read(marker_path)
    manifest = _read(manifest_path)
    if marker.get("schema_version") != "evidencetree.llmservingsim-setup-finalized.v1":
        raise ValueError("setup FINALIZED marker has an invalid schema")
    if sha256_file(manifest_path) != marker.get("manifest_sha256"):
        raise ValueError("setup manifest differs from FINALIZED marker")
    verify_git_checkout(path / "source")
    verify_upstream_checkout(path / "source")
    _require_clean_tracked_checkout(path / "source")
    binary = path / (
        "source/astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
    )
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("finalized setup lacks the analytical backend")
    verify_codex_asset(path / "codex")
    codex_native, codex_native_version, codex_native_version_record = (
        _codex_native_version(path)
    )
    host_agent_python = path / "host-agent-python"
    host_agent_versions = _verify_agent_runtime(host_agent_python)
    host_agent_lock = path / "host-agent-lock.txt"
    if not host_agent_lock.is_file() or not host_agent_lock.read_text(
        encoding="utf-8"
    ).strip():
        raise ValueError("finalized setup lacks the host-agent dependency lock")
    contained_python, contained_python_version, contained_lock, contained_requirements = (
        _contained_agent_runtime(path)
    )
    reviewed_project, reviewed_marker = _reviewed_project(path)
    uv_version, uv_version_record, uv_contained_version_record = _uv_version(path)
    pins = load_pins()
    expected = {
        "container_sif_sha256": sha256_file(path / "llmservingsim.sif"),
        "simulator_source_tree_sha256": _tree_digest(path / "source"),
        "simulator_python_tree_sha256": _tree_digest(path / "python"),
        "simulator_python_lock_sha256": sha256_file(path / "simulator-python-lock.txt"),
        "chakra_runtime_tree_sha256": verify_chakra_runtime(
            path / "source", path / "python"
        ),
        "codex_tree_sha256": _tree_digest(path / "codex"),
        "codex_native_relative_path": codex_native.relative_to(
            path / "codex"
        ).as_posix(),
        "codex_native_sha256": sha256_file(codex_native),
        "codex_native_version": codex_native_version,
        "codex_native_version_record_sha256": sha256_file(
            codex_native_version_record
        ),
        "host_agent_python_tree_sha256": _tree_digest(host_agent_python),
        "host_agent_python_version": host_agent_versions["python"],
        "host_agent_python_openssl_version": host_agent_versions["openssl"],
        "host_agent_python_sqlite_version": host_agent_versions["sqlite"],
        "host_agent_python_asset_manifest_sha256": sha256_file(
            host_agent_python / PYTHON_ASSET_MANIFEST_NAME
        ),
        "host_agent_python_archive_sha256": pins["python"]["asset"]["sha256"],
        "host_agent_python_payload_tree_sha256": pins["python"]["asset"][
            "tree_sha256"
        ],
        "host_agent_python_core_tree_sha256": pins["python"]["asset"][
            "core_tree_sha256"
        ],
        "host_agent_python_binary_sha256": sha256_file(
            host_agent_python / pins["python"]["asset"]["python_relative_path"]
        ),
        "host_agent_lock_sha256": sha256_file(host_agent_lock),
        "host_agent_requirements_sha256": sha256_file(contained_requirements),
        "contained_agent_venv_tree_sha256": _tree_digest(
            path / "contained-agent-venv"
        ),
        "contained_agent_python_sha256": sha256_file(contained_python),
        "contained_agent_python_version": contained_python_version,
        "contained_agent_lock_sha256": sha256_file(contained_lock),
        "contained_agent_requirements_sha256": sha256_file(contained_requirements),
        "reviewed_project_tree_sha256": _tree_digest(reviewed_project),
        "reviewed_project_marker_sha256": sha256_file(
            reviewed_project / ".evidencetree-tracked-source.json"
        ),
        "reviewed_project_git_commit": reviewed_marker["git_commit"],
        "project_uv_lock_sha256": sha256_file(reviewed_project / "uv.lock"),
        "project_pyproject_sha256": sha256_file(
            reviewed_project / "pyproject.toml"
        ),
        "agent_uv_version": pins["uv"]["version"],
        "agent_uv_archive_sha256": pins["uv"]["asset"]["sha256"],
        "agent_uv_binary_sha256": pins["uv"]["asset"]["files"]["uv"]["sha256"],
        "agent_uv_version_output": uv_version,
        "agent_uv_version_record_sha256": sha256_file(uv_version_record),
        "agent_uv_contained_version_record_sha256": sha256_file(
            uv_contained_version_record
        ),
        "analytical_backend_sha256": sha256_file(binary),
    }
    for field, actual in expected.items():
        if manifest.get(field) != actual:
            raise ValueError(f"finalized setup field {field} no longer matches")
    return manifest


def verify_simulator_subset(path: Path) -> dict[str, Any]:
    """Verify the exact setup subset copied into one simulator task."""

    marker_path = path / "FINALIZED"
    manifest_path = path / "setup-manifest.json"
    if not marker_path.is_file() or not manifest_path.is_file():
        raise ValueError("simulator setup subset is not finalized")
    marker = _read(marker_path)
    manifest = _read(manifest_path)
    if (
        marker.get("schema_version")
        != "evidencetree.llmservingsim-setup-finalized.v1"
        or marker.get("manifest_sha256") != sha256_file(manifest_path)
        or manifest.get("schema_version")
        != "evidencetree.llmservingsim-setup-manifest.v1"
    ):
        raise ValueError("simulator setup subset marker is invalid")
    source = path / "source"
    python = path / "python"
    verify_git_checkout(source)
    verify_upstream_checkout(source)
    _require_clean_tracked_checkout(source)
    reviewed_project, reviewed_marker = _reviewed_project(path)
    binary = source / (
        "astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
    )
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("simulator setup subset lacks the analytical backend")
    expected = {
        "simulator_source_tree_sha256": _tree_digest(source),
        "simulator_python_tree_sha256": _tree_digest(python),
        "simulator_python_lock_sha256": sha256_file(
            path / "simulator-python-lock.txt"
        ),
        "chakra_runtime_tree_sha256": verify_chakra_runtime(source, python),
        "container_sif_sha256": sha256_file(path / "llmservingsim.sif"),
        "reviewed_project_tree_sha256": _tree_digest(reviewed_project),
        "reviewed_project_marker_sha256": sha256_file(
            reviewed_project / ".evidencetree-tracked-source.json"
        ),
        "reviewed_project_git_commit": reviewed_marker["git_commit"],
        "analytical_backend_sha256": sha256_file(binary),
    }
    for field, actual in expected.items():
        if manifest.get(field) != actual:
            raise ValueError(f"simulator setup subset field {field} no longer matches")
    return manifest


def verify_agent_subset(path: Path) -> dict[str, Any]:
    """Verify the trusted host runtime copied into one allocation."""

    marker_path = path / "FINALIZED"
    manifest_path = path / "setup-manifest.json"
    if not marker_path.is_file() or not manifest_path.is_file():
        raise ValueError("agent setup subset is not finalized")
    marker = _read(marker_path)
    manifest = _read(manifest_path)
    if (
        marker.get("schema_version")
        != "evidencetree.llmservingsim-setup-finalized.v1"
        or marker.get("manifest_sha256") != sha256_file(manifest_path)
        or manifest.get("schema_version")
        != "evidencetree.llmservingsim-setup-manifest.v1"
    ):
        raise ValueError("agent setup subset marker is invalid")
    host_agent_python = path / "host-agent-python"
    host_agent_versions = _verify_agent_runtime(host_agent_python)
    host_agent_lock = path / "host-agent-lock.txt"
    host_agent_requirements = path / "contained-agent-requirements.txt"
    if not host_agent_lock.is_file() or not host_agent_lock.read_text(
        encoding="utf-8"
    ).strip():
        raise ValueError("agent setup subset lacks its dependency lock")
    if not host_agent_requirements.is_file() or not host_agent_requirements.read_text(
        encoding="utf-8"
    ).strip():
        raise ValueError("agent setup subset lacks its hash-locked requirements")
    reviewed_project, reviewed_marker = _reviewed_project(path)
    codex_native = verify_codex_asset(path / "codex")
    pins = load_pins()
    expected = {
        "host_agent_python_tree_sha256": _tree_digest(host_agent_python),
        "host_agent_python_version": host_agent_versions["python"],
        "host_agent_python_openssl_version": host_agent_versions["openssl"],
        "host_agent_python_sqlite_version": host_agent_versions["sqlite"],
        "host_agent_python_asset_manifest_sha256": sha256_file(
            host_agent_python / PYTHON_ASSET_MANIFEST_NAME
        ),
        "host_agent_python_archive_sha256": pins["python"]["asset"]["sha256"],
        "host_agent_python_payload_tree_sha256": pins["python"]["asset"][
            "tree_sha256"
        ],
        "host_agent_python_core_tree_sha256": pins["python"]["asset"][
            "core_tree_sha256"
        ],
        "host_agent_python_binary_sha256": sha256_file(
            host_agent_python / pins["python"]["asset"]["python_relative_path"]
        ),
        "host_agent_lock_sha256": sha256_file(host_agent_lock),
        "host_agent_requirements_sha256": sha256_file(host_agent_requirements),
        "codex_tree_sha256": _tree_digest(path / "codex"),
        "codex_native_sha256": sha256_file(codex_native),
        "reviewed_project_tree_sha256": _tree_digest(reviewed_project),
        "reviewed_project_marker_sha256": sha256_file(
            reviewed_project / ".evidencetree-tracked-source.json"
        ),
        "reviewed_project_git_commit": reviewed_marker["git_commit"],
    }
    for field, actual in expected.items():
        if manifest.get(field) != actual:
            raise ValueError(f"agent setup subset field {field} no longer matches")
    return manifest


def _remove_write_permissions(root: Path) -> None:
    for path in [root, *root.rglob("*")]:
        # Virtual environments may contain interpreter symlinks that resolve
        # outside the setup tree.  chmod follows symlinks, so touching one here
        # could mutate a cluster-owned system interpreter rather than the
        # immutable copy we are publishing.
        if path.is_symlink():
            continue
        mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(mode & ~0o222)


def publish_setup(staging: Path, destination: Path) -> Path:
    if destination.exists():
        verify_setup(destination)
        return destination
    prepare_setup(staging)
    destination.parent.mkdir(parents=True, exist_ok=True)
    incoming = destination.parent / f".{destination.name}.incoming-{uuid.uuid4().hex}"
    # The standalone and contained Python runtimes contain reviewed relative
    # links. Preserve them instead of dereferencing them into a different tree
    # during publication.
    staging_digest = _tree_digest(staging)
    shutil.copytree(staging, incoming, symlinks=True)
    if _tree_digest(incoming) != staging_digest:
        raise ValueError("published setup copy differs from its staged source")
    # Shared setup is immutable in its entirety. Every job verifies it before
    # copying the subset it needs into allocation-local storage.
    _remove_write_permissions(incoming)
    try:
        os.replace(incoming, destination)
    except OSError:
        if destination.exists():
            verify_setup(destination)
            return destination
        raise
    verify_setup(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    publish = subparsers.add_parser("publish")
    publish.add_argument("--staging", type=Path, required=True)
    publish.add_argument("--destination", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--setup-root", type=Path, required=True)
    verify_simulator = subparsers.add_parser("verify-simulator")
    verify_simulator.add_argument("--setup-root", type=Path, required=True)
    verify_agent = subparsers.add_parser("verify-agent")
    verify_agent.add_argument("--setup-root", type=Path, required=True)
    normalize_links = subparsers.add_parser("normalize-links")
    normalize_links.add_argument("--root", type=Path, required=True)
    normalize_links.add_argument("--container-root", type=Path)
    normalize_links.add_argument("--host-root", type=Path)
    normalize_astra = subparsers.add_parser("normalize-astra-links")
    normalize_astra.add_argument("--source", type=Path, required=True)
    stage_chakra = subparsers.add_parser("stage-chakra-runtime")
    stage_chakra.add_argument("--source", type=Path, required=True)
    stage_chakra.add_argument("--python-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "publish":
        result = publish_setup(args.staging.resolve(), args.destination.resolve())
        print(result)
    elif args.command == "verify":
        print(json.dumps(verify_setup(args.setup_root.resolve()), sort_keys=True))
    elif args.command == "verify-simulator":
        print(
            json.dumps(
                verify_simulator_subset(args.setup_root.resolve()), sort_keys=True
            )
        )
    elif args.command == "verify-agent":
        print(
            json.dumps(verify_agent_subset(args.setup_root.resolve()), sort_keys=True)
        )
    elif args.command == "normalize-links":
        normalize_in_tree_symlinks(
            args.root,
            container_root=args.container_root,
            host_root=args.host_root,
        )
    elif args.command == "normalize-astra-links":
        normalize_pinned_astra_build_links(args.source)
    else:
        print(
            stage_chakra_runtime(
                args.source.resolve(), args.python_root.resolve()
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
