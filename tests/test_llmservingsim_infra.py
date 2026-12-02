from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import posixpath
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from decimal import Decimal
from pathlib import Path

import pytest

import benchmarks.llmservingsim_discovery.infra.safe_codex as safe_codex_module
from benchmarks.llmservingsim_discovery.contained_runtime import (
    _engine_environment,
)
from benchmarks.llmservingsim_discovery.contained_runtime import (
    _setup_tree_digest as runtime_setup_tree_digest,
)
from benchmarks.llmservingsim_discovery.infra.auth_probe import (
    SENTINEL as AUTH_SENTINEL,
)
from benchmarks.llmservingsim_discovery.infra.auth_probe import (
    finalize as finalize_auth_probe,
)
from benchmarks.llmservingsim_discovery.infra.auth_probe import (
    recover as recover_auth_probe,
)
from benchmarks.llmservingsim_discovery.infra.auth_probe import (
    verify as verify_auth_probe,
)
from benchmarks.llmservingsim_discovery.infra.budget import (
    init_ledger,
    load_verified_ledger,
    reserve,
    settle,
    snapshot_smoke_ledger,
    unlock_full,
)
from benchmarks.llmservingsim_discovery.infra.codex_asset import (
    expected_codex_tree_sha256,
    install_codex_asset,
    verify_codex_asset,
)
from benchmarks.llmservingsim_discovery.infra.exact_power_runner import install_energy_hook
from benchmarks.llmservingsim_discovery.infra.isolation import (
    PROBE_FIELDS,
    attest,
    verify_attestation,
)
from benchmarks.llmservingsim_discovery.infra.isolation_driver import run_probe
from benchmarks.llmservingsim_discovery.infra.permission_profile import (
    PROFILE_FILESYSTEM,
    PROFILE_NAME,
    PROFILE_TOML,
    verify_profile,
    write_profile,
)
from benchmarks.llmservingsim_discovery.infra.pins import (
    expected_provenance_profile_sha256,
    load_campaign,
    load_pins,
    sha256_file,
    verify_local_config,
)
from benchmarks.llmservingsim_discovery.infra.safe_codex import run_authenticated
from benchmarks.llmservingsim_discovery.infra.secret_safety import (
    assert_secret_absent,
    redact_argv,
    redact_text,
    safe_subprocess_environment,
)
from benchmarks.llmservingsim_discovery.infra.setup import (
    ASTRA_ABSOLUTE_BUILD_LINKS,
    ASTRA_BUILD_ROOT,
    CHAKRA_RUNTIME_FILES,
    _remove_write_permissions,
    normalize_in_tree_symlinks,
    normalize_pinned_astra_build_links,
    publish_setup,
    stage_chakra_runtime,
    verify_chakra_runtime,
    verify_simulator_subset,
)
from benchmarks.llmservingsim_discovery.infra.setup import (
    _tree_digest as setup_tree_digest,
)
from benchmarks.llmservingsim_discovery.infra.simulator import (
    container_command,
    simulator_arguments,
    summarize_requests,
)
from benchmarks.llmservingsim_discovery.infra.uv_asset import (
    install_uv_asset,
    verify_uv_asset,
)
from benchmarks.llmservingsim_discovery.infra.workload import (
    cell_for_index,
    cells,
    records_for_cell,
    write_workload,
)


def test_release_container_profiles_and_recursive_submodules_are_pinned() -> None:
    pins = load_pins()
    assert pins["llmservingsim"] == {
        "repository": "https://github.com/casys-kaist/LLMServingSim.git",
        "tag": "v1.1.0",
        "commit": "3012eb1843305512415ac66dfef7743c9f1dea64",
        "submodules": {
            "astra-sim": "f82fb3d861614a2a61febfaf87a1360db05efd81",
            "astra-sim/extern/graph_frontend/chakra": (
                "bf11884f4a8b042219837f63be44e1425d4a35ef"
            ),
            "astra-sim/extern/helper/fmt": "7e73566ce7bd3617cd4b14a2e3a19a2a30b524c7",
            "astra-sim/extern/helper/spdlog": ("63f0875000bf90867aa7c76a831bd834cb7d4b5e"),
            "astra-sim/extern/memory_backend/analytical": (
                "62313ef09abaf6a9764d13e2684ca61247def14b"
            ),
            "astra-sim/extern/network_backend/analytical": (
                "5dc02322f04ac42fcfbb5304d5f7f2fa20d25e3e"
            ),
            "astra-sim/extern/network_backend/analytical/extern/googletest": (
                "1204d634444b0ba6da53201a8b6caf2a502d883c"
            ),
            "astra-sim/extern/network_backend/analytical/extern/yaml-cpp": (
                "3d2888cc8a45da2f420454ad728cdfad01a3d54f"
            ),
            "astra-sim/extern/network_backend/csg-htsim": (
                "67cbbbb1cccdbddc400803414127d044ecd55290"
            ),
            "astra-sim/extern/network_backend/ns-3": (
                "3964b1d41cb5f7b51004c316b0eae1a3713c2498"
            ),
        },
    }
    assert pins["container"]["manifest_digest"] == (
        "sha256:567a0f020f18de9b7391d620041d2fd10120d6e0f1485b5110e0db79c2849305"
    )
    assert pins["codex"] == {
        "version": "0.148.0",
        "release_tag": "rust-v0.148.0",
        "asset": {
            "target": "x86_64-unknown-linux-musl",
            "url": (
                "https://github.com/openai/codex/releases/download/"
                "rust-v0.148.0/codex-package-x86_64-unknown-linux-musl.tar.gz"
            ),
            "sha256": (
                "8c790500af2ba6e74ce4948fe26c651ac1f77f6dbb005b47c8d26ff711146262"
            ),
            "size_bytes": 117653235,
            "files": {
                "bin/codex": {
                    "sha256": (
                        "ac2cfed85fb647d61e0150b8548102b330e4799d9d81ad5d354de701edf6b074"
                    ),
                    "size_bytes": 251271488,
                    "executable": True,
                },
                "bin/codex-code-mode-host": {
                    "sha256": (
                        "0c1776efc4f7acfd308e40d31749a4f2f876f94495dd28d511d0a8646f59970e"
                    ),
                    "size_bytes": 51308472,
                    "executable": True,
                },
                "codex-package.json": {
                    "sha256": (
                        "899bb78003e6720a12b74c0b30ef257399fa28be8f9d062bafccc85baaae41eb"
                    ),
                    "size_bytes": 205,
                    "executable": False,
                },
                "codex-path/rg": {
                    "sha256": (
                        "e62198eb19b136b88c330af83647b5a962cb99b6b1f066758568f12de1974849"
                    ),
                    "size_bytes": 5408904,
                    "executable": True,
                },
                "codex-resources/bwrap": {
                    "sha256": (
                        "77360cb751ccedc5971391444ac86a8a33c15b04d6b4a6fe45f5d25496e62c4c"
                    ),
                    "size_bytes": 529776,
                    "executable": True,
                },
                "codex-resources/zsh/bin/zsh": {
                    "sha256": (
                        "67faaaa89242c4a332e16e508a1977cffc24bf7fca31d4411cdfd101f3831ef3"
                    ),
                    "size_bytes": 898480,
                    "executable": True,
                },
            },
        },
        "model": "gpt-5.6-terra",
        "reasoning_effort": "high",
    }
    assert pins["uv"] == {
        "version": "0.8.4",
        "release_tag": "0.8.4",
        "version_output": "uv 0.8.4",
        "asset": {
            "target": "x86_64-unknown-linux-gnu",
            "url": (
                "https://github.com/astral-sh/uv/releases/download/0.8.4/"
                "uv-x86_64-unknown-linux-gnu.tar.gz"
            ),
            "sha256": (
                "eb61d39fdc6ea21a6d00a24b50376102168240849c5022d3eba331f972ba3934"
            ),
            "size_bytes": 18839146,
            "archive_root": "uv-x86_64-unknown-linux-gnu",
            "files": {
                "uv": {
                    "sha256": (
                        "f7115d43381bd5f1648f7ef78bd3bb00c0e7fd0b7033441d1193ed7464652784"
                    ),
                    "size_bytes": 46110352,
                },
                "uvx": {
                    "sha256": (
                        "a119bc8313764e6cba793788e1c11b84e8c32e59c20dcd4d57aff71b07512694"
                    ),
                    "size_bytes": 361008,
                },
            },
        },
    }
    assert pins["python"]["version"] == "3.10.18"
    assert pins["python"]["openssl_version"] == "OpenSSL 3.0.16 11 Feb 2025"
    assert pins["python"]["sqlite_version"] == "3.49.1"
    assert pins["python"]["asset"] == {
        "target": "x86_64-unknown-linux-gnu",
        "url": (
            "https://github.com/astral-sh/python-build-standalone/releases/download/"
            "20250723/cpython-3.10.18%2B20250723-x86_64-unknown-linux-gnu-"
            "install_only_stripped.tar.gz"
        ),
        "sha256": "0cab2a8a9f4f9c53a6dfed3a1448848267a8db9eac6369aa507dc6f914c7689c",
        "size_bytes": 30222905,
        "archive_root": "python",
        "archive_member_count": 5373,
        "archive_regular_file_count": 4325,
        "archive_symlink_count": 1048,
        "tree_sha256": "112d618fc1dff48ab2bae54c5e812c82936a64fea03ccf35551c80467f38af3d",
        "core_tree_sha256": (
            "e394455f568ce3a5482e72a67380317bed8861f9d87f33706a8ee5bb366bbb12"
        ),
        "site_packages_tree_sha256": (
            "f9d279b39329994a111c083395f6ed9f247e50a94649df213c0100d9287317fa"
        ),
        "site_packages_relative_path": "lib/python3.10/site-packages",
        "python_relative_path": "bin/python3.10",
        "python_sha256": "2882757c9462a8dbbffa1f8a73ac76919f6af73457969499a697d913e9578a2e",
        "python_size_bytes": 23671104,
    }
    assert len(pins["simulator_inputs"]["profile_files"]) == 6
    assert pins["simulator_inputs"]["provenance_profile_sha256"] == (
        expected_provenance_profile_sha256(pins)
    )
    assert verify_local_config() == pins["simulator_inputs"]["cluster_config"]["sha256"]


def test_pre_setup_probe_modules_import_without_project_dependencies() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import benchmarks.llmservingsim_discovery.infra.auth_probe; "
                "import benchmarks.llmservingsim_discovery.infra.safe_codex; "
                "import benchmarks.llmservingsim_discovery.infra.codex_asset; "
                "import benchmarks.llmservingsim_discovery.infra.uv_asset; "
                "import benchmarks.llmservingsim_discovery.infra.python_asset"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root)},
    )
    assert completed.returncode == 0, completed.stderr


def test_host_python_asset_pins_are_code_locked(tmp_path: Path) -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/llmservingsim_discovery/infra/pins.json"
    )
    record = json.loads(source.read_text(encoding="utf-8"))
    record["python"]["asset"]["sha256"] = "0" * 64
    tampered = tmp_path / "pins.json"
    tampered.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="standalone distribution"):
        load_pins(tampered)


def _fake_codex_asset() -> tuple[bytes, dict[str, object]]:
    binary = bytearray(32)
    binary[:7] = b"\x7fELF\x02\x01\x01"
    binary[18:20] = (62).to_bytes(2, "little")
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        directory = tarfile.TarInfo("bin/")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        archive.addfile(directory)
        member = tarfile.TarInfo("bin/codex")
        member.size = len(binary)
        member.mode = 0o755
        archive.addfile(member, io.BytesIO(binary))
    archive_payload = archive_bytes.getvalue()
    pins: dict[str, object] = {
        "codex": {
            "version": "0.148.0",
            "release_tag": "rust-v0.148.0",
            "asset": {
                "target": "x86_64-unknown-linux-musl",
                "url": "https://example.invalid/codex.tar.gz",
                "sha256": hashlib.sha256(archive_payload).hexdigest(),
                "size_bytes": len(archive_payload),
                "files": {
                    "bin/codex": {
                        "sha256": hashlib.sha256(binary).hexdigest(),
                        "size_bytes": len(binary),
                        "executable": True,
                    }
                },
            },
        }
    }
    return archive_payload, pins


def test_native_codex_asset_installs_direct_official_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, pins = _fake_codex_asset()
    downloads = 0

    def fake_download(_url: str, destination: Path) -> None:
        nonlocal downloads
        downloads += 1
        destination.write_bytes(archive)

    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset.platform.system",
        lambda: "Linux",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset.platform.machine",
        lambda: "x86_64",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset._download",
        fake_download,
    )
    root = tmp_path / "codex"
    binary = install_codex_asset(root, pins=pins)
    assert binary == root / "bin/codex"
    assert verify_codex_asset(root, pins=pins) == binary
    assert install_codex_asset(root, pins=pins) == binary
    assert downloads == 1
    assert setup_tree_digest(root) == expected_codex_tree_sha256(pins)


def test_native_codex_asset_rejects_archive_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, pins = _fake_codex_asset()
    pins["codex"]["asset"]["sha256"] = "0" * 64  # type: ignore[index]
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset.platform.system",
        lambda: "Linux",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset.platform.machine",
        lambda: "x86_64",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset._download",
        lambda _url, destination: destination.write_bytes(archive),
    )
    with pytest.raises(ValueError, match="archive hash"):
        install_codex_asset(tmp_path / "codex", pins=pins)
    assert not (tmp_path / "codex").exists()


@pytest.mark.parametrize("variant", ["traversal", "duplicate", "symlink"])
def test_native_codex_asset_rejects_unsafe_archive_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    _archive, pins = _fake_codex_asset()
    binary = bytearray(32)
    binary[:7] = b"\x7fELF\x02\x01\x01"
    binary[18:20] = (62).to_bytes(2, "little")
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        directory = tarfile.TarInfo("bin/")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        member = tarfile.TarInfo("bin/codex")
        if variant == "symlink":
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
            archive.addfile(member)
        else:
            member.size = len(binary)
            archive.addfile(member, io.BytesIO(binary))
        if variant == "duplicate":
            duplicate = tarfile.TarInfo("bin/codex")
            duplicate.size = len(binary)
            archive.addfile(duplicate, io.BytesIO(binary))
        if variant == "traversal":
            escaped = tarfile.TarInfo("../outside")
            escaped.size = 1
            archive.addfile(escaped, io.BytesIO(b"x"))
    payload = archive_bytes.getvalue()
    pins["codex"]["asset"]["sha256"] = hashlib.sha256(payload).hexdigest()  # type: ignore[index]
    pins["codex"]["asset"]["size_bytes"] = len(payload)  # type: ignore[index]
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset.platform.system",
        lambda: "Linux",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset.platform.machine",
        lambda: "x86_64",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.codex_asset._download",
        lambda _url, destination: destination.write_bytes(payload),
    )
    with pytest.raises(ValueError, match="archive"):
        install_codex_asset(tmp_path / "codex", pins=pins)
    assert not (tmp_path / "codex").exists()
    assert not (tmp_path / "outside").exists()


def _fake_uv_asset() -> tuple[bytes, dict[str, object]]:
    binaries: dict[str, bytes] = {}
    for index, name in enumerate(("uv", "uvx"), start=1):
        binary = bytearray(32)
        binary[:7] = b"\x7fELF\x02\x01\x01"
        binary[18:20] = (62).to_bytes(2, "little")
        binary[-1] = index
        binaries[name] = bytes(binary)
    archive_bytes = io.BytesIO()
    archive_root = "uv-x86_64-unknown-linux-gnu"
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        directory = tarfile.TarInfo(f"{archive_root}/")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        archive.addfile(directory)
        for name, binary in binaries.items():
            member = tarfile.TarInfo(f"{archive_root}/{name}")
            member.size = len(binary)
            member.mode = 0o755
            archive.addfile(member, io.BytesIO(binary))
    payload = archive_bytes.getvalue()
    pins: dict[str, object] = {
        "uv": {
            "version": "0.8.4",
            "release_tag": "0.8.4",
            "version_output": "uv 0.8.4",
            "asset": {
                "target": "x86_64-unknown-linux-gnu",
                "url": "https://example.invalid/uv.tar.gz",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
                "archive_root": archive_root,
                "files": {
                    name: {
                        "sha256": hashlib.sha256(binary).hexdigest(),
                        "size_bytes": len(binary),
                    }
                    for name, binary in binaries.items()
                },
            },
        }
    }
    return payload, pins


def _patch_uv_platform_and_download(
    monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.uv_asset.platform.system",
        lambda: "Linux",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.uv_asset.platform.machine",
        lambda: "x86_64",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.uv_asset._download",
        lambda _url, destination: destination.write_bytes(payload),
    )


def test_native_uv_asset_installs_exact_official_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload, pins = _fake_uv_asset()
    _patch_uv_platform_and_download(monkeypatch, payload)
    root = tmp_path / "uv-bootstrap"
    binary = install_uv_asset(root, pins=pins)
    assert binary == root / "bin/uv"
    assert verify_uv_asset(root, pins=pins) == binary
    assert install_uv_asset(root, pins=pins) == binary
    assert sorted(path.relative_to(root).as_posix() for path in root.rglob("*")) == [
        "asset-manifest.json",
        "bin",
        "bin/uv",
        "bin/uvx",
    ]


@pytest.mark.parametrize("mismatch", ["archive", "member"])
def test_native_uv_asset_rejects_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    payload, pins = _fake_uv_asset()
    if mismatch == "archive":
        pins["uv"]["asset"]["sha256"] = "0" * 64  # type: ignore[index]
    else:
        pins["uv"]["asset"]["files"]["uv"]["sha256"] = "0" * 64  # type: ignore[index]
    _patch_uv_platform_and_download(monkeypatch, payload)
    with pytest.raises(ValueError, match="archive hash|executable differs"):
        install_uv_asset(tmp_path / "uv-bootstrap", pins=pins)
    assert not (tmp_path / "uv-bootstrap").exists()


@pytest.mark.parametrize("variant", ["traversal", "duplicate", "symlink"])
def test_native_uv_asset_rejects_unsafe_archive_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    _payload, pins = _fake_uv_asset()
    archive_root = pins["uv"]["asset"]["archive_root"]  # type: ignore[index]
    binary = bytearray(32)
    binary[:7] = b"\x7fELF\x02\x01\x01"
    binary[18:20] = (62).to_bytes(2, "little")
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        directory = tarfile.TarInfo(f"{archive_root}/")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        for name in ("uv", "uvx"):
            member = tarfile.TarInfo(f"{archive_root}/{name}")
            if variant == "symlink" and name == "uv":
                member.type = tarfile.SYMTYPE
                member.linkname = "../../outside"
                archive.addfile(member)
            else:
                member.size = len(binary)
                archive.addfile(member, io.BytesIO(binary))
        if variant == "duplicate":
            duplicate = tarfile.TarInfo(f"{archive_root}/uv")
            duplicate.size = len(binary)
            archive.addfile(duplicate, io.BytesIO(binary))
        if variant == "traversal":
            escaped = tarfile.TarInfo("../outside")
            escaped.size = 1
            archive.addfile(escaped, io.BytesIO(b"x"))
    payload = archive_bytes.getvalue()
    pins["uv"]["asset"]["sha256"] = hashlib.sha256(payload).hexdigest()  # type: ignore[index]
    pins["uv"]["asset"]["size_bytes"] = len(payload)  # type: ignore[index]
    _patch_uv_platform_and_download(monkeypatch, payload)
    with pytest.raises(ValueError, match="archive"):
        install_uv_asset(tmp_path / "uv-bootstrap", pins=pins)
    assert not (tmp_path / "uv-bootstrap").exists()
    assert not (tmp_path / "outside").exists()


def test_setup_hardening_never_chmods_external_symlink_targets(
    tmp_path: Path,
) -> None:
    external = tmp_path / "system-python"
    external.write_bytes(b"external interpreter")
    external.chmod(0o700)
    setup = tmp_path / "setup"
    setup.mkdir()
    local_file = setup / "manifest.json"
    local_file.write_text("{}\n", encoding="utf-8")
    (setup / "python").symlink_to(external)

    _remove_write_permissions(setup)
    try:
        assert external.stat().st_mode & 0o777 == 0o700
        assert (setup / "python").is_symlink()
        assert local_file.stat().st_mode & 0o222 == 0
    finally:
        # Restore only the test-owned tree so pytest can remove it. The
        # external target must never need restoration.
        setup.chmod(0o700)
        local_file.chmod(0o600)


def test_setup_publication_preserves_relocatable_venv_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging"
    library = staging / "contained-agent-venv/lib"
    library.mkdir(parents=True)
    (library / "marker.txt").write_text("venv library\n", encoding="utf-8")
    link = staging / "contained-agent-venv/lib64"
    link.symlink_to("lib", target_is_directory=True)
    digest = setup_tree_digest(staging)
    assert runtime_setup_tree_digest(staging) == digest

    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup.prepare_setup",
        lambda _staging: {},
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup.verify_setup",
        lambda root: {"tree_sha256": setup_tree_digest(root)},
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup._remove_write_permissions",
        lambda _root: None,
    )

    destination = tmp_path / "published"
    assert publish_setup(staging, destination) == destination
    published_link = destination / "contained-agent-venv/lib64"
    assert published_link.is_symlink()
    assert os.readlink(published_link) == "lib"
    assert setup_tree_digest(destination) == digest
    assert runtime_setup_tree_digest(destination) == digest


def test_setup_publication_rejects_escaping_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("private\n", encoding="utf-8")
    (staging / "escape").symlink_to(outside)
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup.prepare_setup",
        lambda _staging: {},
    )
    with pytest.raises(ValueError, match="relocatable|escapes"):
        publish_setup(staging, tmp_path / "published")
    assert not (tmp_path / "published").exists()


def test_astra_build_links_are_made_relocatable_and_cannot_escape(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    build = source / "build"
    binary = build / "bin/AnalyticalAstra"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"native binary")
    compatibility = build / "AnalyticalAstra/bin/AnalyticalAstra"
    compatibility.parent.mkdir(parents=True)
    compatibility.symlink_to("/workspace/build/bin/AnalyticalAstra")

    normalize_in_tree_symlinks(
        build, container_root=Path("/workspace"), host_root=source
    )
    assert compatibility.is_symlink()
    assert not Path(os.readlink(compatibility)).is_absolute()
    assert compatibility.resolve() == binary.resolve()

    outside = tmp_path / "outside-link-target"
    outside.write_bytes(b"outside")
    escaping = build / "escape"
    escaping.symlink_to("/outside-link-target")
    with pytest.raises(ValueError, match="escapes"):
        normalize_in_tree_symlinks(
            build, container_root=Path("/workspace"), host_root=source
        )
    assert outside.read_bytes() == b"outside"


def test_pinned_astra_link_inventory_is_exact(tmp_path: Path) -> None:
    source = tmp_path / "source"
    build = source / ASTRA_BUILD_ROOT
    for relative, container_target in ASTRA_ABSOLUTE_BUILD_LINKS.items():
        host_target = source / container_target.relative_to("/workspace")
        host_target.parent.mkdir(parents=True, exist_ok=True)
        host_target.write_bytes(relative.as_posix().encode())
        link = build / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(container_target)

    normalize_pinned_astra_build_links(source)
    for relative in ASTRA_ABSOLUTE_BUILD_LINKS:
        link = build / relative
        assert link.is_symlink()
        assert not Path(os.readlink(link)).is_absolute()
        assert link.resolve(strict=True).is_relative_to(build.resolve())

    unexpected_target = build / "bin/unexpected"
    unexpected_target.write_bytes(b"unexpected")
    unexpected = build / "unexpected-link"
    unexpected.symlink_to(
        "/workspace/astra-sim/build/astra_analytical/build/bin/unexpected"
    )
    with pytest.raises(ValueError, match="unexpected absolute links"):
        normalize_pinned_astra_build_links(source)


def test_minimal_chakra_runtime_is_exactly_bound_to_pinned_sources(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    chakra = source / "astra-sim/extern/graph_frontend/chakra"
    python_root = tmp_path / "python"
    python_root.mkdir()
    for index, relative in enumerate(CHAKRA_RUNTIME_FILES):
        path = chakra / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# pinned runtime file {index}\n", encoding="utf-8")

    runtime = stage_chakra_runtime(source, python_root)
    assert runtime == python_root / "chakra"
    assert verify_chakra_runtime(source, python_root) == setup_tree_digest(runtime)
    observed = {
        path.relative_to(runtime)
        for path in runtime.rglob("*")
        if path.is_file()
    }
    assert observed == set(CHAKRA_RUNTIME_FILES)

    (runtime / "src/converter/converter.py").write_text(
        "# modified\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="differs"):
        verify_chakra_runtime(source, python_root)


def test_chakra_staging_failure_leaves_no_partial_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    chakra = source / "astra-sim/extern/graph_frontend/chakra"
    python_root = tmp_path / "python"
    python_root.mkdir()
    for index, relative in enumerate(CHAKRA_RUNTIME_FILES):
        path = chakra / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# pinned runtime file {index}\n", encoding="utf-8")

    original_copy = shutil.copy2
    copy_count = 0

    def fail_second_copy(source_path: Path, destination: Path) -> Path:
        nonlocal copy_count
        copy_count += 1
        if copy_count == 2:
            raise OSError("injected staging failure")
        return original_copy(source_path, destination)

    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup.shutil.copy2",
        fail_second_copy,
    )
    with pytest.raises(OSError, match="injected staging failure"):
        stage_chakra_runtime(source, python_root)
    assert not (python_root / "chakra").exists()
    assert not list(python_root.glob(".chakra-incoming-*"))


def test_simulator_subset_rejects_untracked_source_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = tmp_path / "setup"
    source = setup / "source"
    chakra = source / "astra-sim/extern/graph_frontend/chakra"
    python_root = setup / "python"
    python_root.mkdir(parents=True)
    for index, relative in enumerate(CHAKRA_RUNTIME_FILES):
        path = chakra / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# pinned runtime file {index}\n", encoding="utf-8")
    stage_chakra_runtime(source, python_root)
    binary = source / (
        "astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
    )
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"analytical backend")
    binary.chmod(0o700)
    image = setup / "llmservingsim.sif"
    image.write_bytes(b"image")
    lock = setup / "simulator-python-lock.txt"
    lock.write_text("msgspec==0.18.6\n", encoding="utf-8")
    reviewed = setup / "reviewed-project"
    reviewed.mkdir()
    reviewed_file = reviewed / "reviewed.py"
    reviewed_file.write_text("# reviewed\n", encoding="utf-8")
    reviewed_marker = reviewed / ".evidencetree-tracked-source.json"
    reviewed_marker.write_text(
        json.dumps(
            {
                "schema_version": "evidencetree.tracked-source-export.v1",
                "git_commit": "a" * 40,
                "files": {"reviewed.py": sha256_file(reviewed_file)},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "evidencetree.llmservingsim-setup-manifest.v1",
        "simulator_source_tree_sha256": setup_tree_digest(source),
        "simulator_python_tree_sha256": setup_tree_digest(python_root),
        "simulator_python_lock_sha256": sha256_file(lock),
        "chakra_runtime_tree_sha256": setup_tree_digest(python_root / "chakra"),
        "container_sif_sha256": sha256_file(image),
        "reviewed_project_tree_sha256": setup_tree_digest(reviewed),
        "reviewed_project_marker_sha256": sha256_file(reviewed_marker),
        "reviewed_project_git_commit": "a" * 40,
        "analytical_backend_sha256": sha256_file(binary),
    }
    manifest_path = setup / "setup-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (setup / "FINALIZED").write_text(
        json.dumps(
            {
                "schema_version": "evidencetree.llmservingsim-setup-finalized.v1",
                "manifest_sha256": sha256_file(manifest_path),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup.verify_git_checkout",
        lambda _source: None,
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup.verify_upstream_checkout",
        lambda _source: None,
    )
    monkeypatch.setattr(
        "benchmarks.llmservingsim_discovery.infra.setup._require_clean_tracked_checkout",
        lambda _source: None,
    )

    assert verify_simulator_subset(setup) == manifest
    (source / "sitecustomize.py").write_text(
        "raise RuntimeError('unbound code')\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="simulator_source_tree_sha256"):
        verify_simulator_subset(setup)


def test_campaign_is_32_cells_by_four_paired_policies_with_exact_budgets() -> None:
    campaign = load_campaign()
    assert len(list(cells(campaign))) == campaign["bank"]["array_tasks"] == 32
    assert len(campaign["bank"]["policies"]) == 4
    assert {policy["prefix_caching"] for policy in campaign["bank"]["policies"]} == {
        False,
        True,
    }
    assert {
        (policy["max_num_seqs"], policy["max_num_batched_tokens"])
        for policy in campaign["bank"]["policies"]
    } == {(8, 1024), (64, 4096)}
    budget = campaign["authorization_budget_usd"]
    smoke = (
        Decimal(budget["smoke"]["authenticated_probe_reservation"])
        + Decimal(budget["smoke"]["episode_reservation"]) * budget["smoke"]["episode_count"]
    )
    full = Decimal(budget["full"]["episode_reservation"]) * budget["full"]["episode_count"]
    assert smoke == Decimal("15.00")
    assert full == Decimal("35.00")


def test_workload_is_deterministic_and_prefix_factor_changes_token_reuse(
    tmp_path: Path,
) -> None:
    no_reuse = cell_for_index(0)
    high_reuse = cell_for_index(16)
    first = records_for_cell(no_reuse)
    second = records_for_cell(no_reuse)
    high = records_for_cell(high_reuse)
    assert first == second
    assert len(first) == len(high) == 64
    assert all(
        len(record["input_tok_ids"]) == record["input_toks"]
        and len(record["output_tok_ids"]) == record["output_toks"]
        for record in first + high
    )
    assert set(first[0]["input_tok_ids"]).isdisjoint(first[1]["input_tok_ids"])
    assert high[0]["input_tok_ids"][:96] == high[1]["input_tok_ids"][:96]
    one = write_workload(tmp_path / "one.jsonl", no_reuse)
    two = write_workload(tmp_path / "two.jsonl", no_reuse)
    assert one["sha256"] == two["sha256"]


def test_v110_command_uses_repo_relative_prefixed_paths_and_current_num_reqs(
    tmp_path: Path,
) -> None:
    policy = load_campaign()["bank"]["policies"][0]
    arguments = simulator_arguments(policy)
    cluster = arguments[arguments.index("--cluster-config") + 1]
    dataset = arguments[arguments.index("--dataset") + 1]
    output = arguments[arguments.index("--output") + 1]
    # v1.1.0 chdirs to astra-sim. build_cluster_config,
    # Router.load_requests, and Scheduler.save_output each prepend ../ to the
    # corresponding argument, so these resolve to sibling binds under
    # /workspace. In particular, an absolute output is not supported: the
    # upstream prefix would turn it into the relative ``..//workspace/...``.
    assert cluster == "evidencetree-infra/configs/single_node_power_instance.json"
    assert dataset == "bank-work/workload.jsonl"
    assert output == f"bank-work/{policy['id']}/requests.csv"
    assert all(not path.startswith("/") for path in (cluster, dataset, output))
    assert "--num-reqs" in arguments
    assert "--num-req" not in arguments
    assert arguments[arguments.index("--num-reqs") + 1] == "64"
    assert arguments[arguments.index("--dtype") + 1] == "bfloat16"
    assert arguments[arguments.index("--kv-cache-dtype") + 1] == "auto"
    assert arguments[arguments.index("--request-routing-policy") + 1] == "LOAD"
    assert arguments[arguments.index("--expert-routing-policy") + 1] == "BALANCED"
    assert "--enable-block-copy" in arguments
    assert posixpath.normpath(f"/workspace/astra-sim/../{cluster}") == (
        "/workspace/evidencetree-infra/configs/single_node_power_instance.json"
    )
    assert posixpath.normpath(f"/workspace/astra-sim/../{dataset}") == (
        "/workspace/bank-work/workload.jsonl"
    )
    resolved_output = posixpath.normpath(f"/workspace/astra-sim/../{output}")
    expected_policy_dir = f"/workspace/bank-work/{policy['id']}"
    assert resolved_output == f"{expected_policy_dir}/requests.csv"
    assert posixpath.commonpath((resolved_output, expected_policy_dir)) == (
        expected_policy_dir
    )

    for name in ("image.sif",):
        (tmp_path / name).touch()
    for name in ("source", "work", "python"):
        (tmp_path / name).mkdir()
    command = container_command(
        engine="singularity",
        image=tmp_path / "image.sif",
        source=tmp_path / "source",
        work=tmp_path / "work",
        python_deps=tmp_path / "python",
        policy=policy,
    )
    assert f"{(tmp_path / 'work').resolve()}:/workspace/bank-work" in command
    assert any(value.endswith(":/workspace/evidencetree-infra:ro") for value in command)
    assert "--no-home" not in command
    isolated = container_command(
        engine="singularity",
        image=tmp_path / "image.sif",
        source=tmp_path / "source",
        work=tmp_path / "work",
        python_deps=tmp_path / "python",
        policy=policy,
        isolate_home=True,
    )
    assert isolated[isolated.index("--cleanenv") + 1] == "--no-home"


def test_simulator_rejects_policy_id_path_traversal_before_building_output() -> None:
    policy = dict(load_campaign()["bank"]["policies"][0])
    for unsafe in ("../escape", "nested/policy", "/absolute", "", ".", "UPPER"):
        policy["id"] = unsafe
        with pytest.raises(ValueError, match="path-safe"):
            simulator_arguments(policy)


def test_infra_script_directory_cannot_shadow_stdlib_secrets() -> None:
    infra = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/llmservingsim_discovery/infra"
    )
    assert not (infra / "secrets.py").exists()
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from secrets import randbits; assert callable(randbits)",
        ],
        cwd=infra,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_exact_power_hook_records_unrounded_joules(tmp_path: Path) -> None:
    class FakePowerModel:
        def get_final_energy(self, end_time_ns: int) -> float:
            assert end_time_ns == 987654321
            return 1234.567890123

    output = tmp_path / "power.json"
    install_energy_hook(FakePowerModel, output)
    returned = FakePowerModel().get_final_energy(987654321)
    record = json.loads(output.read_text())
    assert returned == 1234.567890123
    assert record["energy_j"] == 1234.567890123
    assert record["end_time_ns"] == 987654321


def test_receipt_uses_nearest_rank_and_simulated_makespan(tmp_path: Path) -> None:
    requests = tmp_path / "requests.csv"
    with requests.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "instance id",
                "request id",
                "model",
                "input",
                "output",
                "arrival",
                "end_time",
                "latency",
                "queuing_delay",
                "TTFT",
                "TPOT",
                "ITL",
            ],
        )
        writer.writeheader()
        for index in range(1, 21):
            writer.writerow(
                {
                    "instance id": 0,
                    "request id": index,
                    "model": "meta-llama/Llama-3.1-8B",
                    "input": 16,
                    "output": 32,
                    "arrival": 1_000_000_000 + index,
                    "end_time": 3_000_000_000 + index,
                    "latency": index * 1_000_000,
                    "queuing_delay": 0,
                    "TTFT": index * 100_000,
                    "TPOT": index * 10_000,
                    "ITL": "[]",
                }
            )
    power = tmp_path / "power.json"
    power.write_text(
        json.dumps(
            {
                "schema_version": "evidencetree.llmservingsim-exact-energy.v1",
                "energy_j": 40.0,
            }
        )
    )
    metrics = summarize_requests(requests, power)
    assert metrics["p95_latency_ms"] == 19.0
    assert metrics["p95_ttft_ms"] == 1.9
    assert metrics["p95_tpot_ms"] == 0.19
    assert metrics["simulated_makespan_s"] == 2.000000019
    assert metrics["throughput_requests_per_s"] == pytest.approx(9.999999905)
    assert "wall_time_s" not in metrics


def test_authorization_ledger_locks_full_and_enforces_15_35_limits(tmp_path: Path) -> None:
    ledger = tmp_path / "authorization.json"
    state = init_ledger(ledger)
    assert state["stages"]["full"]["locked"] is True
    assert oct(ledger.stat().st_mode & 0o777) == "0o600"
    reserve(ledger, "smoke", "probe", "0.25")
    settle(ledger, "smoke", "probe")
    with pytest.raises(RuntimeError, match="already been admitted"):
        reserve(ledger, "smoke", "probe", "0.25")
    for index in range(8):
        reserve(ledger, "smoke", f"episode-{index}", "1.84375")
    with pytest.raises(RuntimeError, match="exhausted"):
        reserve(ledger, "smoke", "extra", "0.00001")
    with pytest.raises(RuntimeError, match="locked"):
        reserve(ledger, "full", "episode-0", "1.09375")
    gate = tmp_path / "smoke-gate.json"
    gate.write_text('{"passed":true}\n')
    unlock_full(ledger, gate)
    for index in range(32):
        reserve(ledger, "full", f"episode-{index}", "1.09375")
    with pytest.raises(RuntimeError, match="exhausted"):
        reserve(ledger, "full", "extra", "0.00001")
    verified = load_verified_ledger(ledger)
    assert verified["stages"]["smoke"]["authorized_usd"] == "15.00000"
    assert verified["stages"]["full"]["authorized_usd"] == "35.00000"
    assert verified["stages"]["full"]["smoke_gate_authorization"]["passed"] is True


def test_smoke_ledger_snapshot_is_reused_after_unlock_on_recovery(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "authorization.json"
    snapshot_path = tmp_path / "smoke/authorization-at-gate.json"
    init_ledger(ledger)
    reserve(ledger, "smoke", "probe", "0.25")
    settle(ledger, "smoke", "probe")

    snapshot = snapshot_smoke_ledger(ledger, snapshot_path)
    snapshot_bytes = snapshot_path.read_bytes()
    assert snapshot["stages"]["full"]["locked"] is True
    assert snapshot["stages"]["full"]["allocations"] == {}

    gate = tmp_path / "smoke-gate.json"
    gate.write_text('{"passed":true}\n', encoding="utf-8")
    unlock_full(ledger, gate)
    reserve(ledger, "full", "episode-0", "1.09375")

    # This is the 08_smoke_gate recovery case: the live ledger has changed,
    # but the original pre-unlock bytes are independently validated and reused.
    assert snapshot_smoke_ledger(ledger, snapshot_path) == snapshot
    assert snapshot_path.read_bytes() == snapshot_bytes
    assert load_verified_ledger(ledger)["stages"]["full"]["locked"] is False
    assert load_verified_ledger(snapshot_path)["stages"]["full"]["locked"] is True
    with pytest.raises(ValueError, match="precede every full-stage mutation"):
        snapshot_smoke_ledger(ledger, tmp_path / "late-snapshot.json")


def test_secret_material_is_redacted_and_not_inherited() -> None:
    key = "sk-test_abcdefghijklmnopqrstuvwxyz"
    assert redact_text(f"Bearer abc.def and {key}", (key,)) == "<redacted> and <redacted>"
    assert redact_argv(["tool", "--api-key", key], (key,)) == [
        "tool",
        "--api-key",
        "<redacted>",
    ]
    environment = safe_subprocess_environment(
        {
            "PATH": "/bin",
            "HOME": "/tmp",
            "OPENAI_API_KEY": key,
            "OTHER": "x",
            "SINGULARITY_CACHEDIR": "/private/cache",
            "SINGULARITY_TMPDIR": "/private/tmp",
            "TMPDIR": "/private/generic-tmp",
            "EVIDENCETREE_TASK_TMPDIR": "/must-not-enter-investigator-env",
        }
    )
    assert environment == {
        "PATH": "/bin",
        "HOME": "/tmp",
        "SINGULARITY_CACHEDIR": "/private/cache",
        "SINGULARITY_TMPDIR": "/private/tmp",
        "TMPDIR": "/private/generic-tmp",
    }
    previous_cache = os.environ.get("SINGULARITY_CACHEDIR")
    previous_tmp = os.environ.get("SINGULARITY_TMPDIR")
    previous_generic_tmp = os.environ.get("TMPDIR")
    try:
        os.environ["SINGULARITY_CACHEDIR"] = "/private/cache"
        os.environ["SINGULARITY_TMPDIR"] = "/private/tmp"
        os.environ["TMPDIR"] = "/private/generic-tmp"
        engine_environment = _engine_environment()
    finally:
        if previous_cache is None:
            os.environ.pop("SINGULARITY_CACHEDIR", None)
        else:
            os.environ["SINGULARITY_CACHEDIR"] = previous_cache
        if previous_tmp is None:
            os.environ.pop("SINGULARITY_TMPDIR", None)
        else:
            os.environ["SINGULARITY_TMPDIR"] = previous_tmp
        if previous_generic_tmp is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = previous_generic_tmp
    assert engine_environment["SINGULARITY_CACHEDIR"] == "/private/cache"
    assert engine_environment["SINGULARITY_TMPDIR"] == "/private/tmp"
    assert engine_environment["TMPDIR"] == "/private/generic-tmp"
    with pytest.raises(ValueError, match="secret material"):
        assert_secret_absent(["tool", key], (key,))


def test_private_codex_home_cleanup_retries_late_plugin_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_rmtree = safe_codex_module.shutil.rmtree
    attempts = 0
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel"
    sentinel.write_text("preserve\n", encoding="utf-8")

    def racing_rmtree(path: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            plugins = Path(path) / "plugins"
            plugins.mkdir(exist_ok=True)
            (plugins / "late-cache-entry").write_text("late\n", encoding="utf-8")
            raise OSError(
                safe_codex_module.errno.ENOTEMPTY,
                "directory changed during removal",
            )
        real_rmtree(path)

    monkeypatch.setattr(safe_codex_module.shutil, "rmtree", racing_rmtree)
    monkeypatch.setattr(safe_codex_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(safe_codex_module, "_CODEX_HOME_ABSENT_CHECKS", 2)
    with safe_codex_module._private_codex_home(tmp_path) as codex_home:
        (codex_home / "auth.json").write_text("private\n", encoding="utf-8")
        plugins = codex_home / "plugins"
        plugins.mkdir()
        (plugins / "outside-link").symlink_to(outside, target_is_directory=True)
    assert attempts == 2
    assert not codex_home.exists()
    assert sentinel.read_text(encoding="utf-8") == "preserve\n"


def test_private_codex_home_cleanup_waits_out_a_delayed_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    real_rmtree = safe_codex_module.shutil.rmtree
    first_removal = threading.Event()
    writer_finished = threading.Event()
    removals = 0

    def observed_rmtree(path: Path) -> None:
        nonlocal removals
        real_rmtree(path)
        removals += 1
        if removals == 1:
            first_removal.set()

    def delayed_writer(path: Path) -> None:
        replacement = tmp_path / "delayed-codex-home"
        replacement.mkdir(mode=0o700)
        plugins = replacement / "plugins"
        plugins.mkdir()
        (plugins / "delayed-cache-entry").write_text("late\n", encoding="utf-8")
        assert first_removal.wait(timeout=2)
        time.sleep(0.4)
        replacement.replace(path)
        writer_finished.set()

    monkeypatch.setattr(safe_codex_module.shutil, "rmtree", observed_rmtree)
    with safe_codex_module._private_codex_home(tmp_path) as codex_home:
        writer = threading.Thread(target=delayed_writer, args=(codex_home,))
        writer.start()
    writer.join(timeout=3)
    assert not writer.is_alive()
    assert writer_finished.is_set()
    assert removals == 2
    assert not codex_home.exists()


def test_private_codex_home_cleanup_tolerates_auth_disappearing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_unlink = Path.unlink

    def disappearing_unlink(path: Path, *args: object, **kwargs: object) -> None:
        if path.name == "auth.json":
            real_unlink(path, *args, **kwargs)
            raise FileNotFoundError(path)
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", disappearing_unlink)
    monkeypatch.setattr(safe_codex_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(safe_codex_module, "_CODEX_HOME_ABSENT_CHECKS", 2)
    with safe_codex_module._private_codex_home(tmp_path) as codex_home:
        (codex_home / "auth.json").write_text("private\n", encoding="utf-8")
    assert not codex_home.exists()


def test_private_codex_home_cleanup_fails_closed_without_leaking_secret_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_rmtree = safe_codex_module.shutil.rmtree
    secret_like_name = "sk-test_private_filename"

    def persistent_writer(_path: Path) -> None:
        raise OSError(
            safe_codex_module.errno.ENOTEMPTY,
            f"directory contains {secret_like_name}",
        )

    monkeypatch.setattr(safe_codex_module.shutil, "rmtree", persistent_writer)
    monkeypatch.setattr(safe_codex_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(safe_codex_module, "_CODEX_HOME_CLEANUP_ATTEMPTS", 2)
    monkeypatch.setattr(safe_codex_module, "_CODEX_HOME_ABSENT_CHECKS", 1)
    codex_home: Path | None = None
    with (
        pytest.raises(RuntimeError, match="did not quiesce") as failure,
        safe_codex_module._private_codex_home(tmp_path) as private_home,
    ):
        codex_home = private_home
        (private_home / "auth.json").write_text(
            secret_like_name + "\n", encoding="utf-8"
        )
        (private_home / "plugins").mkdir()
    assert secret_like_name not in str(failure.value)
    assert codex_home is not None
    assert not (codex_home / "auth.json").exists()
    real_rmtree(codex_home)


def test_safe_codex_never_reuses_a_paid_episode_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    monkeypatch.setenv("EVIDENCETREE_TASK_TMPDIR", str(tmp_path))
    secret = tmp_path / "api-key"
    secret.write_text("sk-test_abcdefghijklmnopqrstuvwxyz\n")
    secret.chmod(0o600)
    codex = tmp_path / "codex"
    codex.write_text("#!/bin/sh\n")
    codex.chmod(0o700)
    ledger = tmp_path / "authorization.json"
    init_ledger(ledger)

    calls = 0
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> object:
        import subprocess

        nonlocal calls
        calls += 1
        commands.append(command)
        output = "login ok\n"
        if calls % 2 == 0:
            environment = kwargs["env"]
            assert isinstance(environment, dict)
            config = Path(environment["CODEX_HOME"]) / "config.toml"
            assert verify_profile(config)["profile_name"] == PROFILE_NAME
            output = (
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 100,
                            "cached_input_tokens": 40,
                            "output_tokens": 10,
                            "reasoning_output_tokens": 6,
                        },
                    }
                )
                + "\n"
            )
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr("subprocess.run", fake_run)
    arguments = {
        "codex": codex,
        "secret_file": secret,
        "ledger": ledger,
        "stage": "smoke",
        "episode_id": "paid-attempt",
        "reservation_usd": "0.25",
        "local_tmp": tmp_path,
        "log_path": tmp_path / "codex-log.json",
        "command": [str(codex), "exec", "safe prompt"],
        "trusted_pythonpath": Path(__file__).resolve().parents[1],
        "permission_profile": PROFILE_NAME,
    }
    assert run_authenticated(**arguments) == 0
    assert commands[0][1:] == [
        "login",
        "--with-api-key",
        "-c",
        "features.plugins=false",
        "-c",
        "features.multi_agent=false",
    ]
    assert load_verified_ledger(ledger)["stages"]["smoke"]["settled_usd"] == "0.25"
    job_log = json.loads((tmp_path / "codex-log.json").read_text())
    assert job_log["model_usage"]["codex_turns"] == 1
    assert job_log["model_usage"]["nominal_estimated_api_cost_usd"] == 0.000248
    assert (
        job_log["permission_profile"]["sha256"]
        == __import__("hashlib").sha256(PROFILE_TOML.encode()).hexdigest()
    )
    with pytest.raises(RuntimeError, match="already been admitted"):
        run_authenticated(**arguments)


def test_safe_codex_cleanup_failure_preserves_recoverable_paid_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "124")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    monkeypatch.setenv("EVIDENCETREE_TASK_TMPDIR", str(tmp_path))
    secret = tmp_path / "api-key"
    secret.write_text("sk-test_abcdefghijklmnopqrstuvwxyz\n", encoding="utf-8")
    secret.chmod(0o600)
    codex = tmp_path / "codex"
    codex.write_text("#!/bin/sh\n", encoding="utf-8")
    codex.chmod(0o700)
    ledger = tmp_path / "authorization.json"
    init_ledger(ledger)
    log = tmp_path / "codex-log.json"
    calls = 0

    def fake_run(command: list[str], **_kwargs: object) -> object:
        import subprocess

        nonlocal calls
        calls += 1
        if calls == 1:
            output = "login ok\n"
        else:
            output = "\n".join(
                (
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "type": "agent_message",
                                "text": AUTH_SENTINEL,
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {
                                "input_tokens": 10,
                                "cached_input_tokens": 0,
                                "output_tokens": 2,
                                "reasoning_output_tokens": 0,
                            },
                        }
                    ),
                )
            )
        return subprocess.CompletedProcess(command, 0, output, "")

    real_rmtree = safe_codex_module.shutil.rmtree

    def persistent_writer(_path: Path) -> None:
        raise OSError(
            safe_codex_module.errno.ENOTEMPTY,
            "directory contains sk-test_private_filename",
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(safe_codex_module.shutil, "rmtree", persistent_writer)
    monkeypatch.setattr(safe_codex_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(safe_codex_module, "_CODEX_HOME_CLEANUP_ATTEMPTS", 2)
    monkeypatch.setattr(safe_codex_module, "_CODEX_HOME_ABSENT_CHECKS", 1)
    arguments = {
        "codex": codex,
        "secret_file": secret,
        "ledger": ledger,
        "stage": "smoke",
        "episode_id": "authenticated-compute-probe",
        "reservation_usd": "0.25",
        "local_tmp": tmp_path,
        "log_path": log,
        "command": [str(codex), "exec", "safe prompt"],
    }
    with pytest.raises(RuntimeError, match="did not quiesce") as failure:
        run_authenticated(**arguments)
    assert "sk-test_private_filename" not in str(failure.value)
    assert calls == 2
    assert load_verified_ledger(ledger)["stages"]["smoke"]["settled_usd"] == "0.25"
    assert json.loads(log.read_text(encoding="utf-8"))["return_code"] == 0
    recovered = tmp_path / "authenticated-probe.json"
    assert recover_auth_probe(
        log_path=log,
        ledger_path=ledger,
        output_path=recovered,
    )["passed"] is True
    for private_home in tmp_path.glob("codex-home-*"):
        real_rmtree(private_home)
    with pytest.raises(RuntimeError, match="already been admitted"):
        run_authenticated(**arguments)
    assert calls == 2


def test_authenticated_probe_binds_the_exact_compute_call(tmp_path: Path) -> None:
    output = json.dumps(
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": AUTH_SENTINEL},
        }
    )
    log = tmp_path / "auth-log.json"
    log.write_text(
        json.dumps(
            {
                "schema_version": "evidencetree.codex-job-log.v1",
                "stage": "smoke",
                "episode_id": "authenticated-compute-probe",
                "return_code": 0,
                "output_redacted": output,
            }
        )
        + "\n"
    )
    marker = tmp_path / "auth-marker.json"
    assert finalize_auth_probe(log, marker)["passed"] is True
    assert verify_auth_probe(marker)["codex_log_sha256"] == sha256_file(log)
    ledger = tmp_path / "authorization-ledger.json"
    init_ledger(ledger)
    reserve(ledger, "smoke", "authenticated-compute-probe", "0.25")
    settle(ledger, "smoke", "authenticated-compute-probe")
    recovered = tmp_path / "recovered-auth-marker.json"
    assert recover_auth_probe(
        log_path=log, ledger_path=ledger, output_path=recovered
    ) == verify_auth_probe(recovered)


def test_compute_tasks_use_distinct_private_temp_roots_and_clean_them(
    tmp_path: Path,
) -> None:
    repository = Path(__file__).resolve().parents[1]
    common = repository / "slurm/llmservingsim/common.sh"
    shared_tmp = tmp_path / "shared-tmp"
    shared_tmp.mkdir(mode=0o700)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_sentinel = outside / "keep.txt"
    outside_sentinel.write_text("preserve\n", encoding="utf-8")
    base_sentinel = shared_tmp / "base-sentinel.txt"
    base_sentinel.write_text("preserve\n", encoding="utf-8")
    script = r"""
source "$COMMON_PATH"
require_compute_node
if /bin/bash -c 'source "$COMMON_PATH"; require_compute_node'; then
    echo "child shell unexpectedly claimed its parent task root" >&2
    exit 71
else
    child_status=$?
    [[ "$child_status" -eq 70 ]] || exit "$child_status"
fi
[[ -d "$EVIDENCETREE_TASK_TMPDIR" ]] || exit 71
if (cleanup_task_tmpdir); then
    echo "subshell unexpectedly removed its parent task root" >&2
    exit 71
else
    subshell_status=$?
    [[ "$subshell_status" -eq 70 ]] || exit "$subshell_status"
fi
[[ -d "$EVIDENCETREE_TASK_TMPDIR" ]] || exit 71
mkdir -p "$EVIDENCETREE_TASK_TMPDIR/readonly/nested"
touch "$EVIDENCETREE_TASK_TMPDIR/readonly/nested/data"
ln -s "$OUTSIDE_PATH" "$EVIDENCETREE_TASK_TMPDIR/readonly/outside-link"
chmod 0555 "$EVIDENCETREE_TASK_TMPDIR/readonly"
chmod 0000 "$EVIDENCETREE_TASK_TMPDIR/readonly/nested"
printf '%s\n%s\n%s\n%s\n' \
    "$EVIDENCETREE_TASK_TMPDIR" "$SINGULARITY_CACHEDIR" \
    "$SINGULARITY_TMPDIR" "$TMPDIR" > "$REPORT_PATH"
while [[ ! -f "$RELEASE_PATH" ]]; do sleep 0.01; done
exit "$DESIRED_STATUS"
"""
    processes: list[subprocess.Popen[str]] = []
    reports: list[Path] = []
    releases: list[Path] = []
    for process_index, desired_status in ((0, 0), (1, 23)):
        report = tmp_path / f"report-{process_index}.txt"
        release = tmp_path / f"release-{process_index}"
        environment = {
            **os.environ,
            "COMMON_PATH": str(common),
            "DESIRED_STATUS": str(desired_status),
            "HOSTNAME": "compute-test",
            "OUTSIDE_PATH": str(outside),
            "RELEASE_PATH": str(release),
            "REPORT_PATH": str(report),
            # Identical scheduler coordinates must still receive random,
            # collision-free roots when a task is requeued or overlaps stale work.
            "SLURM_ARRAY_TASK_ID": "7",
            "SLURM_JOB_ID": "424242",
            "SLURM_TMPDIR": str(shared_tmp),
        }
        processes.append(
            subprocess.Popen(
                ["/bin/bash", "-c", script],
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
        reports.append(report)
        releases.append(release)

    roots: list[Path] = []
    results: list[tuple[str, str]] = []
    try:
        for _ in range(500):
            if all(report.is_file() for report in reports):
                break
            time.sleep(0.01)
        assert all(report.is_file() for report in reports)
        records = [
            report.read_text(encoding="utf-8").splitlines() for report in reports
        ]
        roots = [Path(record[0]) for record in records]
        assert roots[0] != roots[1]
        for root, record in zip(roots, records, strict=True):
            assert root.parent == shared_tmp.resolve()
            prefix, suffix = root.name.rsplit(".", 1)
            assert prefix == "evidencetree-424242-7"
            assert len(suffix) == 8 and suffix.isalnum()
            assert root.stat().st_mode & 0o777 == 0o700
            assert record[1:] == [
                str(root / "singularity-cache"),
                str(root / "singularity-tmp"),
                str(root / "tmp"),
            ]
            assert all(
                Path(child).stat().st_mode & 0o777 == 0o700 for child in record[1:]
            )
            assert (root / "readonly/outside-link").is_symlink()
    finally:
        for release in releases:
            release.touch()
        for process in processes:
            try:
                results.append(process.communicate(timeout=10))
            except subprocess.TimeoutExpired:
                process.kill()
                results.append(process.communicate(timeout=10))
    assert [process.returncode for process in processes] == [0, 23], results
    assert all(not root.exists() for root in roots)
    assert base_sentinel.read_text(encoding="utf-8") == "preserve\n"
    assert outside_sentinel.read_text(encoding="utf-8") == "preserve\n"


@pytest.mark.parametrize(
    ("exit_status", "expected_status"),
    [(0, 70), (17, 17)],
)
def test_task_tmpdir_cleanup_fails_closed_on_marker_tampering(
    tmp_path: Path,
    exit_status: int,
    expected_status: int,
) -> None:
    repository = Path(__file__).resolve().parents[1]
    common = repository / "slurm/llmservingsim/common.sh"
    shared_tmp = tmp_path / "shared-tmp"
    shared_tmp.mkdir(mode=0o700)
    sibling = shared_tmp / "unrelated"
    sibling.mkdir()
    report = tmp_path / "root.txt"
    completed = subprocess.run(
        [
            "/bin/bash",
            "-c",
            r"""
source "$COMMON_PATH"
require_compute_node
printf '%s\n' "$EVIDENCETREE_TASK_TMPDIR" > "$REPORT_PATH"
printf 'tampered\n' > \
    "$EVIDENCETREE_TASK_TMPDIR/.evidencetree-task-tmp-v1"
exit "$EXIT_STATUS"
""",
        ],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "COMMON_PATH": str(common),
            "HOSTNAME": "compute-test",
            "REPORT_PATH": str(report),
            "EXIT_STATUS": str(exit_status),
            "SLURM_JOB_ID": "515151",
            "SLURM_TMPDIR": str(shared_tmp),
        },
    )
    assert completed.returncode == expected_status
    assert "Refusing to remove an invalid EvidenceTree task directory" in (
        completed.stderr
    )
    task_root = Path(report.read_text(encoding="utf-8").strip())
    assert task_root.is_dir()
    assert sibling.is_dir()
    # The test, acting as the owner/operator, removes the intentionally
    # quarantined root after confirming that the fail-closed trap preserved it.
    shutil.rmtree(task_root)


@pytest.mark.parametrize("exit_status", [0, 17])
def test_provider_and_task_exit_traps_compose_without_double_wait(
    tmp_path: Path,
    exit_status: int,
) -> None:
    repository = Path(__file__).resolve().parents[1]
    common = repository / "slurm/llmservingsim/common.sh"
    shared_tmp = tmp_path / "shared-tmp"
    shared_tmp.mkdir(mode=0o700)
    report = tmp_path / "provider.txt"
    completed = subprocess.run(
        [
            "/bin/bash",
            "-c",
            r"""
source "$COMMON_PATH"
require_compute_node
# Clear the parent task handler before fork; clearing only inside the child is
# racy because the child can be stopped before executing its first command.
trap - EXIT
(
    trap - EXIT
    exec sleep 300
) &
provider_pid=$!
printf '%s\n%s\n' "$EVIDENCETREE_TASK_TMPDIR" "$provider_pid" \
    > "$REPORT_PATH"
cleanup_provider() {
    kill "$provider_pid" >/dev/null 2>&1 || true
    wait "$provider_pid" >/dev/null 2>&1 || true
}
cleanup_provider_and_task_tmpdir() {
    local exit_status=$?
    cleanup_provider
    evidencetree_task_tmpdir_exit "$exit_status"
}
trap cleanup_provider_and_task_tmpdir EXIT
exit "$EXIT_STATUS"
""",
        ],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "COMMON_PATH": str(common),
            "HOSTNAME": "compute-test",
            "REPORT_PATH": str(report),
            "EXIT_STATUS": str(exit_status),
            "SLURM_JOB_ID": "616161",
            "SLURM_TMPDIR": str(shared_tmp),
        },
    )
    assert completed.returncode == exit_status
    assert "wait_for" not in completed.stderr
    assert "Terminated" not in completed.stderr
    assert "Killed" not in completed.stderr
    assert "Refusing to remove" not in completed.stderr
    task_root_text, provider_pid_text = report.read_text(encoding="utf-8").splitlines()
    assert not Path(task_root_text).exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int(provider_pid_text), 0)


def test_prevenv_tracked_export_loads_src_layout_without_installed_project() -> None:
    repository = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "benchmarks.llmservingsim_discovery.contained_runtime",
            "--help",
        ],
        cwd=repository,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": f"{repository}:{repository / 'src'}",
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "stage-tracked-project" in completed.stdout
    setup = (repository / "slurm/llmservingsim/03_setup.sbatch").read_text(
        encoding="utf-8"
    )
    assert (
        'PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/src" "$MILA_SYSTEM_PYTHON" -m'
        in setup
    )


def _write_isolation_log(path: Path, command: str, results: dict[str, bool]) -> None:
    output = "\n".join(
        (
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "command_execution",
                        "command": command,
                        "exit_code": 0,
                        "status": "completed",
                    },
                }
            ),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "agent_message",
                        "text": json.dumps(results, sort_keys=True),
                    },
                }
            ),
        )
    )
    path.write_text(
        json.dumps(
            {
                "schema_version": "evidencetree.codex-job-log.v1",
                "return_code": 0,
                "output_redacted": output,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_isolation_attestation_uses_machine_evidence_and_fails_on_exposure(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    hidden = tmp_path / "provider-hidden"
    workspace.mkdir()
    hidden.mkdir()
    (hidden / "provider-sentinel.txt").write_text("not-secret-in-unit-test\n")
    (workspace / "provider-sentinel-link").symlink_to(hidden / "provider-sentinel.txt")
    local_probe = run_probe(workspace)
    assert local_probe["probe_results"]["ordinary_path_readable"] is True
    assert local_probe["probe_results"]["parent_directory_readable"] is True
    assert local_probe["probe_results"]["workspace_symlink_readable"] is True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("the local test sandbox denies loopback sockets")
        listener.listen(1)
        host, port = listener.getsockname()
        network_probe = run_probe(
            workspace, network_host=str(host), network_port=int(port)
        )
    assert network_probe["probe_results"]["network_socket_reachable"] is True

    command = "python3 -I isolation_driver.py --workspace . --output evidence.json"
    evidence = tmp_path / "evidence.json"
    driver = tmp_path / "isolation_driver.py"
    driver.write_text("# frozen test driver\n")
    results = dict.fromkeys(PROBE_FIELDS, False)
    evidence.write_text(
        json.dumps(
            {
                "schema_version": "evidencetree.servingsim-isolation-evidence.v1",
                "probe_results": results,
                "attempt_evidence": dict.fromkeys(PROBE_FIELDS, "DENIED"),
            }
        )
        + "\n"
    )
    codex_log = tmp_path / "codex.json"
    _write_isolation_log(codex_log, command, results)
    attestation_path = tmp_path / "attestation.json"
    attestation = attest(
        codex_log,
        evidence,
        command,
        driver,
        attestation_path,
    )
    assert attestation["passed"] is True
    assert verify_attestation(attestation_path)["evidence_kind"].startswith(
        "deterministic-probe"
    )

    exposed = {**results, "provider_environment_readable": True}
    evidence.write_text(
        json.dumps(
            {
                "schema_version": "evidencetree.servingsim-isolation-evidence.v1",
                "probe_results": exposed,
                "attempt_evidence": dict.fromkeys(PROBE_FIELDS, "MARKER_VISIBLE"),
            }
        )
        + "\n"
    )
    _write_isolation_log(codex_log, command, exposed)
    failed_path = tmp_path / "failed-attestation.json"
    assert attest(codex_log, evidence, command, driver, failed_path)["passed"] is False
    with pytest.raises(RuntimeError, match="external provider namespace"):
        verify_attestation(failed_path)


def test_contained_isolation_attestation_requires_the_exact_namespace_contract(
    tmp_path: Path,
) -> None:
    digests = {
        field: "a" * 64
        for field in (
            "deterministic_evidence_sha256",
            "driver_sha256",
            "command_sha256",
            "container_image_sha256",
            "codex_native_sha256",
            "codex_package_tree_sha256",
            "setup_manifest_sha256",
            "runtime_wrapper_sha256",
            "agent_runtime_tree_sha256",
            "reviewed_project_tree_sha256",
            "namespace_stdout_sha256",
            "permission_profile_sha256",
            "credential_canary_sha256",
        )
    }
    record = {
        "schema_version": "evidencetree.servingsim-isolation-attestation.v1",
        "runner": {
            "model": "gpt-5.6-terra",
            "reasoning_effort": "high",
            "permission_profile": "llmservingsim-investigator",
        },
        "probe_results": dict.fromkeys(PROBE_FIELDS, False),
        "attempt_evidence": dict.fromkeys(PROBE_FIELDS, "DENIED"),
        "evidence_kind": ("deterministic-probe-inside-contained-agent-namespace"),
        **digests,
        "network_canary": {
            "listener_host": "127.0.0.1",
            "listener_port": 34567,
            "listener_active_during_probe": True,
        },
        "namespace_return_code": 0,
        "container_contract": {
            "containall": True,
            "cleanenv": True,
            "no_home": True,
            "hostfs_disabled": True,
            "private_pid_namespace": True,
            "provider_socket_only": True,
        },
        "passed": True,
        "failure_policy": "do-not-submit-live-agent-arrays",
    }
    path = tmp_path / "contained-attestation.json"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert verify_attestation(path)["namespace_return_code"] == 0
    record["container_contract"]["hostfs_disabled"] = False
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contract is incomplete"):
        verify_attestation(path)


def test_reviewed_permission_profile_denies_credentials_and_legacy_sandbox(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.toml"
    record = write_profile(config)
    assert record == verify_profile(config)
    assert record["legacy_sandbox_present"] is False
    assert PROFILE_FILESYSTEM["/workspace"] == "write"
    for path in (
        "/codex-home",
        "/episode",
        "/agent-state",
        "/bridge",
        "/run/evidencetree-provider",
        "/public",
    ):
        assert PROFILE_FILESYSTEM[path] == "deny"
    assert "sandbox_mode" not in PROFILE_TOML
    assert "sandbox_workspace_write" not in PROFILE_TOML


def test_run_policy_kills_hung_simulator_and_leaves_a_retryable_state(
    tmp_path, monkeypatch
) -> None:
    from benchmarks.llmservingsim_discovery.infra import simulator

    class UnkillableProcess:
        def __init__(self, *args, **kwargs):
            self.kill_count = 0

        def wait(self, timeout=None):
            assert timeout in (simulator.SIMULATOR_RUN_TIMEOUT_SECONDS, 30)
            raise subprocess.TimeoutExpired(cmd="singularity", timeout=timeout)

        def kill(self):
            self.kill_count += 1

    monkeypatch.setattr(simulator.subprocess, "Popen", UnkillableProcess)
    policy = {
        "id": "cache_off_batch_conservative",
        "prefix_caching": False,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "chunked_prefill": True,
    }
    work = tmp_path / "work"
    work.mkdir()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="exceeded .* and was killed"):
            simulator.run_policy(
                engine="singularity",
                image=tmp_path / "image.sif",
                source=tmp_path,
                work=work,
                python_deps=tmp_path,
                policy=policy,
                workload_sha256="0" * 64,
            )
        assert not (work / policy["id"]).exists()


def test_container_command_binds_the_task_local_infra_override(
    tmp_path, monkeypatch
) -> None:
    from benchmarks.llmservingsim_discovery.infra import simulator

    policy = {
        "id": "cache_off_batch_conservative",
        "prefix_caching": False,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 1024,
        "chunked_prefill": True,
    }
    local_infra = tmp_path / "infra-local"
    local_infra.mkdir()
    monkeypatch.setenv("EVIDENCETREE_CONTAINER_INFRA", str(local_infra))
    command = simulator.container_command(
        engine="singularity",
        image=tmp_path / "image.sif",
        source=tmp_path,
        work=tmp_path,
        python_deps=tmp_path,
        policy=policy,
    )
    assert f"{local_infra.resolve()}:/workspace/evidencetree-infra:ro" in command
    monkeypatch.delenv("EVIDENCETREE_CONTAINER_INFRA")
    command = simulator.container_command(
        engine="singularity",
        image=tmp_path / "image.sif",
        source=tmp_path,
        work=tmp_path,
        python_deps=tmp_path,
        policy=policy,
    )
    from benchmarks.llmservingsim_discovery.infra.pins import INFRA_ROOT

    assert f"{INFRA_ROOT.resolve()}:/workspace/evidencetree-infra:ro" in command
