from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import shutil
import stat
import tarfile
from pathlib import Path
from typing import Any

import pytest

import benchmarks.llmservingsim_discovery.infra.python_asset as python_asset
from benchmarks.llmservingsim_discovery.infra.python_asset import (
    MANIFEST_NAME,
    install_python_asset,
    install_python_runtime,
    python_payload_tree_sha256,
    verify_python_asset,
    verify_python_runtime,
)
from benchmarks.llmservingsim_discovery.infra.setup import (
    _tree_digest as setup_tree_digest,
)


def _elf(*, machine: int = 62) -> bytes:
    binary = bytearray(32)
    binary[:7] = b"\x7fELF\x02\x01\x01"
    binary[18:20] = machine.to_bytes(2, "little")
    binary[-4:] = b"test"
    return bytes(binary)


def _tar_payload(
    *,
    executable: bytes | None = None,
    additions: list[tuple[tarfile.TarInfo, bytes | None]] | None = None,
) -> bytes:
    executable = executable if executable is not None else _elf()
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        # Directory records are intentionally omitted, matching the reviewed
        # install-only archive.  The installer must construct every directory
        # implicitly without tar.extract().
        python = tarfile.TarInfo("python/bin/python3.10")
        python.size = len(executable)
        python.mode = 0o755
        archive.addfile(python, io.BytesIO(executable))

        alias = tarfile.TarInfo("python/bin/python3")
        alias.type = tarfile.SYMTYPE
        alias.linkname = "python3.10"
        alias.mode = 0o777
        archive.addfile(alias)

        marker_payload = b"self-contained standard library\n"
        marker = tarfile.TarInfo("python/lib/python3.10/marker.py")
        marker.size = len(marker_payload)
        marker.mode = 0o644
        archive.addfile(marker, io.BytesIO(marker_payload))

        bundled_payload = b"bundled dependency\n"
        bundled = tarfile.TarInfo("python/lib/python3.10/site-packages/bundled.py")
        bundled.size = len(bundled_payload)
        bundled.mode = 0o644
        archive.addfile(bundled, io.BytesIO(bundled_payload))

        for member, payload in additions or []:
            archive.addfile(member, io.BytesIO(payload) if payload is not None else None)
    return archive_bytes.getvalue()


def _payload_digest(tmp_path: Path, *, executable: bytes | None = None) -> str:
    reference = tmp_path / "reference"
    (reference / "bin").mkdir(parents=True)
    (reference / "lib/python3.10").mkdir(parents=True)
    python = reference / "bin/python3.10"
    python.write_bytes(executable if executable is not None else _elf())
    python.chmod(0o700)
    (reference / "bin/python3").symlink_to("python3.10")
    marker = reference / "lib/python3.10/marker.py"
    marker.write_bytes(b"self-contained standard library\n")
    marker.chmod(0o600)
    bundled = reference / "lib/python3.10/site-packages/bundled.py"
    bundled.parent.mkdir()
    bundled.write_bytes(b"bundled dependency\n")
    bundled.chmod(0o600)
    return setup_tree_digest(reference)


def _pins(
    tmp_path: Path, payload: bytes, *, executable: bytes | None = None
) -> dict[str, Any]:
    return {
        "python": {
            "asset": {
                "version": "3.10.18+20250814",
                "version_output": "Python 3.10.18",
                "url": "https://example.invalid/python-install_only_stripped.tar.gz",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
                "archive_root": "python",
                "tree_sha256": _payload_digest(tmp_path, executable=executable),
                "python_relative_path": "bin/python3.10",
            }
        }
    }


def _patch_platform_and_download(
    monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> list[str]:
    downloads: list[str] = []

    def fake_download(url: str, destination: Path) -> None:
        downloads.append(url)
        destination.write_bytes(payload)

    monkeypatch.setattr(python_asset.platform, "system", lambda: "Linux")
    monkeypatch.setattr(python_asset.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(python_asset, "_download", fake_download)
    return downloads


def _pin_archive(pins: dict[str, Any], payload: bytes) -> dict[str, Any]:
    changed = copy.deepcopy(pins)
    changed["python"]["asset"]["sha256"] = hashlib.sha256(payload).hexdigest()
    changed["python"]["asset"]["size_bytes"] = len(payload)
    return changed


def _full_runtime_pins(
    tmp_path: Path, payload: bytes, pins: dict[str, Any]
) -> dict[str, Any]:
    changed = copy.deepcopy(pins)
    python = changed["python"]
    asset = python["asset"]
    python["implementation"] = "cpython"
    python["version"] = asset.pop("version")
    python["version_output"] = asset.pop("version_output")
    python["distribution"] = "astral-sh/python-build-standalone"
    python["distribution_release"] = "20250814"
    python["openssl_version"] = "OpenSSL test"
    python["sqlite_version"] = "3.test"
    asset["target"] = "x86_64-unknown-linux-gnu"
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        members = archive.getmembers()
    asset["archive_member_count"] = len(members)
    asset["archive_regular_file_count"] = sum(member.isfile() for member in members)
    asset["archive_symlink_count"] = sum(member.issym() for member in members)
    asset["site_packages_relative_path"] = "lib/python3.10/site-packages"

    reference = tmp_path / "core-reference"
    (reference / "bin").mkdir(parents=True)
    (reference / "lib/python3.10/site-packages").mkdir(parents=True)
    executable = reference / "bin/python3.10"
    executable.write_bytes(_elf())
    executable.chmod(0o700)
    (reference / "bin/python3").symlink_to("python3.10")
    marker = reference / "lib/python3.10/marker.py"
    marker.write_bytes(b"self-contained standard library\n")
    marker.chmod(0o600)
    site_packages = reference / "lib/python3.10/site-packages"
    bundled = site_packages / "bundled.py"
    bundled.write_bytes(b"bundled dependency\n")
    bundled.chmod(0o600)
    asset["site_packages_tree_sha256"] = setup_tree_digest(site_packages)
    shutil.rmtree(site_packages)
    asset["core_tree_sha256"] = setup_tree_digest(reference)
    asset["python_sha256"] = hashlib.sha256(_elf()).hexdigest()
    asset["python_size_bytes"] = len(_elf())
    return changed


def test_python_asset_installs_atomically_with_exact_manifest_and_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _tar_payload()
    pins = _pins(tmp_path, payload)
    downloads = _patch_platform_and_download(monkeypatch, payload)
    root = tmp_path / "portable-python"

    executable = install_python_asset(root, pins=pins)

    assert executable == root / "bin/python3.10"
    assert verify_python_asset(root, pins=pins) == executable
    assert install_python_asset(root, pins=pins) == executable
    assert downloads == [pins["python"]["asset"]["url"]]
    assert os.readlink(root / "bin/python3") == "python3.10"
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "bin").stat().st_mode) == 0o700
    assert stat.S_IMODE(executable.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "lib/python3.10/marker.py").stat().st_mode) == 0o600
    assert stat.S_IMODE((root / MANIFEST_NAME).stat().st_mode) == 0o600
    assert python_payload_tree_sha256(root) == pins["python"]["asset"]["tree_sha256"]
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest == {
        "schema_version": "evidencetree.python-build-standalone-asset.v1",
        "version": "3.10.18+20250814",
        "version_output": "Python 3.10.18",
        "url": "https://example.invalid/python-install_only_stripped.tar.gz",
        "archive_sha256": pins["python"]["asset"]["sha256"],
        "archive_size_bytes": len(payload),
        "archive_root": "python",
        "tree_sha256": pins["python"]["asset"]["tree_sha256"],
        "python_relative_path": "bin/python3.10",
    }
    assert not list(tmp_path.glob(".portable-python.incoming-*"))


@pytest.mark.parametrize(
    "member",
    [
        tarfile.TarInfo("python/../outside"),
        tarfile.TarInfo("/python/outside"),
        tarfile.TarInfo("other/outside"),
        tarfile.TarInfo("python\\outside"),
    ],
    ids=["traversal", "absolute", "wrong-root", "backslash"],
)
def test_python_asset_rejects_unsafe_member_paths_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, member: tarfile.TarInfo
) -> None:
    base = _tar_payload()
    pins = _pins(tmp_path, base)
    member.size = 1
    payload = _tar_payload(additions=[(member, b"x")])
    pins = _pin_archive(pins, payload)
    _patch_platform_and_download(monkeypatch, payload)
    destination = tmp_path / "portable-python"

    with pytest.raises(ValueError, match="archive"):
        install_python_asset(destination, pins=pins)

    assert not destination.exists()
    assert not (tmp_path / "outside").exists()
    assert not list(tmp_path.glob(".portable-python.incoming-*"))


@pytest.mark.parametrize("target", ["/outside", "../../../outside", "..\\outside"])
def test_python_asset_rejects_absolute_or_escaping_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    base = _tar_payload()
    pins = _pins(tmp_path, base)
    link = tarfile.TarInfo("python/lib/unsafe-link")
    link.type = tarfile.SYMTYPE
    link.linkname = target
    payload = _tar_payload(additions=[(link, None)])
    pins = _pin_archive(pins, payload)
    _patch_platform_and_download(monkeypatch, payload)

    with pytest.raises(ValueError, match="symlink"):
        install_python_asset(tmp_path / "portable-python", pins=pins)

    assert not (tmp_path / "portable-python").exists()
    assert not (tmp_path / "outside").exists()


def test_python_asset_rejects_hardlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _tar_payload()
    pins = _pins(tmp_path, base)
    hardlink = tarfile.TarInfo("python/lib/hardlink")
    hardlink.type = tarfile.LNKTYPE
    hardlink.linkname = "python/lib/python3.10/marker.py"
    payload = _tar_payload(additions=[(hardlink, None)])
    pins = _pin_archive(pins, payload)
    _patch_platform_and_download(monkeypatch, payload)

    with pytest.raises(ValueError, match="forbidden member type"):
        install_python_asset(tmp_path / "portable-python", pins=pins)

    assert not (tmp_path / "portable-python").exists()


def test_python_asset_rejects_explicit_directory_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _tar_payload()
    pins = _pins(tmp_path, base)
    directory = tarfile.TarInfo("python/unreviewed-directory/")
    directory.type = tarfile.DIRTYPE
    payload = _tar_payload(additions=[(directory, None)])
    pins = _pin_archive(pins, payload)
    _patch_platform_and_download(monkeypatch, payload)

    with pytest.raises(ValueError, match="member type"):
        install_python_asset(tmp_path / "portable-python", pins=pins)

    assert not (tmp_path / "portable-python").exists()


def test_python_asset_rejects_duplicate_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _tar_payload()
    pins = _pins(tmp_path, base)
    duplicate = tarfile.TarInfo("python/lib/python3.10/marker.py")
    duplicate.size = 9
    payload = _tar_payload(additions=[(duplicate, b"duplicate")])
    pins = _pin_archive(pins, payload)
    _patch_platform_and_download(monkeypatch, payload)

    with pytest.raises(ValueError, match="duplicate"):
        install_python_asset(tmp_path / "portable-python", pins=pins)

    assert not (tmp_path / "portable-python").exists()


@pytest.mark.parametrize("mismatch", ["size", "hash", "tree"])
def test_python_asset_rejects_pin_mismatches_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    payload = _tar_payload()
    pins = _pins(tmp_path, payload)
    if mismatch == "size":
        pins["python"]["asset"]["size_bytes"] += 1
    elif mismatch == "hash":
        pins["python"]["asset"]["sha256"] = "0" * 64
    else:
        pins["python"]["asset"]["tree_sha256"] = "0" * 64
    _patch_platform_and_download(monkeypatch, payload)
    destination = tmp_path / "portable-python"

    with pytest.raises(ValueError, match="archive size|archive hash|payload tree"):
        install_python_asset(destination, pins=pins)

    assert not destination.exists()
    assert not list(tmp_path.glob(".portable-python.incoming-*"))


@pytest.mark.parametrize("tamper", ["content", "extra", "manifest", "symlink"])
def test_python_asset_verification_rejects_post_install_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    payload = _tar_payload()
    pins = _pins(tmp_path, payload)
    _patch_platform_and_download(monkeypatch, payload)
    root = tmp_path / "portable-python"
    install_python_asset(root, pins=pins)

    if tamper == "content":
        (root / "lib/python3.10/marker.py").write_bytes(b"tampered\n")
    elif tamper == "extra":
        (root / "unexpected.txt").write_bytes(b"extra\n")
    elif tamper == "manifest":
        with (root / MANIFEST_NAME).open("ab") as output:
            output.write(b" \n")
    else:
        external = tmp_path / "external"
        external.write_bytes(b"external\n")
        (root / "bin/python3").unlink()
        (root / "bin/python3").symlink_to(external)

    with pytest.raises(ValueError, match="manifest|payload tree|symlink"):
        verify_python_asset(root, pins=pins)


def test_python_asset_rejects_non_x86_64_elf_after_tree_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = _elf(machine=183)
    payload = _tar_payload(executable=executable)
    pins = _pins(tmp_path, payload, executable=executable)
    _patch_platform_and_download(monkeypatch, payload)

    with pytest.raises(ValueError, match="64-bit x86"):
        install_python_asset(tmp_path / "portable-python", pins=pins)

    assert not (tmp_path / "portable-python").exists()


def test_python_runtime_allows_only_safe_site_packages_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _tar_payload()
    pins = _full_runtime_pins(tmp_path, payload, _pins(tmp_path, payload))
    _patch_platform_and_download(monkeypatch, payload)
    root = tmp_path / "portable-python"
    executable = install_python_asset(root, pins=pins)
    site_packages = root / "lib/python3.10/site-packages"

    (site_packages / "bundled.py").write_bytes(b"replaced by locked wheel\n")
    dependency = site_packages / "dependency.py"
    dependency.write_bytes(b"dependency = True\n")
    dependency.chmod(0o600)
    (site_packages / "dependency-alias.py").symlink_to("dependency.py")

    assert verify_python_runtime(root, pins=pins) == executable
    with pytest.raises(ValueError, match="payload tree"):
        verify_python_asset(root, pins=pins)


def test_install_python_runtime_starts_with_empty_mutable_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _tar_payload()
    pins = _full_runtime_pins(tmp_path, payload, _pins(tmp_path, payload))
    _patch_platform_and_download(monkeypatch, payload)
    root = tmp_path / "portable-python"

    executable = install_python_runtime(root, pins=pins)

    site_packages = root / pins["python"]["asset"]["site_packages_relative_path"]
    assert executable == root / "bin/python3.10"
    assert site_packages.is_dir() and not site_packages.is_symlink()
    assert list(site_packages.iterdir()) == []
    assert stat.S_IMODE(site_packages.stat().st_mode) == 0o700
    assert (root / "lib/python3.10/marker.py").read_bytes() == (
        b"self-contained standard library\n"
    )
    assert (
        python_asset._payload_tree_digest(
            root,
            excluded_subtree=pins["python"]["asset"][
                "site_packages_relative_path"
            ],
        )
        == pins["python"]["asset"]["core_tree_sha256"]
    )
    assert verify_python_runtime(root, pins=pins) == executable
    with pytest.raises(ValueError, match="payload tree"):
        verify_python_asset(root, pins=pins)


@pytest.mark.parametrize("tamper", ["site-packages-symlink", "core-content"])
def test_install_python_runtime_verifies_before_clearing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    payload = _tar_payload()
    pins = _full_runtime_pins(tmp_path, payload, _pins(tmp_path, payload))
    _patch_platform_and_download(monkeypatch, payload)
    root = tmp_path / "portable-python"
    install_python_asset(root, pins=pins)
    site_packages = root / "lib/python3.10/site-packages"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_bytes(b"must survive\n")

    if tamper == "site-packages-symlink":
        shutil.rmtree(site_packages)
        site_packages.symlink_to(outside, target_is_directory=True)
    else:
        (root / "lib/python3.10/marker.py").write_bytes(b"tampered core\n")

    with pytest.raises(ValueError, match="symlink|payload tree"):
        install_python_runtime(root, pins=pins)

    assert sentinel.read_bytes() == b"must survive\n"
    if tamper == "site-packages-symlink":
        assert site_packages.is_symlink()
    else:
        assert (site_packages / "bundled.py").read_bytes() == b"bundled dependency\n"


def test_install_runtime_cli_dispatches_to_runtime_installer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "portable-python"
    executable = destination / "bin/python3.10"
    calls: list[Path] = []

    def fake_install(path: Path) -> Path:
        calls.append(path)
        return executable

    monkeypatch.setattr(python_asset, "install_python_runtime", fake_install)

    assert (
        python_asset.main(["install-runtime", "--destination", str(destination)]) == 0
    )
    assert calls == [destination]
    assert capsys.readouterr().out.strip() == str(executable)


@pytest.mark.parametrize("tamper", ["core-content", "core-extra"])
def test_python_runtime_rejects_core_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    payload = _tar_payload()
    pins = _full_runtime_pins(tmp_path, payload, _pins(tmp_path, payload))
    _patch_platform_and_download(monkeypatch, payload)
    root = tmp_path / "portable-python"
    install_python_asset(root, pins=pins)

    if tamper == "core-content":
        (root / "lib/python3.10/marker.py").write_bytes(b"tampered core\n")
    else:
        (root / "lib/python3.10/unexpected.py").write_bytes(b"extra core\n")

    with pytest.raises(ValueError, match="runtime core"):
        verify_python_runtime(root, pins=pins)


def test_python_runtime_checks_symlinks_inside_mutable_site_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _tar_payload()
    pins = _full_runtime_pins(tmp_path, payload, _pins(tmp_path, payload))
    _patch_platform_and_download(monkeypatch, payload)
    root = tmp_path / "portable-python"
    install_python_asset(root, pins=pins)
    external = tmp_path / "external.py"
    external.write_bytes(b"outside = True\n")
    (root / "lib/python3.10/site-packages/escape.py").symlink_to(external)

    with pytest.raises(ValueError, match="symlink (must be relocatable|escapes)"):
        verify_python_runtime(root, pins=pins)


def test_python_asset_full_pins_bind_archive_counts_and_binary_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _tar_payload()
    pins = _full_runtime_pins(tmp_path, payload, _pins(tmp_path, payload))
    pins["python"]["asset"]["archive_symlink_count"] += 1
    _patch_platform_and_download(monkeypatch, payload)

    with pytest.raises(ValueError, match="archive_symlink_count"):
        install_python_asset(tmp_path / "portable-python", pins=pins)

    assert not (tmp_path / "portable-python").exists()


def test_python_asset_linux_x86_64_guard_precedes_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _tar_payload()
    pins = _pins(tmp_path, payload)
    monkeypatch.setattr(python_asset.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(python_asset.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(
        python_asset,
        "_download",
        lambda _url, _destination: pytest.fail("download must not be attempted"),
    )

    with pytest.raises(RuntimeError, match="Linux x86_64"):
        install_python_asset(tmp_path / "portable-python", pins=pins)
