"""Install the pinned official Linux Codex CLI from its native release package.

The campaign invokes Codex's native Rust executable directly, so downloading
the hash-pinned official release package avoids an ambient package-manager
dependency while preserving Codex's bundled sandbox and shell resources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import tarfile
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO
from urllib.request import Request, urlopen

from .pins import load_pins

MANIFEST_NAME = "asset-manifest.json"
MANIFEST_SCHEMA = "evidencetree.codex-native-asset.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset(pins: Mapping[str, Any]) -> dict[str, Any]:
    codex = pins.get("codex")
    if not isinstance(codex, Mapping) or not isinstance(codex.get("asset"), Mapping):
        raise ValueError("Codex pins lack one native release asset")
    return dict(codex["asset"])


def _download(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "EvidenceTree-Mila-bootstrap/1"})
    with urlopen(request, timeout=180) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
        output.flush()
        os.fsync(output.fileno())


def _validate_elf(path: Path) -> None:
    with path.open("rb") as source:
        header = source.read(20)
    if (
        len(header) != 20
        or header[:4] != b"\x7fELF"
        or header[4] != 2  # ELFCLASS64
        or header[5] != 1  # little endian
        or int.from_bytes(header[18:20], "little") != 62  # EM_X86_64
    ):
        raise ValueError("Codex release asset is not a 64-bit x86 Linux ELF")


def _expected_manifest(pins: Mapping[str, Any]) -> dict[str, Any]:
    codex = pins["codex"]
    asset = _asset(pins)
    return {
        "schema_version": MANIFEST_SCHEMA,
        "version": codex["version"],
        "release_tag": codex["release_tag"],
        "target": asset["target"],
        "url": asset["url"],
        "archive_sha256": asset["sha256"],
        "archive_size_bytes": asset["size_bytes"],
        "files": asset["files"],
        "binary_relative_path": "bin/codex",
    }


def expected_codex_tree_sha256(pins: Mapping[str, Any]) -> str:
    """Return the setup tree digest implied by the reviewed release pins."""

    manifest_bytes = (
        json.dumps(_expected_manifest(pins), sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()
    files: dict[str, str] = {
        relative: record["sha256"]
        for relative, record in _asset(pins)["files"].items()
    }
    files[MANIFEST_NAME] = hashlib.sha256(manifest_bytes).hexdigest()
    directories = {
        parent.as_posix()
        for relative in files
        for parent in Path(relative).parents
        if parent != Path(".")
    }
    digest = hashlib.sha256()
    for relative in sorted(set(files) | directories):
        encoded = relative.encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        if relative in directories:
            digest.update(b"D")
        else:
            digest.update(b"F")
            digest.update(bytes.fromhex(files[relative]))
    return digest.hexdigest()


def verify_codex_asset(root: str | Path, *, pins: Mapping[str, Any] | None = None) -> Path:
    root = Path(root).expanduser()
    if root.is_symlink():
        raise ValueError("Codex asset root must not be a symlink")
    root = root.resolve()
    pins = pins or load_pins()
    expected = _expected_manifest(pins)
    manifest_path = root / MANIFEST_NAME
    binary = root / expected["binary_relative_path"]
    if root.is_symlink() or manifest_path.is_symlink() or binary.is_symlink():
        raise ValueError("Codex asset root, manifest, and binary must not be symlinks")
    if not manifest_path.is_file() or not binary.is_file():
        raise ValueError("Codex asset is incomplete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest != expected:
        raise ValueError("Codex asset manifest differs from the reviewed pins")
    expected_files = expected["files"]
    observed_files: dict[str, Path] = {}
    observed_directories: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Codex package cannot contain symlinks")
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            observed_directories.add(relative)
        elif path.is_file() and path != manifest_path:
            observed_files[relative] = path
        elif not path.is_file():
            raise ValueError("Codex package contains a non-file entry")
    expected_directories = {
        parent.as_posix()
        for relative in expected_files
        for parent in Path(relative).parents
        if parent != Path(".")
    }
    if set(observed_files) != set(expected_files):
        raise ValueError("Codex package files differ from the reviewed release layout")
    if observed_directories != expected_directories:
        raise ValueError("Codex package directories differ from the reviewed layout")
    for relative, record in expected_files.items():
        path = observed_files[relative]
        if path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Codex package file size differs: {relative}")
        if _sha256(path) != record["sha256"]:
            raise ValueError(f"Codex package file hash differs: {relative}")
        if os.access(path, os.X_OK) is not record["executable"]:
            raise ValueError(f"Codex package executable mode differs: {relative}")
        if record["executable"]:
            _validate_elf(path)
    return binary


def _extract_package(
    archive_path: Path, destination: Path, *, asset: Mapping[str, Any]
) -> None:
    expected_files = asset["files"]
    expected_directories = {
        parent.as_posix()
        for relative in expected_files
        for parent in Path(relative).parents
        if parent != Path(".")
    }
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        member_by_name = {member.name.rstrip("/"): member for member in members}
        if len(member_by_name) != len(members) or set(member_by_name) != (
            set(expected_files) | expected_directories
        ):
            raise ValueError("Codex release archive has an unexpected layout")
        for relative in sorted(
            expected_directories, key=lambda value: (value.count("/"), value)
        ):
            member = member_by_name[relative]
            if not member.isdir():
                raise ValueError("Codex release archive directory is not a directory")
            (destination / relative).mkdir()
        for relative, record in expected_files.items():
            member = member_by_name[relative]
            if not member.isfile() or member.size != record["size_bytes"]:
                raise ValueError(f"Codex release archive member differs: {relative}")
            source: BinaryIO | None = archive.extractfile(member)
            if source is None:
                raise ValueError("Codex release archive member cannot be read")
            output_path = destination / relative
            with source, output_path.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            output_path.chmod(0o700 if record["executable"] else 0o600)


def install_codex_asset(
    destination: str | Path, *, pins: Mapping[str, Any] | None = None
) -> Path:
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("the pinned Codex asset requires Linux x86_64")
    pins = pins or load_pins()
    asset = _asset(pins)
    destination = Path(destination).expanduser()
    if destination.is_symlink():
        raise ValueError("Codex asset destination must not be a symlink")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return verify_codex_asset(destination, pins=pins)

    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.incoming-", dir=destination.parent
    ) as temporary_name:
        temporary = Path(temporary_name)
        archive_path = temporary / "codex.tar.gz"
        _download(asset["url"], archive_path)
        if archive_path.stat().st_size != asset["size_bytes"]:
            raise ValueError("Codex release archive size differs from the reviewed pin")
        if _sha256(archive_path) != asset["sha256"]:
            raise ValueError("Codex release archive hash differs from the reviewed pin")

        staging = temporary / "installed"
        staging.mkdir()
        _extract_package(archive_path, staging, asset=asset)
        manifest = _expected_manifest(pins)
        (staging / MANIFEST_NAME).write_text(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        verify_codex_asset(staging, pins=pins)
        os.replace(staging, destination)
    return verify_codex_asset(destination, pins=pins)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    install = subparsers.add_parser("install")
    install.add_argument("--destination", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "install":
        binary = install_codex_asset(args.destination)
    else:
        binary = verify_codex_asset(args.root)
    print(binary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
