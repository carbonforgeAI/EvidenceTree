"""Install the pinned official uv bootstrap without ambient Python packaging."""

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
MANIFEST_SCHEMA = "evidencetree.uv-native-asset.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        or header[4] != 2
        or header[5] != 1
        or int.from_bytes(header[18:20], "little") != 62
    ):
        raise ValueError("uv release executable is not a 64-bit x86 Linux ELF")


def _asset(pins: Mapping[str, Any]) -> dict[str, Any]:
    uv = pins.get("uv")
    if not isinstance(uv, Mapping) or not isinstance(uv.get("asset"), Mapping):
        raise ValueError("uv pins lack one native release asset")
    return dict(uv["asset"])


def _manifest(pins: Mapping[str, Any]) -> dict[str, Any]:
    uv = pins["uv"]
    asset = _asset(pins)
    return {
        "schema_version": MANIFEST_SCHEMA,
        "version": uv["version"],
        "release_tag": uv["release_tag"],
        "version_output": uv["version_output"],
        "target": asset["target"],
        "url": asset["url"],
        "archive_sha256": asset["sha256"],
        "archive_size_bytes": asset["size_bytes"],
        "archive_root": asset["archive_root"],
        "files": asset["files"],
    }


def verify_uv_asset(root: str | Path, *, pins: Mapping[str, Any] | None = None) -> Path:
    root = Path(root).expanduser()
    if root.is_symlink():
        raise ValueError("uv asset root must not be a symlink")
    root = root.resolve()
    pins = pins or load_pins()
    expected = _manifest(pins)
    manifest_path = root / MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("uv asset manifest is missing or unsafe")
    if json.loads(manifest_path.read_text(encoding="utf-8")) != expected:
        raise ValueError("uv asset manifest differs from the reviewed pins")
    expected_paths = {f"bin/{name}" for name in expected["files"]}
    observed_files: dict[str, Path] = {}
    observed_directories: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("uv asset cannot contain symlinks")
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            observed_directories.add(relative)
        elif path.is_file() and path != manifest_path:
            observed_files[relative] = path
        elif not path.is_file():
            raise ValueError("uv asset contains a non-file entry")
    if set(observed_files) != expected_paths or observed_directories != {"bin"}:
        raise ValueError("uv asset differs from the reviewed release layout")
    for name, record in expected["files"].items():
        path = observed_files[f"bin/{name}"]
        if path.stat().st_size != record["size_bytes"] or _sha256(path) != record["sha256"]:
            raise ValueError(f"uv executable differs from the reviewed pin: {name}")
        if not os.access(path, os.X_OK):
            raise ValueError(f"uv release file is not executable: {name}")
        _validate_elf(path)
    return root / "bin/uv"


def _extract(archive_path: Path, staging: Path, *, asset: Mapping[str, Any]) -> None:
    archive_root = asset["archive_root"]
    expected = {archive_root} | {
        f"{archive_root}/{name}" for name in asset["files"]
    }
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        by_name = {member.name.rstrip("/"): member for member in members}
        if len(by_name) != len(members) or set(by_name) != expected:
            raise ValueError("uv release archive has an unexpected layout")
        if not by_name[archive_root].isdir():
            raise ValueError("uv release archive root is not a directory")
        (staging / "bin").mkdir()
        for name, record in asset["files"].items():
            member = by_name[f"{archive_root}/{name}"]
            if not member.isfile() or member.size != record["size_bytes"]:
                raise ValueError(f"uv archive member differs from its pin: {name}")
            source: BinaryIO | None = archive.extractfile(member)
            if source is None:
                raise ValueError("uv archive member cannot be read")
            destination = staging / "bin" / name
            with source, destination.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            destination.chmod(0o700)


def install_uv_asset(
    destination: str | Path, *, pins: Mapping[str, Any] | None = None
) -> Path:
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("the pinned uv asset requires Linux x86_64")
    pins = pins or load_pins()
    asset = _asset(pins)
    destination = Path(destination).expanduser()
    if destination.is_symlink():
        raise ValueError("uv asset destination must not be a symlink")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return verify_uv_asset(destination, pins=pins)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.incoming-", dir=destination.parent
    ) as temporary_name:
        temporary = Path(temporary_name)
        archive_path = temporary / "uv.tar.gz"
        _download(asset["url"], archive_path)
        if archive_path.stat().st_size != asset["size_bytes"]:
            raise ValueError("uv archive size differs from the reviewed pin")
        if _sha256(archive_path) != asset["sha256"]:
            raise ValueError("uv archive hash differs from the reviewed pin")
        staging = temporary / "installed"
        staging.mkdir()
        _extract(archive_path, staging, asset=asset)
        (staging / MANIFEST_NAME).write_text(
            json.dumps(_manifest(pins), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        verify_uv_asset(staging, pins=pins)
        os.replace(staging, destination)
    return verify_uv_asset(destination, pins=pins)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    install = subparsers.add_parser("install")
    install.add_argument("--destination", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    binary = (
        install_uv_asset(args.destination)
        if args.command == "install"
        else verify_uv_asset(args.root)
    )
    print(binary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
