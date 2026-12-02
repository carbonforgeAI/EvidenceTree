"""Install one reviewed python-build-standalone runtime without ambient Python.

The installer deliberately supports only the install-only archive shape used by
the Mila campaign.  The archive is authenticated before it is parsed, manually
extracted into a private staging directory, and published with one atomic
rename.  Verification binds the resulting payload to a reviewed whole-tree
digest while retaining the distribution's relocatable, relative symlinks.

The upstream install-only archive retains ``/install`` in some compiler and
sysconfig build metadata.  This runtime is consequently for interpreter use
and prebuilt, hash-locked wheels only; it must not be used for post-install
source builds or as a relocatable Python development SDK.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import posixpath
import shutil
import stat
import tarfile
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO
from urllib.request import Request, urlopen

from .pins import load_pins

MANIFEST_NAME = "asset-manifest.json"
MANIFEST_SCHEMA = "evidencetree.python-build-standalone-asset.v1"
_ARCHIVE_ROOT = "python"
_HASH_LENGTH = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _HASH_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def _relative_path(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"Python asset {field} must be a safe relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(f"Python asset {field} must be a safe relative POSIX path")
    if path.as_posix() != value:
        raise ValueError(f"Python asset {field} must be canonical")
    return value


def _python_pins(pins: Mapping[str, Any]) -> Mapping[str, Any]:
    python = pins.get("python")
    if not isinstance(python, Mapping):
        raise ValueError("Python pins are missing")
    return python


def _asset(pins: Mapping[str, Any]) -> dict[str, Any]:
    python = _python_pins(pins)
    if not isinstance(python.get("asset"), Mapping):
        raise ValueError("Python pins lack one python-build-standalone asset")
    asset = dict(python["asset"])
    required = {
        "url",
        "sha256",
        "size_bytes",
        "archive_root",
        "tree_sha256",
        "python_relative_path",
    }
    if not required.issubset(asset):
        raise ValueError("Python asset pins are incomplete")
    for field in ("version", "version_output"):
        value = python.get(field, asset.get(field))
        if not isinstance(value, str) or not value:
            raise ValueError(f"Python {field} pin is invalid")
    if not isinstance(asset["url"], str) or not asset["url"]:
        raise ValueError("Python asset url pin is invalid")
    if not _is_sha256(asset["sha256"]) or not _is_sha256(asset["tree_sha256"]):
        raise ValueError("Python asset hashes must be lowercase SHA-256 values")
    if (
        isinstance(asset["size_bytes"], bool)
        or not isinstance(asset["size_bytes"], int)
        or asset["size_bytes"] <= 0
    ):
        raise ValueError("Python asset archive size must be a positive integer")
    if asset["archive_root"] != _ARCHIVE_ROOT:
        raise ValueError("Python asset archive root must be exactly 'python'")
    python_relative_path = _relative_path(
        asset["python_relative_path"], field="python_relative_path"
    )
    if python_relative_path == MANIFEST_NAME:
        raise ValueError("Python executable path collides with the asset manifest")
    for field in (
        "archive_member_count",
        "archive_regular_file_count",
        "archive_symlink_count",
        "python_size_bytes",
    ):
        if field not in asset:
            continue
        value = asset[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Python asset {field} must be a non-negative integer")
    for field in ("core_tree_sha256", "site_packages_tree_sha256", "python_sha256"):
        if field in asset and not _is_sha256(asset[field]):
            raise ValueError(f"Python asset {field} must be a lowercase SHA-256 value")
    if "site_packages_relative_path" in asset:
        site_packages = _relative_path(
            asset["site_packages_relative_path"],
            field="site_packages_relative_path",
        )
        if site_packages == MANIFEST_NAME or site_packages.startswith(
            f"{MANIFEST_NAME}/"
        ):
            raise ValueError("Python site-packages path collides with the manifest")
    if "target" in asset and (
        not isinstance(asset["target"], str) or not asset["target"]
    ):
        raise ValueError("Python asset target pin is invalid")
    return asset


def _expected_manifest(pins: Mapping[str, Any]) -> dict[str, Any]:
    python = _python_pins(pins)
    asset = _asset(pins)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "version": python.get("version", asset.get("version")),
        "version_output": python.get("version_output", asset.get("version_output")),
        "url": asset["url"],
        "archive_sha256": asset["sha256"],
        "archive_size_bytes": asset["size_bytes"],
        "archive_root": asset["archive_root"],
        "tree_sha256": asset["tree_sha256"],
        "python_relative_path": asset["python_relative_path"],
    }
    for field in (
        "implementation",
        "distribution",
        "distribution_release",
        "openssl_version",
        "sqlite_version",
    ):
        if field in python:
            value = python[field]
            if not isinstance(value, str) or not value:
                raise ValueError(f"Python {field} pin is invalid")
            manifest[field] = value
    for field in (
        "target",
        "archive_member_count",
        "archive_regular_file_count",
        "archive_symlink_count",
        "core_tree_sha256",
        "site_packages_tree_sha256",
        "site_packages_relative_path",
        "python_sha256",
        "python_size_bytes",
    ):
        if field in asset:
            manifest[field] = asset[field]
    return manifest


def _manifest_bytes(pins: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(_expected_manifest(pins), sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def expected_python_asset_manifest_sha256(
    pins: Mapping[str, Any] | None = None,
) -> str:
    """Derive the immutable asset-manifest digest from reviewed pins."""

    reviewed = pins if pins is not None else load_pins()
    return hashlib.sha256(_manifest_bytes(reviewed)).hexdigest()


def _download(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "EvidenceTree-Mila-bootstrap/1"})
    with urlopen(request, timeout=180) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
        output.flush()
        os.fsync(output.fileno())


def _validate_elf(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or not path.stat().st_mode & 0o111:
        raise ValueError("Python executable is not a regular executable file")
    with path.open("rb") as source:
        header = source.read(20)
    if (
        len(header) != 20
        or header[:4] != b"\x7fELF"
        or header[4] != 2  # ELFCLASS64
        or header[5] != 1  # little endian
        or int.from_bytes(header[18:20], "little") != 62  # EM_X86_64
    ):
        raise ValueError("Python executable is not a 64-bit x86 Linux ELF")


def _checked_root(root: str | Path) -> Path:
    candidate = Path(root).expanduser()
    try:
        metadata = candidate.lstat()
    except OSError as error:
        raise ValueError("Python asset root is missing") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError("Python asset root must not be a symlink")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError("Python asset root must be a directory")
    if metadata.st_uid != os.geteuid():
        raise ValueError("Python asset root has an unexpected owner")
    return candidate.resolve(strict=True)


def _relative_is_within(relative: str, subtree: str) -> bool:
    return relative == subtree or relative.startswith(f"{subtree}/")


def _verify_tree_safety(root: Path) -> None:
    """Reject foreign owners, special files, and unsafe links anywhere in the tree."""

    expected_uid = os.geteuid()
    manifest_path = root / MANIFEST_NAME
    for path in root.rglob("*"):
        if path.lstat().st_uid != expected_uid:
            raise ValueError(f"Python asset entry has an unexpected owner: {path}")
        if path.is_symlink():
            link = os.readlink(path)
            if not link or Path(link).is_absolute() or "\\" in link:
                raise ValueError(f"Python asset symlink must be relocatable: {path}")
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(
                    f"Python asset symlink cannot be resolved: {path}"
                ) from error
            if not target.is_relative_to(root) or target == manifest_path:
                raise ValueError(f"Python asset symlink escapes its payload: {path}")
        elif not path.is_file() and not path.is_dir():
            raise ValueError(f"Python asset contains a non-file entry: {path}")


def _payload_tree_digest(root: Path, *, excluded_subtree: str | None = None) -> str:
    """Match setup._tree_digest while excluding selected asset metadata."""

    root = _checked_root(root)
    manifest_path = root / MANIFEST_NAME
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative_text = path.relative_to(root).as_posix()
        if relative_text == MANIFEST_NAME or (
            excluded_subtree is not None
            and _relative_is_within(relative_text, excluded_subtree)
        ):
            continue
        relative = relative_text.encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        if path.is_symlink():
            link = os.readlink(path)
            if Path(link).is_absolute() or "\\" in link:
                raise ValueError(f"Python asset symlink must be relocatable: {path}")
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(
                    f"Python asset symlink cannot be resolved: {path}"
                ) from error
            if not target.is_relative_to(root) or target == manifest_path:
                raise ValueError(f"Python asset symlink escapes its payload: {path}")
            encoded_link = link.encode()
            digest.update(b"L")
            digest.update(len(encoded_link).to_bytes(8, "big"))
            digest.update(encoded_link)
        elif path.is_file():
            digest.update(b"F")
            digest.update(bytes.fromhex(_sha256(path)))
        elif path.is_dir():
            digest.update(b"D")
        else:
            raise ValueError(f"Python asset contains a non-file entry: {path}")
    return digest.hexdigest()


def python_payload_tree_sha256(root: str | Path) -> str:
    """Return the protected payload digest, excluding ``asset-manifest.json``."""

    return _payload_tree_digest(Path(root))


def _verify_manifest_and_safety(root: str | Path, pins: Mapping[str, Any]) -> Path:
    checked = _checked_root(root)
    manifest_path = checked / MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("Python asset manifest is missing or unsafe")
    if manifest_path.read_bytes() != _manifest_bytes(pins):
        raise ValueError("Python asset manifest differs from the reviewed pins")
    _verify_tree_safety(checked)
    return checked


def _verify_python_executable(root: Path, asset: Mapping[str, Any]) -> Path:
    executable = root / asset["python_relative_path"]
    try:
        if not executable.resolve(strict=True).is_relative_to(root):
            raise ValueError("Python executable escapes the asset root")
    except (OSError, RuntimeError) as error:
        raise ValueError("Python executable is missing") from error
    _validate_elf(executable)
    if "python_size_bytes" in asset and executable.stat().st_size != asset[
        "python_size_bytes"
    ]:
        raise ValueError("Python executable size differs from the reviewed pin")
    if "python_sha256" in asset and _sha256(executable) != asset["python_sha256"]:
        raise ValueError("Python executable hash differs from the reviewed pin")
    return executable


def verify_python_asset(
    root: str | Path, *, pins: Mapping[str, Any] | None = None
) -> Path:
    pins = pins if pins is not None else load_pins()
    asset = _asset(pins)
    root = _verify_manifest_and_safety(root, pins)
    observed_tree_sha256 = _payload_tree_digest(root)
    if observed_tree_sha256 != asset["tree_sha256"]:
        raise ValueError("Python asset payload tree differs from the reviewed pin")
    return _verify_python_executable(root, asset)


def verify_python_runtime(
    root: str | Path, *, pins: Mapping[str, Any] | None = None
) -> Path:
    """Verify a dependency-populated runtime while protecting the Python core.

    Hash-locked dependency installation may add or replace entries below the
    pinned site-packages directory.  The boundary itself must remain a real
    directory, and the complete runtime is still checked for safe ownership,
    entry types, and relocatable in-tree symlinks before the immutable core is
    compared with its separate reviewed digest.  Dependency installation must
    use prebuilt wheels and must not write console scripts or other files into
    the protected prefix outside site-packages.
    """

    pins = pins if pins is not None else load_pins()
    asset = _asset(pins)
    site_packages = asset.get("site_packages_relative_path")
    core_tree_sha256 = asset.get("core_tree_sha256")
    if not isinstance(site_packages, str) or not _is_sha256(core_tree_sha256):
        raise ValueError("Python pins lack the mutable site-packages boundary")
    root = _verify_manifest_and_safety(root, pins)
    site_packages_path = root / site_packages
    if site_packages_path.is_symlink() or not site_packages_path.is_dir():
        raise ValueError("Python site-packages boundary must remain a directory")
    if _payload_tree_digest(root, excluded_subtree=site_packages) != core_tree_sha256:
        raise ValueError("Python runtime core differs from the reviewed pin")
    return _verify_python_executable(root, asset)


def _canonical_member_name(name: str) -> str:
    if not name or "\\" in name or "\x00" in name or name.startswith("/"):
        raise ValueError("Python archive contains an unsafe member path")
    canonical = name.rstrip("/")
    if not canonical or any(part in {"", ".", ".."} for part in canonical.split("/")):
        raise ValueError("Python archive contains an unsafe member path")
    if canonical != _ARCHIVE_ROOT and not canonical.startswith(f"{_ARCHIVE_ROOT}/"):
        raise ValueError("Python archive member is outside its pinned root")
    return canonical


def _payload_relative(member_name: str) -> str:
    if member_name == _ARCHIVE_ROOT:
        return ""
    return member_name.removeprefix(f"{_ARCHIVE_ROOT}/")


def _validate_link(member_name: str, link: str) -> None:
    if not link or "\\" in link or "\x00" in link or posixpath.isabs(link):
        raise ValueError("Python archive contains an unsafe symlink target")
    target = posixpath.normpath(posixpath.join(posixpath.dirname(member_name), link))
    if target != _ARCHIVE_ROOT and not target.startswith(f"{_ARCHIVE_ROOT}/"):
        raise ValueError("Python archive symlink escapes its pinned root")
    relative_target = _payload_relative(target)
    if relative_target == MANIFEST_NAME or relative_target.startswith(
        f"{MANIFEST_NAME}/"
    ):
        raise ValueError("Python archive symlink targets the reserved manifest")


def _validated_members(
    archive: tarfile.TarFile, *, asset: Mapping[str, Any]
) -> list[tuple[str, tarfile.TarInfo]]:
    result: list[tuple[str, tarfile.TarInfo]] = []
    seen: set[str] = set()
    kinds: dict[str, str] = {}
    for member in archive.getmembers():
        name = _canonical_member_name(member.name)
        if name in seen:
            raise ValueError("Python archive contains duplicate members")
        seen.add(name)
        if member.name.endswith("/"):
            raise ValueError("Python archive member type differs from its path")
        if member.isfile():
            if member.size < 0:
                raise ValueError("Python archive contains a file with an invalid size")
            kind = "file"
        elif member.issym():
            _validate_link(name, member.linkname)
            kind = "symlink"
        else:
            # In particular, never materialize tar hardlinks, devices, or FIFOs.
            raise ValueError("Python archive contains a forbidden member type")
        relative = _payload_relative(name)
        if not relative:
            raise ValueError("Python archive root cannot be a payload member")
        if relative == MANIFEST_NAME or relative.startswith(f"{MANIFEST_NAME}/"):
            raise ValueError("Python archive collides with the reserved manifest")
        kinds[relative] = kind
        result.append((relative, member))

    for relative in kinds:
        parts = PurePosixPath(relative).parts
        for index in range(1, len(parts)):
            ancestor = PurePosixPath(*parts[:index]).as_posix()
            if ancestor in kinds and kinds[ancestor] != "directory":
                raise ValueError("Python archive nests a member below a non-directory")
    observed_counts = {
        "archive_member_count": len(result),
        "archive_regular_file_count": sum(
            1 for _relative, member in result if member.isfile()
        ),
        "archive_symlink_count": sum(
            1 for _relative, member in result if member.issym()
        ),
    }
    for field, observed in observed_counts.items():
        if field in asset and asset[field] != observed:
            raise ValueError(f"Python archive {field} differs from the reviewed pin")
    return result


def _extract_archive(
    archive_path: Path, staging: Path, *, asset: Mapping[str, Any]
) -> None:
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _validated_members(archive, asset=asset)
            directories: set[str] = set()
            for relative, _member in members:
                path = PurePosixPath(relative)
                directories.update(
                    parent.as_posix()
                    for parent in path.parents
                    if parent != PurePosixPath(".")
                )
            for relative in sorted(
                directories, key=lambda value: (value.count("/"), value)
            ):
                directory = staging / relative
                directory.mkdir(mode=0o700)
                directory.chmod(0o700)

            for relative, member in members:
                if member.issym():
                    continue
                source: BinaryIO | None = archive.extractfile(member)
                if source is None:
                    raise ValueError("Python archive member cannot be read")
                destination = staging / relative
                with source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                if destination.stat().st_size != member.size:
                    raise ValueError("Python archive member size changed during extraction")
                destination.chmod(0o700 if member.mode & 0o111 else 0o600)

            for relative, member in members:
                if member.issym():
                    os.symlink(member.linkname, staging / relative)
    except tarfile.TarError as error:
        raise ValueError("Python release archive cannot be read") from error


def install_python_asset(
    destination: str | Path, *, pins: Mapping[str, Any] | None = None
) -> Path:
    if platform.system() != "Linux" or platform.machine().lower() not in {
        "x86_64",
        "amd64",
    }:
        raise RuntimeError("the pinned Python asset requires Linux x86_64")
    pins = pins if pins is not None else load_pins()
    asset = _asset(pins)
    destination = Path(destination).expanduser()
    if destination.is_symlink():
        raise ValueError("Python asset destination must not be a symlink")
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return verify_python_asset(destination, pins=pins)

    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.incoming-", dir=destination.parent
    ) as temporary_name:
        temporary = Path(temporary_name)
        temporary.chmod(0o700)
        archive_path = temporary / "python-install-only-stripped.tar.gz"
        _download(asset["url"], archive_path)
        if archive_path.stat().st_size != asset["size_bytes"]:
            raise ValueError("Python release archive size differs from the reviewed pin")
        if _sha256(archive_path) != asset["sha256"]:
            raise ValueError("Python release archive hash differs from the reviewed pin")

        staging = temporary / "installed"
        staging.mkdir(mode=0o700)
        staging.chmod(0o700)
        _extract_archive(archive_path, staging, asset=asset)
        manifest_path = staging / MANIFEST_NAME
        with manifest_path.open("xb") as output:
            output.write(_manifest_bytes(pins))
            output.flush()
            os.fsync(output.fileno())
        manifest_path.chmod(0o600)
        verify_python_asset(staging, pins=pins)
        os.replace(staging, destination)
    return verify_python_asset(destination, pins=pins)


def install_python_runtime(
    destination: str | Path, *, pins: Mapping[str, Any] | None = None
) -> Path:
    """Install a pristine asset and empty only its mutable package boundary.

    Full-asset verification deliberately precedes the destructive step.  This
    means an existing dependency-populated runtime is not silently reset, and
    a tampered or symlink-substituted site-packages path is rejected before any
    entry is removed.  ``shutil.rmtree`` is used only after the boundary itself
    is proven to be a real directory; its fd-based implementation does not
    follow descendant symlinks on supported Linux platforms.
    """

    pins = pins if pins is not None else load_pins()
    asset = _asset(pins)
    site_packages_relative = asset.get("site_packages_relative_path")
    if not isinstance(site_packages_relative, str) or not _is_sha256(
        asset.get("core_tree_sha256")
    ):
        raise ValueError("Python pins lack the mutable site-packages boundary")
    install_python_asset(destination, pins=pins)
    root = _checked_root(destination)
    site_packages = root / site_packages_relative
    try:
        metadata = site_packages.lstat()
        resolved = site_packages.resolve(strict=True)
    except OSError as error:
        raise ValueError("Python site-packages boundary is missing") from error
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or resolved != site_packages
        or metadata.st_uid != os.geteuid()
    ):
        raise ValueError("Python site-packages boundary is not a safe owned directory")
    if not shutil.rmtree.avoids_symlink_attacks:
        raise RuntimeError("safe site-packages removal requires fd-based rmtree")

    shutil.rmtree(site_packages)
    site_packages.mkdir(mode=0o700)
    site_packages.chmod(0o700)
    if any(site_packages.iterdir()):
        raise ValueError("Python site-packages boundary could not be cleared")
    return verify_python_runtime(root, pins=pins)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    install = subparsers.add_parser("install")
    install.add_argument("--destination", type=Path, required=True)
    install_runtime = subparsers.add_parser("install-runtime")
    install_runtime.add_argument("--destination", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--root", type=Path, required=True)
    verify_runtime = subparsers.add_parser("verify-runtime")
    verify_runtime.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "install":
        executable = install_python_asset(args.destination)
    elif args.command == "install-runtime":
        executable = install_python_runtime(args.destination)
    elif args.command == "verify":
        executable = verify_python_asset(args.root)
    else:
        executable = verify_python_runtime(args.root)
    print(executable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
