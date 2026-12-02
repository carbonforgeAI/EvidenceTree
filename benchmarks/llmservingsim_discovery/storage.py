"""Small durable-storage helpers for the LLMServingSim campaign.

Campaign artifacts are either append-only traces or immutable JSON records.  In
particular, a Slurm retry may add a new attempt trace, but it must never replace
the proposal that was first finalized for a world.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_object(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"JSON artifact must contain an object: {resolved}")
    return raw


def write_json_new(path: str | Path, value: object) -> str:
    """Create one canonical JSON artifact without replacing an existing file."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(value) + "\n").encode("utf-8")
    try:
        descriptor = os.open(
            resolved,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        existing = resolved.read_bytes()
        if existing == payload:
            return hashlib.sha256(payload).hexdigest()
        raise FileExistsError(
            f"refusing to replace immutable artifact: {resolved}"
        ) from None
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    return hashlib.sha256(payload).hexdigest()


def write_bytes_new(path: str | Path, payload: bytes) -> str:
    """Create an immutable byte artifact, accepting only identical retries."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(resolved, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if resolved.read_bytes() == payload:
            return hashlib.sha256(payload).hexdigest()
        raise FileExistsError(
            f"refusing to replace immutable artifact: {resolved}"
        ) from None
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    return hashlib.sha256(payload).hexdigest()


def write_json_atomic(path: str | Path, value: object) -> str:
    """Atomically update a mutable coordinator record such as a budget ledger."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(value) + "\n").encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{resolved.name}.", dir=str(resolved.parent)
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, resolved)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
    return hashlib.sha256(payload).hexdigest()


def append_bytes(path: str | Path, payload: bytes) -> None:
    """Append bytes durably; existing partial output is intentionally preserved."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(resolved, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "ab") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
