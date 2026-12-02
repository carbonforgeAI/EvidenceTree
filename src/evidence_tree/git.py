"""Read-only Git provenance for scientific checkpoints.

EvidenceTree never stages or commits files.  This module only inspects a
workspace so the MCP boundary can either record its current revision or require
an immutable, clean checkpoint before confirmation data are opened.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

GitPolicy: TypeAlias = Literal["off", "record", "require-clean"]


class GitCheckpointError(RuntimeError):
    """The workspace cannot satisfy the configured Git checkpoint policy."""


@dataclass(frozen=True)
class GitCheckpoint:
    repository_root: str
    commit: str
    clean: bool
    changed_paths: tuple[str, ...]
    ignored_paths: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "repository_root": self.repository_root,
            "commit": self.commit,
            "clean": self.clean,
            "changed_paths": list(self.changed_paths),
            "ignored_paths": list(self.ignored_paths),
        }


def _git(cwd: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=False,
            capture_output=True,
        )
    except OSError as error:
        raise GitCheckpointError(f"cannot execute Git: {error}") from error
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise GitCheckpointError(message or f"git {' '.join(args)} failed")
    return result.stdout


def _normalized_ignore_prefixes(
    root: Path, ignore_prefixes: tuple[str | Path, ...]
) -> tuple[str, ...]:
    """Resolve ignore prefixes to repo-root-relative POSIX paths."""

    normalized: list[str] = []
    for prefix in ignore_prefixes:
        candidate = Path(prefix).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        try:
            relative = candidate.resolve().relative_to(root)
        except ValueError:
            continue
        text = relative.as_posix()
        if text and text != ".":
            normalized.append(text)
    return tuple(normalized)


def _is_ignored(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(
        path == prefix or path.startswith(prefix + "/") for prefix in prefixes
    )


def inspect_git_checkpoint(
    workspace: str | Path, *, ignore_prefixes: tuple[str | Path, ...] = ()
) -> GitCheckpoint:
    """Return HEAD and porcelain status without changing the repository.

    ``ignore_prefixes`` names paths whose changes do not count against
    cleanliness — typically the EvidenceTree run ledger, which is written by
    the service itself and is authoritative in its own right.  Ignored changed
    paths are still reported in ``ignored_paths`` so the provenance record
    stays faithful.
    """

    cwd = Path(workspace).expanduser().resolve()
    root = Path(
        _git(cwd, "rev-parse", "--show-toplevel").decode("utf-8").strip()
    ).resolve()
    commit = _git(root, "rev-parse", "--verify", "HEAD").decode("ascii").strip()
    raw_status = _git(
        root, "status", "--porcelain=v1", "-z", "--untracked-files=all"
    )
    entries = [
        item.decode("utf-8", errors="surrogateescape")
        for item in raw_status.split(b"\0")
        if item
    ]
    prefixes = _normalized_ignore_prefixes(root, ignore_prefixes)
    changed: list[str] = []
    ignored: list[str] = []
    index = 0
    while index < len(entries):
        entry = entries[index]
        paths = [entry[3:] if len(entry) >= 4 else entry]
        if len(entry) >= 2 and (entry[0] in "RC" or entry[1] in "RC"):
            index += 1
            if index < len(entries):
                paths.append(entries[index])
        if all(_is_ignored(path, prefixes) for path in paths):
            ignored.extend(paths)
        else:
            changed.extend(paths)
        index += 1
    return GitCheckpoint(
        repository_root=str(root),
        commit=commit,
        clean=not changed,
        changed_paths=tuple(changed),
        ignored_paths=tuple(ignored),
    )


def enforce_git_policy(
    workspace: str | Path,
    policy: GitPolicy,
    *,
    ignore_prefixes: tuple[str | Path, ...] = (),
) -> GitCheckpoint | None:
    """Inspect Git and enforce ``policy`` without performing any mutation."""

    if policy == "off":
        return None
    if policy not in ("record", "require-clean"):
        raise ValueError(f"unknown Git policy: {policy!r}")
    checkpoint = inspect_git_checkpoint(workspace, ignore_prefixes=ignore_prefixes)
    if policy == "require-clean" and not checkpoint.clean:
        paths = ", ".join(checkpoint.changed_paths[:8])
        if len(checkpoint.changed_paths) > 8:
            paths += f", and {len(checkpoint.changed_paths) - 8} more"
        raise GitCheckpointError(
            "the scientific workspace is not checkpointed; commit or otherwise "
            f"clean these paths before continuing: {paths}"
        )
    return checkpoint
