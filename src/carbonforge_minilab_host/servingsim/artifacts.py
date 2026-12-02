"""Trusted verification of agent-declared analysis-code artifacts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from carbonforge_minilab_host.servingsim.schema import FrozenProposal


@dataclass(frozen=True)
class VerifiedCodeArtifact:
    relative_path: str
    absolute_path: Path
    sha256: str


def verify_code_artifacts(
    proposal: FrozenProposal,
    workspace_root: str | Path,
) -> tuple[VerifiedCodeArtifact, ...]:
    """Verify declared code hashes without following workspace symlinks.

    ``FrozenProposal`` validates only path and digest syntax because the domain
    service intentionally has no investigator-filesystem access. A trusted
    campaign coordinator must call this helper before accepting a
    non-abstaining freeze.
    """

    root = Path(workspace_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("workspace_root must be a directory")
    verified = []
    for artifact in proposal.code_artifacts:
        relative = Path(artifact.path)
        cursor = root
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ValueError(f"code artifact traverses a symlink: {artifact.path}")
        try:
            candidate = cursor.resolve(strict=True)
            candidate.relative_to(root)
        except (FileNotFoundError, ValueError):
            raise ValueError(
                f"code artifact is missing or outside the workspace: {artifact.path}"
            ) from None
        if not candidate.is_file():
            raise ValueError(f"code artifact is not a regular file: {artifact.path}")
        digest = hashlib.sha256()
        with candidate.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        observed = digest.hexdigest()
        if observed != artifact.sha256:
            raise ValueError(f"code artifact hash mismatch: {artifact.path}")
        verified.append(VerifiedCodeArtifact(artifact.path, candidate, observed))
    return tuple(verified)
