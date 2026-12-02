"""Pinned methodology-skill contract for CarbonForge investigator runs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from carbonforge_minilab_host.public_schema import canonical_json

INVESTIGATION_SKILL_DIRECTORY = Path(".agents/skills/evidence-gated-investigation")
INVESTIGATION_SKILL_MANIFEST = INVESTIGATION_SKILL_DIRECTORY / "SKILL.md"
INVESTIGATION_SKILL_CONDITION = "evidence_gated_investigation_single_agent_v1"
INVESTIGATION_SKILL_ISOLATION_POLICY: dict[str, Any] = {
    "local_skills": "exclusive_allowlist",
    "plugin_skills": "disabled",
    "ambient_personal_skills": "disabled",
    "multi_agent": False,
}


def investigation_skill_contract(root: Path) -> dict[str, Any]:
    """Hash every regular file in the repo-scoped investigation skill bundle."""

    workspace = root.expanduser().resolve()
    skill_root = workspace / INVESTIGATION_SKILL_DIRECTORY
    if not skill_root.is_dir():
        raise FileNotFoundError(f"missing investigation skill directory: {skill_root}")
    paths: list[Path] = []
    for path in skill_root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"investigation skill contains a symlink: {path}")
        if path.is_file() and path.suffix != ".pyc":
            paths.append(path)
    files = {
        path.relative_to(workspace).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(paths)
    }
    relative_manifest = INVESTIGATION_SKILL_MANIFEST.as_posix()
    if relative_manifest not in files:
        raise FileNotFoundError(
            f"missing investigation skill manifest: {relative_manifest}"
        )
    return {
        "condition": INVESTIGATION_SKILL_CONDITION,
        "name": "evidence-gated-investigation",
        "relative_manifest": relative_manifest,
        "files": files,
        "bundle_sha256": hashlib.sha256(canonical_json(files).encode()).hexdigest(),
        "isolation_policy": dict(INVESTIGATION_SKILL_ISOLATION_POLICY),
    }
