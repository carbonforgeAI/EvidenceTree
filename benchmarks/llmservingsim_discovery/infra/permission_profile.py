"""Reviewed Codex permission profile for contained discovery episodes.

Permission profiles and the legacy ``--sandbox`` policy do not compose.  This
module therefore owns the complete, byte-stable profile used both by the
zero-model credential canary and by every paid ``codex exec`` episode.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
from pathlib import Path
from typing import Any

PROFILE_NAME = "llmservingsim-investigator"
PROFILE_SCHEMA_VERSION = "evidencetree.llmservingsim-permission-profile.v1"
PROFILE_DESCRIPTION = (
    "Contained LLMServingSim investigator; no provider or credential reads."
)
PROFILE_FILESYSTEM = {
    ":root": "deny",
    ":minimal": "read",
    "/opt/evidence-tree": "read",
    "/runtime/agent-venv": "read",
    "/workspace": "write",
    "/codex-home": "deny",
    "/episode": "deny",
    "/agent-state": "deny",
    "/bridge": "deny",
    "/run/evidencetree-provider": "deny",
    "/public": "deny",
}

_PROFILE_FILESYSTEM_TOML = "\n".join(
    f'"{path}" = "{access}"' for path, access in PROFILE_FILESYSTEM.items()
)

PROFILE_TOML = f'''default_permissions = "{PROFILE_NAME}"

[permissions.{PROFILE_NAME}]
description = "{PROFILE_DESCRIPTION}"

[permissions.{PROFILE_NAME}.filesystem]
{_PROFILE_FILESYSTEM_TOML}

[permissions.{PROFILE_NAME}.network]
enabled = false
'''


def profile_sha256() -> str:
    return hashlib.sha256(PROFILE_TOML.encode("utf-8")).hexdigest()


def validate_profile_text(text: str) -> dict[str, Any]:
    """Fail closed unless ``text`` is the exact reviewed profile."""

    if text != PROFILE_TOML:
        raise ValueError("Codex permission profile differs from the reviewed bytes")
    # The filesystem table is rendered directly from PROFILE_FILESYSTEM, so
    # the inline object used by paid ``codex exec`` and the profile parsed by
    # the zero-model ``codex sandbox -P`` can never drift independently.  We
    # intentionally avoid tomllib here because the pre-setup Mila probe must
    # run on the project's supported Python 3.10 floor without dependencies.
    if "sandbox_mode" in text or "sandbox_workspace_write" in text:
        raise ValueError("permission profile cannot compose with legacy sandbox settings")
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile_name": PROFILE_NAME,
        "sha256": profile_sha256(),
        "network_enabled": False,
        "legacy_sandbox_present": False,
    }


def write_profile(path: Path) -> dict[str, Any]:
    """Create the reviewed config exactly once with mode 0600."""

    path = path.resolve()
    if path.exists():
        observed = validate_profile_text(path.read_text(encoding="utf-8"))
        if stat.S_IMODE(path.stat().st_mode) != 0o600:
            raise PermissionError("Codex permission config must have mode 0600")
        return observed
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
        destination.write(PROFILE_TOML)
        destination.flush()
        os.fsync(destination.fileno())
    return validate_profile_text(path.read_text(encoding="utf-8"))


def verify_profile(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Codex permission config must be a regular file")
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise PermissionError("Codex permission config must have mode 0600")
    return validate_profile_text(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write")
    write.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args(argv)
    result = (
        write_profile(args.output)
        if args.command == "write"
        else verify_profile(args.profile)
    )
    print(__import__("json").dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
