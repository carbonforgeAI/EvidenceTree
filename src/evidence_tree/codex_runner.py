"""One-command Codex + EvidenceTree orchestration and live smoke testing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evidence_tree.events import make_run_id
from evidence_tree.mcp_server import load_host
from evidence_tree.replay import load_snapshot, verify_run

DEFAULT_FACTORY = "evidence_tree.demo_host:build_host"
DEFAULT_CODEX_TIMEOUT_SECONDS = 30 * 60
# Codex materializes these embedded system skills under CODEX_HOME on first use.
# Predeclaring their eventual paths is necessary because launch construction can
# run before that materialization. Keep this inventory synchronized with the
# pinned/installed Codex distribution when upgrading it.
_BUNDLED_SYSTEM_SKILL_NAMES = (
    "imagegen",
    "openai-docs",
    "plugin-creator",
    "review-agent",
    "skill-creator",
    "skill-installer",
)
_PRE_HOOK_MATCHER = (
    "^mcp__evidencetree__(request_verification|activate_verification|collect_verification)$"
)
_POST_HOOK_MATCHER = (
    "^mcp__evidencetree__(request_verification|activate_verification|"
    "collect_verification|cancel_verification|finish_run|list_resources|"
    "get_state|get_verification|verify_ledger)$"
)
_POST_HOOK_COMMAND = (
    '"${EVIDENCE_TREE_PYTHON:?EVIDENCE_TREE_PYTHON is required}" '
    "-I -m evidence_tree.codex_hooks post-tool-use"
)
DEFAULT_PROMPT = (
    "Act as a scientific investigator. Inspect the available EvidenceTree resources "
    "and current family state, formulate a precise testable claim that matches a "
    "resource, and use the EvidenceTree request -> activate -> collect protocol for "
    "all confirmatory evidence. Continue until the verification closes or evidence "
    "is exhausted. Verify the ledger before reporting. Do not call finish_run, so a "
    "later invocation can resume this statistical family. Clearly separate supported, "
    "inconclusive, and exploratory conclusions."
)
SMOKE_PROMPT = (
    "Run the EvidenceTree integration smoke test. Use only the evidencetree MCP tools "
    "for evidence. Call list_resources, then request_verification for resource "
    "demo/held-out-v1 with statement 'The candidate saves more than 0.10 J/token on "
    "average.', population 'the declared serving workload', endpoint 'energy "
    "difference (J/token)', estimand mean, a one_sided hypothesis with direction less "
    "and null_boundary -0.10. Activate the returned verification. First collect exactly "
    "two observations using max_observations=2. Next call collect_verification with "
    "max_observations omitted so that it drains to a terminal state. Call "
    "get_verification, then get_state, then verify_ledger. Do not call finish_run and "
    "do not use shell commands. End your response with EVIDENCETREE_SMOKE_OK."
)


@dataclass(frozen=True)
class CodexLaunch:
    command: tuple[str, ...]
    environment: dict[str, str]
    state_dir: Path
    skill_config_entries: tuple[tuple[str, bool], ...] | None = None


@dataclass(frozen=True)
class CodexPermissionProfile:
    """Exact least-privilege policy passed to Codex through CLI config.

    Permission profiles are intentionally opt-in. Callers must also set
    ``sandbox_mode=None`` because Codex permission profiles and the legacy
    ``--sandbox`` policy do not compose.
    """

    name: str
    filesystem_rules: tuple[tuple[str, str], ...]
    description: str | None = None
    network_enabled: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", self.name) is None
        ):
            raise ValueError(
                "permission profile name must be 1-64 ASCII letters, digits, "
                "underscores, or hyphens and start with a letter"
            )
        if self.description is not None and (
            not isinstance(self.description, str)
            or not self.description
            or "\0" in self.description
        ):
            raise ValueError("permission profile description must be nonempty text")
        if not isinstance(self.network_enabled, bool):
            raise TypeError("permission profile network_enabled must be a boolean")
        if self.network_enabled:
            raise ValueError("Codex permission profile network must remain disabled")
        if not isinstance(self.filesystem_rules, tuple) or not self.filesystem_rules:
            raise TypeError("permission profile filesystem_rules must be a nonempty tuple")
        normalized: list[tuple[str, str]] = []
        seen: set[str] = set()
        special_paths = {
            ":root",
            ":minimal",
            ":workspace_roots",
            ":tmpdir",
            ":slash_tmp",
        }
        for item in self.filesystem_rules:
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or not all(isinstance(value, str) for value in item)
            ):
                raise TypeError(
                    "permission profile filesystem rules must be (path, access) tuples"
                )
            rule_path, access = item
            if (
                not rule_path
                or "\0" in rule_path
                or "\n" in rule_path
                or "\r" in rule_path
                or not (
                    rule_path in special_paths
                    or rule_path.startswith("/")
                    or rule_path.startswith("~/")
                )
            ):
                raise ValueError(
                    "permission profile filesystem paths must be supported Codex "
                    "special paths, absolute paths, or home-relative paths"
                )
            if access not in {"read", "write", "deny"}:
                raise ValueError(
                    "permission profile filesystem access must be read, write, or deny"
                )
            if rule_path in seen:
                raise ValueError(
                    f"duplicate permission profile filesystem path: {rule_path}"
                )
            seen.add(rule_path)
            normalized.append((rule_path, access))
        object.__setattr__(self, "filesystem_rules", tuple(sorted(normalized)))


@dataclass(frozen=True)
class StdioMCPServerConfig:
    """Trusted configuration for one additional required stdio MCP server."""

    command: str
    args: tuple[str, ...]
    cwd: str | Path
    environment: Mapping[str, str] | None = None
    startup_timeout_seconds: int = 20
    tool_timeout_seconds: int = 600

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command or "\0" in self.command:
            raise ValueError("additional MCP command must be a nonempty string")
        if not isinstance(self.args, tuple) or any(
            not isinstance(item, str) or "\0" in item for item in self.args
        ):
            raise TypeError("additional MCP args must be a tuple of strings")
        if not isinstance(self.cwd, (str, Path)):
            raise TypeError("additional MCP cwd must be a path")
        if self.environment is not None and not isinstance(self.environment, Mapping):
            raise TypeError("additional MCP environment must be a mapping")
        for name, value in (
            ("startup_timeout_seconds", self.startup_timeout_seconds),
            ("tool_timeout_seconds", self.tool_timeout_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"additional MCP {name} must be a positive integer")


def _investigator_base_environment(trusted_python: str) -> dict[str, str]:
    """Copy ambient OS state without inheriting the trusted Python project."""

    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"}
        and not key.startswith("UV_")
    }
    path = environment.get("PATH")
    if path is not None:
        trusted_bin = os.path.normcase(
            os.path.abspath(os.path.expanduser(str(Path(trusted_python).parent)))
        )
        entries = []
        for entry in path.split(os.pathsep):
            if not entry:
                continue
            normalized = os.path.normcase(os.path.abspath(os.path.expanduser(entry)))
            if normalized != trusted_bin:
                entries.append(entry)
        environment["PATH"] = os.pathsep.join(entries)
    return environment


def _toml(value: object) -> str:
    """Encode the strings, arrays, and scalars used in CLI config overrides."""

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _skill_config_toml(entries: Sequence[tuple[Path, bool]]) -> str:
    """Encode the inline-table array required by Codex skill overrides."""

    encoded = []
    for path, enabled in entries:
        encoded.append(
            "{path="
            + _toml(str(path))
            + ",enabled="
            + ("true" if enabled else "false")
            + "}"
        )
    return "[" + ",".join(encoded) + "]"


def _permission_filesystem_toml(profile: CodexPermissionProfile) -> str:
    """Encode one direct-path filesystem map as a TOML inline table."""

    return (
        "{"
        + ",".join(
            _toml(path) + "=" + _toml(access) for path, access in profile.filesystem_rules
        )
        + "}"
    )


def _parse_visible_skill_catalog(stdout: str) -> tuple[tuple[str, ...], str]:
    """Extract the exact model-visible skill catalog from ``debug prompt-input``."""

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as error:
        raise ValueError("prompt-input output is not valid JSON") from error
    if not isinstance(payload, list):
        raise ValueError("prompt-input output must be a JSON array")
    texts: list[str] = []
    for item in payload:
        if (
            not isinstance(item, dict)
            or item.get("type") != "message"
            or item.get("role") != "developer"
        ):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        texts.extend(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "input_text"
            and isinstance(block.get("text"), str)
        )
    matches = [
        match.group(1)
        for value in texts
        for match in re.finditer(
            r"<skills_instructions>\s*(.*?)\s*</skills_instructions>",
            value,
            re.DOTALL,
        )
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one skills block, found {len(matches)}")
    skills_block = matches[0]
    marker = "### Available skills"
    if marker not in skills_block:
        raise ValueError("skills block lacks Available skills section")
    catalog = skills_block.split(marker, 1)[1]
    names: list[str] = []
    for line in catalog.splitlines():
        if line.startswith("### "):
            break
        if not line.startswith("- "):
            continue
        name, separator, _description = line[2:].partition(": ")
        if not separator or not name:
            raise ValueError(f"malformed skill entry: {line!r}")
        names.append(name)
    return tuple(names), skills_block


def inspect_visible_skill_catalog(
    launch: CodexLaunch,
    prompt: str,
    *,
    timeout_seconds: float = 30,
) -> dict[str, Any]:
    """Render and attest the skill catalog locally without making a model call."""

    if launch.skill_config_entries is None:
        raise ValueError("skill-catalog inspection requires an explicit skill allowlist")
    skill_overrides = [item for item in launch.command if item.startswith("skills.config=")]
    if len(skill_overrides) != 1:
        raise ValueError(
            f"expected one skills.config override, found {len(skill_overrides)}"
        )
    try:
        cd_index = launch.command.index("--cd")
        workspace = launch.command[cd_index + 1]
    except (ValueError, IndexError) as error:
        raise ValueError("Codex launch lacks a workspace --cd argument") from error
    command = [
        launch.command[0],
        "--cd",
        workspace,
        "-c",
        "features.plugins=false",
        "-c",
        skill_overrides[0],
        "debug",
        "prompt-input",
        prompt,
    ]
    completed = subprocess.run(
        command,
        env=launch.environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Codex skill-catalog preflight failed: "
            + (completed.stderr.strip() or f"exit {completed.returncode}")
        )
    names, skills_block = _parse_visible_skill_catalog(completed.stdout)
    executable = Path(launch.command[0]).expanduser().resolve()
    version = subprocess.run(
        [str(executable), "--version"],
        env=launch.environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if version.returncode != 0:
        raise RuntimeError(
            "Codex version preflight failed: "
            + (version.stderr.strip() or f"exit {version.returncode}")
        )
    return {
        "schema_version": "evidence-tree.codex-skill-catalog.v1",
        "visible_skills": list(names),
        "skills_block_sha256": hashlib.sha256(skills_block.encode()).hexdigest(),
        "skill_config_entries": [
            {"path": path, "enabled": enabled}
            for path, enabled in launch.skill_config_entries
        ],
        "skill_config_entries_sha256": hashlib.sha256(
            json.dumps(
                launch.skill_config_entries,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        "debug_command_sha256": hashlib.sha256(
            json.dumps(command, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(),
        "model_launch_command_sha256": hashlib.sha256(
            json.dumps(
                launch.command,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "codex_executable": str(executable),
        "codex_executable_sha256": (
            hashlib.sha256(executable.read_bytes()).hexdigest()
            if executable.is_file()
            else None
        ),
        "codex_version": version.stdout.strip(),
        "model_request_made": False,
    }


def _skill_manifests_below(root: Path) -> set[Path]:
    """Return canonical manifests, following skill-directory links without cycles."""

    try:
        root_status = root.stat()
    except FileNotFoundError:
        return set()
    except OSError as error:
        raise ValueError(f"cannot inspect Codex skill root {root}: {error}") from error
    if not stat.S_ISDIR(root_status.st_mode):
        return set()

    manifests: set[Path] = set()
    pending = [root]
    visited_directories: set[tuple[int, int]] = set()
    while pending:
        directory = pending.pop()
        try:
            status = directory.stat()
        except OSError as error:
            raise ValueError(
                f"cannot inspect Codex skill directory {directory}: {error}"
            ) from error
        identity = (status.st_dev, status.st_ino)
        if identity in visited_directories:
            continue
        visited_directories.add(identity)

        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    try:
                        if entry.name == "SKILL.md":
                            if entry.is_file(follow_symlinks=True):
                                manifests.add(path.resolve())
                            continue
                        if entry.is_dir(follow_symlinks=True):
                            pending.append(path)
                    except OSError as error:
                        raise ValueError(
                            f"cannot inspect Codex skill entry {path}: {error}"
                        ) from error
                    except RuntimeError as error:
                        raise ValueError(
                            f"cannot resolve Codex skill manifest {path}: {error}"
                        ) from error
        except OSError as error:
            raise ValueError(
                f"cannot scan Codex skill directory {directory}: {error}"
            ) from error
    return manifests


def _bundled_system_skill_manifests(codex_home: Path) -> set[Path]:
    """Return system-skill paths Codex may create after the pre-launch scan."""

    system_root = codex_home / "skills" / ".system"
    manifests: set[Path] = set()
    for name in _BUNDLED_SYSTEM_SKILL_NAMES:
        path = system_root / name / "SKILL.md"
        try:
            manifests.add(path.resolve())
        except (OSError, RuntimeError) as error:
            raise ValueError(
                f"cannot resolve bundled Codex skill manifest {path}: {error}"
            ) from error
    return manifests


def _isolated_skill_entries(
    workspace: Path,
    project_scope: Sequence[Path],
    allowed_skill_manifests: Sequence[str | Path],
    environment: Mapping[str, str],
) -> tuple[tuple[Path, bool], ...]:
    """Build an exact local-skill allowlist while preserving the auth home."""

    workspace_skill_root = (workspace / ".agents" / "skills").resolve()
    allowed: set[Path] = set()
    for raw_path in allowed_skill_manifests:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = workspace / path
        path = path.resolve()
        if path.name != "SKILL.md" or not path.is_file():
            raise ValueError(f"allowed skill manifest is not a SKILL.md file: {path}")
        if not path.is_relative_to(workspace_skill_root):
            raise ValueError(
                "allowed skill manifests must be inside the workspace's "
                f".agents/skills directory: {path}"
            )
        allowed.add(path)
    if len(allowed) != len(allowed_skill_manifests):
        raise ValueError("allowed skill manifests must be unique")

    home = Path(environment.get("HOME", str(Path.home()))).expanduser()
    codex_home = Path(environment.get("CODEX_HOME", str(home / ".codex"))).expanduser()
    roots = {
        codex_home / "skills",
        home / ".agents" / "skills",
        Path("/etc/codex/skills"),
        *(directory / ".agents" / "skills" for directory in project_scope),
    }
    discovered: set[Path] = set()
    for root in roots:
        discovered.update(_skill_manifests_below(root))
    discovered.update(_bundled_system_skill_manifests(codex_home))
    discovered.update(allowed)
    return tuple((path, path in allowed) for path in sorted(discovered))


def reviewed_project_hooks(default_policy: str) -> dict[str, Any]:
    """Return the complete hook document the unattended runner will trust."""

    if default_policy not in {"record", "require-clean"}:
        raise ValueError("reviewed hook policy must be 'record' or 'require-clean'")
    pre_command = (
        '"${EVIDENCE_TREE_PYTHON:?EVIDENCE_TREE_PYTHON is required}" '
        "-I -m evidence_tree.codex_hooks "
        "pre-tool-use --git-policy "
        f'"${{EVIDENCE_TREE_GIT_POLICY:-{default_policy}}}" --ignore '
        '"${EVIDENCE_TREE_STATE_DIR:-.evidence-tree-state}"'
    )
    return {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": _PRE_HOOK_MATCHER,
                    "hooks": [
                        {
                            "type": "command",
                            "command": pre_command,
                            "timeout": 30,
                            "statusMessage": "Checking EvidenceTree checkpoint",
                        }
                    ],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": _POST_HOOK_MATCHER,
                    "hooks": [
                        {
                            "type": "command",
                            "command": _POST_HOOK_COMMAND,
                            "timeout": 30,
                            "statusMessage": "Verifying EvidenceTree ledger",
                        }
                    ],
                }
            ],
        }
    }


REVIEWED_PROJECT_HOOKS = tuple(
    reviewed_project_hooks(policy) for policy in ("record", "require-clean")
)


def resolve_state_dir(
    workspace: str | Path,
    state_dir: str | Path | None,
    *,
    new_run: bool,
) -> Path:
    workspace = Path(workspace).expanduser().resolve()
    if state_dir is None:
        slug = (
            "".join(
                character if character.isalnum() or character in "._-" else "-"
                for character in workspace.name
            ).strip(".-")
            or "workspace"
        )
        digest = hashlib.sha256(str(workspace).encode("utf-8")).hexdigest()[:12]
        base = Path.home() / ".evidence-tree" / "runs" / f"{slug}-{digest}" / "default"
    else:
        base = Path(state_dir).expanduser()
    if not base.is_absolute():
        base = workspace / base
    base = base.resolve()
    if new_run:
        return base.parent / make_run_id()
    return base


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key in project hooks: {key!r}")
        value[key] = item
    return value


def _validate_project_hooks(path: Path) -> None:
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicate_keys,
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot load project hooks {path}: {error}") from error
    if raw not in REVIEWED_PROJECT_HOOKS:
        raise ValueError(
            "project hooks differ structurally from the runner's reviewed "
            "EvidenceTree definitions"
        )


def _codex_project_scope(workspace: Path) -> tuple[Path, ...]:
    """Return Git-root-to-workspace directories whose Codex files can stack."""

    try:
        completed = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"cannot determine the workspace Git root: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "not inside a Git repository"
        raise ValueError(f"cannot determine the workspace Git root: {detail}")
    git_root = Path(completed.stdout.strip()).resolve()
    try:
        relative = workspace.relative_to(git_root)
    except ValueError as error:
        raise ValueError(
            f"Codex workspace {workspace} is outside its reported Git root {git_root}"
        ) from error
    scope = [git_root]
    current = git_root
    for component in relative.parts:
        current = current / component
        scope.append(current)
    return tuple(scope)


def build_codex_launch(
    prompt: str,
    *,
    workspace: str | Path,
    state_dir: str | Path,
    git_policy: str = "record",
    factory: str = DEFAULT_FACTORY,
    codex_bin: str = "codex",
    model: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_summary: str | None = None,
    model_context_window: int | None = None,
    model_auto_compact_token_limit: int | None = None,
    json_output: bool = False,
    hook_trace: str | Path | None = None,
    allow_finish_run: bool = False,
    disabled_evidencetree_tools: Sequence[str] | None = None,
    sandbox_mode: str | None = "workspace-write",
    permission_profile: CodexPermissionProfile | None = None,
    trust_project_config: bool = False,
    allow_writable_state: bool = False,
    mcp_environment: Mapping[str, str] | None = None,
    additional_mcp_servers: Mapping[str, StdioMCPServerConfig] | None = None,
    investigator_environment: Mapping[str, str] | None = None,
    allowed_skill_manifests: Sequence[str | Path] | None = None,
    multi_agent_enabled: bool | None = None,
    sandbox_network_access: bool = False,
) -> CodexLaunch:
    """Build an isolated, non-interactive Codex invocation."""

    if git_policy not in {"off", "record", "require-clean"}:
        raise ValueError(f"unknown Git policy: {git_policy!r}")
    if sandbox_mode not in {None, "read-only", "workspace-write"}:
        raise ValueError(f"unsupported Codex sandbox mode: {sandbox_mode!r}")
    if permission_profile is not None and not isinstance(
        permission_profile, CodexPermissionProfile
    ):
        raise TypeError("permission_profile must be a CodexPermissionProfile")
    if permission_profile is None and sandbox_mode is None:
        raise ValueError("Codex launch requires a sandbox mode or permission profile")
    if permission_profile is not None and sandbox_mode is not None:
        raise ValueError(
            "Codex permission profiles are mutually exclusive with legacy --sandbox; "
            "set sandbox_mode=None"
        )
    if permission_profile is not None and sandbox_network_access:
        raise ValueError(
            "permission-profile network policy cannot use legacy sandbox network access"
        )
    if sandbox_network_access and sandbox_mode != "workspace-write":
        raise ValueError("sandbox network access requires workspace-write mode")
    context_values = (model_context_window, model_auto_compact_token_limit)
    if (context_values[0] is None) != (context_values[1] is None):
        raise ValueError(
            "model context window and auto-compact limit must be specified together"
        )
    for name, value in zip(
        ("model_context_window", "model_auto_compact_token_limit"),
        context_values,
        strict=True,
    ):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise TypeError(f"{name} must be an integer")
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive")
    if (
        model_context_window is not None
        and model_auto_compact_token_limit is not None
        and model_auto_compact_token_limit >= model_context_window
    ):
        raise ValueError("model auto-compact limit must be below the context window")
    workspace_path = Path(workspace).expanduser().resolve()
    state_path = Path(state_dir).expanduser().resolve()
    state_is_in_workspace = state_path.is_relative_to(workspace_path)
    if (
        (sandbox_mode == "workspace-write" or permission_profile is not None)
        and state_is_in_workspace
        and not allow_writable_state
    ):
        raise ValueError(
            "workspace-write would expose the authoritative EvidenceTree state "
            f"to the investigator: {state_path}; choose an external --state-dir "
            "or pass --allow-writable-state for a disposable demo"
        )
    executable = shutil.which(codex_bin) if not Path(codex_bin).is_file() else codex_bin
    if executable is None:
        raise FileNotFoundError(f"Codex CLI not found: {codex_bin}")
    project_scope = _codex_project_scope(workspace_path)
    hooks = workspace_path / ".codex" / "hooks.json"
    if not hooks.is_file():
        raise FileNotFoundError(f"missing project hooks: {hooks}")
    _validate_project_hooks(hooks)
    ancestor_hooks = [
        directory / ".codex" / "hooks.json"
        for directory in project_scope[:-1]
        if (directory / ".codex" / "hooks.json").exists()
    ]
    if ancestor_hooks:
        raise ValueError(
            "ancestor Codex hooks would stack with the reviewed workspace hooks: "
            + ", ".join(str(path) for path in ancestor_hooks)
        )
    project_configs = [
        directory / ".codex" / "config.toml"
        for directory in project_scope
        if (directory / ".codex" / "config.toml").exists()
    ]
    if project_configs and not trust_project_config:
        raise ValueError(
            "project Codex config exists but was not trusted: "
            + ", ".join(str(path) for path in project_configs)
            + "; review every file and pass --trust-project-config to include them"
        )
    if permission_profile is not None and project_configs:
        raise ValueError(
            "permission-profile launches require project config to be absent so it "
            "cannot add legacy sandbox settings or change the reviewed profile"
        )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve a virtual-environment shim. Resolving its symlink can select the
    # base interpreter, where EvidenceTree or its MCP extra is not installed.
    python_executable = str(Path(sys.executable).absolute())
    environment = _investigator_base_environment(python_executable)
    environment.update(investigator_environment or {})
    # Do not import a custom host from the investigator-writable workspace. A
    # production factory must be installed in this Python environment (the
    # packaged demo is); the MCP working directory is therefore the trusted
    # state parent rather than ``workspace_path``.
    mcp_working_directory = str(state_path.parent)
    mcp_args = [
        "-I",
        "-m",
        "evidence_tree.cli",
        "mcp",
        "--factory",
        factory,
        "--workspace",
        str(workspace_path),
        "--git-policy",
        git_policy,
    ]
    overrides: list[tuple[str, object]] = [
        ("mcp_servers.evidencetree.command", python_executable),
        ("mcp_servers.evidencetree.args", mcp_args),
        ("mcp_servers.evidencetree.cwd", mcp_working_directory),
        ("mcp_servers.evidencetree.required", True),
        ("mcp_servers.evidencetree.default_tools_approval_mode", "approve"),
        ("mcp_servers.evidencetree.startup_timeout_sec", 20),
        ("mcp_servers.evidencetree.tool_timeout_sec", 600),
        (
            "mcp_servers.evidencetree.env.EVIDENCE_TREE_DEMO_RUN_DIR",
            str(state_path),
        ),
        (
            "mcp_servers.evidencetree.env.EVIDENCE_TREE_RUN_DIR",
            str(state_path),
        ),
    ]
    if reasoning_effort is not None:
        overrides.append(("model_reasoning_effort", reasoning_effort))
    if reasoning_summary is not None:
        overrides.append(("model_reasoning_summary", reasoning_summary))
    if model_context_window is not None:
        overrides.extend(
            (
                ("model_context_window", model_context_window),
                (
                    "model_auto_compact_token_limit",
                    model_auto_compact_token_limit,
                ),
            )
        )
    if multi_agent_enabled is not None:
        overrides.append(("features.multi_agent", multi_agent_enabled))
    skill_config_toml: str | None = None
    normalized_skill_entries: tuple[tuple[str, bool], ...] | None = None
    if allowed_skill_manifests is not None:
        skill_entries = _isolated_skill_entries(
            workspace_path,
            project_scope,
            allowed_skill_manifests,
            environment,
        )
        skill_config_toml = _skill_config_toml(skill_entries)
        normalized_skill_entries = tuple(
            (str(path), enabled) for path, enabled in skill_entries
        )
        overrides.append(("features.plugins", False))
    reserved_environment = {
        "EVIDENCE_TREE_DEMO_RUN_DIR",
        "EVIDENCE_TREE_RUN_DIR",
        "EVIDENCE_TREE_STATE_DIR",
        "EVIDENCE_TREE_PYTHON",
    }
    for key, value in sorted((mcp_environment or {}).items()):
        if (
            not isinstance(key, str)
            or not key
            or not key.isascii()
            or not key.replace("_", "A").isalnum()
            or key.upper() != key
        ):
            raise ValueError("MCP environment keys must use uppercase ASCII names")
        if not isinstance(value, str):
            raise TypeError("MCP environment values must be strings")
        if key in reserved_environment:
            raise ValueError(f"MCP environment key {key} is reserved by the runner")
        overrides.append((f"mcp_servers.evidencetree.env.{key}", value))
    for server_name, server in sorted((additional_mcp_servers or {}).items()):
        if (
            not isinstance(server_name, str)
            or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", server_name) is None
        ):
            raise ValueError(
                "additional MCP server names must be 1-64 ASCII letters, digits, "
                "underscores, or hyphens and start with a letter"
            )
        if server_name == "evidencetree":
            raise ValueError("additional MCP server cannot replace evidencetree")
        if not isinstance(server, StdioMCPServerConfig):
            raise TypeError(
                "additional MCP server values must be StdioMCPServerConfig objects"
            )
        server_cwd = Path(server.cwd).expanduser().resolve()
        if not server_cwd.is_dir():
            raise ValueError(f"additional MCP cwd is not a directory: {server_cwd}")
        if server_cwd.is_relative_to(workspace_path):
            raise ValueError(
                "additional MCP cwd must be outside the investigator-writable workspace"
            )
        prefix = f"mcp_servers.{server_name}"
        overrides.extend(
            (
                (f"{prefix}.command", server.command),
                (f"{prefix}.args", list(server.args)),
                (f"{prefix}.cwd", str(server_cwd)),
                (f"{prefix}.required", True),
                (f"{prefix}.default_tools_approval_mode", "approve"),
                (f"{prefix}.startup_timeout_sec", server.startup_timeout_seconds),
                (f"{prefix}.tool_timeout_sec", server.tool_timeout_seconds),
            )
        )
        for key, value in sorted((server.environment or {}).items()):
            if (
                not isinstance(key, str)
                or not key
                or not key.isascii()
                or not key.replace("_", "A").isalnum()
                or key.upper() != key
            ):
                raise ValueError(
                    "additional MCP environment keys must use uppercase ASCII names"
                )
            if not isinstance(value, str) or "\0" in value:
                raise TypeError("additional MCP environment values must be strings")
            overrides.append((f"{prefix}.env.{key}", value))
    for key, value in sorted((investigator_environment or {}).items()):
        if (
            not isinstance(key, str)
            or not key
            or not key.isascii()
            or not key.replace("_", "A").isalnum()
            or key.upper() != key
        ):
            raise ValueError("investigator environment keys must use uppercase ASCII names")
        if not isinstance(value, str):
            raise TypeError("investigator environment values must be strings")
        if key in reserved_environment or key == "EVIDENCE_TREE_GIT_POLICY":
            raise ValueError(
                f"investigator environment key {key} is reserved by the runner"
            )
    core_tool_names = {
        "list_resources",
        "get_state",
        "request_verification",
        "activate_verification",
        "collect_verification",
        "get_verification",
        "cancel_verification",
        "finish_run",
        "verify_ledger",
    }
    if disabled_evidencetree_tools is None:
        disabled_core_tools = set()
    else:
        if isinstance(disabled_evidencetree_tools, (str, bytes)) or any(
            not isinstance(item, str) for item in disabled_evidencetree_tools
        ):
            raise TypeError("disabled_evidencetree_tools must be a sequence of strings")
        disabled_core_tools = set(disabled_evidencetree_tools)
        unknown_core_tools = disabled_core_tools - core_tool_names
        if unknown_core_tools:
            raise ValueError(
                "unknown core EvidenceTree tools: "
                + ", ".join(sorted(unknown_core_tools))
            )
    if not allow_finish_run:
        disabled_core_tools.add("finish_run")
    if disabled_core_tools:
        overrides.append(
            ("mcp_servers.evidencetree.disabled_tools", sorted(disabled_core_tools))
        )
    if sandbox_network_access:
        overrides.append(("sandbox_workspace_write.network_access", True))
    command = [
        str(executable),
        "exec",
        "--ignore-user-config",
        "--strict-config",
        "--dangerously-bypass-hook-trust",
        "--ephemeral",
        "--cd",
        str(workspace_path),
    ]
    if sandbox_mode is not None:
        command[5:5] = ["--sandbox", sandbox_mode]
    command.extend(
        (
            "--config",
            "projects={ " + _toml(str(workspace_path)) + ' = { trust_level = "trusted" } }',
        )
    )
    if permission_profile is not None:
        command.extend(
            (
                "--config",
                f"default_permissions={_toml(permission_profile.name)}",
                "--config",
                (
                    f"permissions.{permission_profile.name}.filesystem="
                    + _permission_filesystem_toml(permission_profile)
                ),
                "--config",
                f"permissions.{permission_profile.name}.network.enabled=false",
            )
        )
        if permission_profile.description is not None:
            command.extend(
                (
                    "--config",
                    (
                        f"permissions.{permission_profile.name}.description="
                        + _toml(permission_profile.description)
                    ),
                )
            )
    for key, value in overrides:
        command.extend(("--config", f"{key}={_toml(value)}"))
    if skill_config_toml is not None:
        command.extend(("--config", f"skills.config={skill_config_toml}"))
    if model is not None:
        command.extend(("--model", model))
    if json_output:
        command.append("--json")
    command.append(prompt)
    environment["EVIDENCE_TREE_GIT_POLICY"] = git_policy
    environment["EVIDENCE_TREE_DEMO_RUN_DIR"] = str(state_path)
    environment["EVIDENCE_TREE_RUN_DIR"] = str(state_path)
    environment["EVIDENCE_TREE_STATE_DIR"] = str(state_path)
    environment["EVIDENCE_TREE_PYTHON"] = python_executable
    # MCP-only values can contain provider paths or credentials and must not be
    # inherited by the investigator. Public client values are an explicit,
    # separate capability surface.
    environment.update(investigator_environment or {})
    if hook_trace is not None:
        trace_path = Path(hook_trace).expanduser().resolve()
        environment["EVIDENCE_TREE_HOOK_TRACE"] = str(trace_path)
    return CodexLaunch(
        tuple(command),
        environment,
        state_path,
        skill_config_entries=normalized_skill_entries,
    )


def run_discovery(
    prompt: str = DEFAULT_PROMPT,
    *,
    timeout_seconds: float = DEFAULT_CODEX_TIMEOUT_SECONDS,
    transcript_path: str | Path | None = None,
    skill_catalog_record_path: str | Path | None = None,
    expected_visible_skills: Sequence[str] | None = None,
    **kwargs: Any,
) -> int:
    """Run Codex and optionally preserve its combined visible byte stream.

    An existing transcript is only appended to, so a resumed invocation cannot
    truncate earlier output. No synthetic separators are inserted into the raw
    byte stream.
    """

    launch = build_codex_launch(prompt, **kwargs)
    if launch.state_dir.exists():
        if not (launch.state_dir / "manifest.json").is_file():
            raise ValueError(
                f"state directory exists without a manifest: {launch.state_dir}"
            )
        if load_snapshot(launch.state_dir).finished:
            raise ValueError(f"run is already finished: {launch.state_dir}; use --new-run")
    if expected_visible_skills is not None and skill_catalog_record_path is None:
        raise ValueError("expected_visible_skills requires a skill_catalog_record_path")
    if skill_catalog_record_path is not None:
        catalog = inspect_visible_skill_catalog(launch, prompt)
        expected = (
            None if expected_visible_skills is None else list(expected_visible_skills)
        )
        catalog["expected_visible_skills"] = expected
        catalog["matches_expected"] = (
            None if expected is None else catalog["visible_skills"] == expected
        )
        catalog_path = Path(skill_catalog_record_path).expanduser().resolve()
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_text(
            json.dumps(catalog, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        if catalog["matches_expected"] is False:
            raise RuntimeError(
                "Codex model-visible skill catalog differs from the expected catalog: "
                f"{catalog['visible_skills']!r}"
            )
    try:
        if transcript_path is None:
            completed = subprocess.run(
                launch.command,
                env=launch.environment,
                check=False,
                timeout=timeout_seconds,
            )
            return completed.returncode
        return _run_and_tee(
            launch.command,
            environment=launch.environment,
            transcript_path=Path(transcript_path).expanduser().resolve(),
            timeout_seconds=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"codex exec exceeded the {timeout_seconds:g}-second timeout"
        ) from error


def _write_visible_bytes(chunk: bytes) -> None:
    binary = getattr(sys.stdout, "buffer", None)
    if binary is not None:
        binary.write(chunk)
        binary.flush()
    else:
        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
        sys.stdout.flush()


def _run_and_tee(
    command: tuple[str, ...],
    *,
    environment: Mapping[str, str],
    transcript_path: Path,
    timeout_seconds: float,
) -> int:
    """Stream combined child output while appending its exact bytes to disk."""

    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        command,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    errors: list[BaseException] = []

    def pump() -> None:
        try:
            assert process.stdout is not None
            with transcript_path.open("ab") as destination:
                while True:
                    chunk = process.stdout.read1(64 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)
                    destination.flush()
                    _write_visible_bytes(chunk)
        except BaseException as error:  # propagate writer and display failures
            errors.append(error)

    reader = threading.Thread(target=pump, name="codex-visible-output", daemon=True)
    reader.start()
    try:
        returncode = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        reader.join()
        raise
    reader.join()
    if errors:
        raise RuntimeError("failed to preserve the Codex transcript") from errors[0]
    return returncode


def _read_trace(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if isinstance(raw, dict):
            records.append(raw)
    return records


def _final_agent_message(jsonl: str) -> str | None:
    """Return the last completed agent message from ``codex exec --json``."""

    messages: list[str] = []
    for line in jsonl.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        item = event.get("item")
        if (
            event.get("type") == "item.completed"
            and isinstance(item, dict)
            and item.get("type") == "agent_message"
            and isinstance(item.get("text"), str)
        ):
            messages.append(item["text"])
    return messages[-1] if messages else None


def _assert_hook_chain(records: list[dict[str, Any]]) -> None:
    blocked = [record for record in records if record.get("blocked") is True]
    if blocked:
        raise RuntimeError(f"Codex hooks blocked the smoke test: {blocked}")

    def find(
        start: int,
        command: str,
        tool: str,
        predicate: Any | None = None,
    ) -> int:
        tool_name = f"mcp__evidencetree__{tool}"
        for index in range(start, len(records)):
            record = records[index]
            if record.get("command") != command or record.get("tool_name") != tool_name:
                continue
            if predicate is None or predicate(record):
                return index
        raise RuntimeError(
            "Codex hook trace is missing an ordered "
            f"{command} receipt for {tool} after record {start}"
        )

    cursor = (
        find(
            0,
            "post-tool-use",
            "list_resources",
            lambda record: record.get("result", {}).get("ok") is True,
        )
        + 1
    )
    for tool in ("request_verification", "activate_verification"):
        cursor = find(cursor, "pre-tool-use", tool) + 1
        cursor = (
            find(
                cursor,
                "post-tool-use",
                tool,
                lambda record: record.get("result", {}).get("ok") is True,
            )
            + 1
        )

    first_collect_pre = find(
        cursor,
        "pre-tool-use",
        "collect_verification",
        lambda record: record.get("tool_input", {}).get("max_observations") == 2,
    )
    first_collect_post = find(
        first_collect_pre + 1,
        "post-tool-use",
        "collect_verification",
        lambda record: (
            record.get("result", {}).get("ok") is True
            and record.get("result", {}).get("state") == "active"
            and record.get("result", {}).get("observations") == 2
        ),
    )
    terminal_collect_pre = find(
        first_collect_post + 1,
        "pre-tool-use",
        "collect_verification",
        lambda record: record.get("tool_input", {}).get("max_observations") is None,
    )
    terminal_collect_post = find(
        terminal_collect_pre + 1,
        "post-tool-use",
        "collect_verification",
        lambda record: (
            record.get("result", {}).get("ok") is True
            and record.get("result", {}).get("state") in {"supported", "inconclusive"}
        ),
    )
    verification_post = find(
        terminal_collect_post + 1,
        "post-tool-use",
        "get_verification",
        lambda record: record.get("result", {}).get("ok") is True,
    )
    state_post = find(
        verification_post + 1,
        "post-tool-use",
        "get_state",
        lambda record: record.get("result", {}).get("ok") is True,
    )
    find(
        state_post + 1,
        "post-tool-use",
        "verify_ledger",
        lambda record: (
            record.get("result", {}).get("ok") is True
            and record.get("result", {}).get("verified") is True
        ),
    )


def _assert_smoke_snapshot(report: dict[str, Any], snapshot: Any) -> None:
    expected_counts = {
        "verifications": 1,
        "claims": 1,
        "observations": 6,
        "finished": False,
        "verified": True,
    }
    mismatches = {
        key: {"expected": expected, "observed": report.get(key)}
        for key, expected in expected_counts.items()
        if report.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"unexpected smoke ledger summary: {mismatches}")
    if snapshot.active_verification_ids:
        raise RuntimeError(
            f"smoke verification remained active: {list(snapshot.active_verification_ids)}"
        )
    (verification,) = snapshot.verifications.values()
    if verification.state not in {"supported", "inconclusive"}:
        raise RuntimeError(
            f"smoke verification did not reach a terminal state: {verification.state}"
        )
    if verification.plan.get("resource_id") != "demo/held-out-v1":
        raise RuntimeError("smoke verification used the wrong confirmation resource")
    claim = verification.compiled.get("claim")
    expected_claim = {
        "statement": "The candidate saves more than 0.10 J/token on average.",
        "population": "the declared serving workload",
        "endpoint": "energy difference (J/token)",
        "estimand": "mean",
        "hypothesis": {
            "kind": "one_sided",
            "direction": "less",
            "null_boundary": -0.10,
        },
    }
    if not isinstance(claim, dict) or any(
        claim.get(key) != value for key, value in expected_claim.items()
    ):
        raise RuntimeError("smoke verification compiled a different scientific claim")


def run_codex_smoke(
    *,
    workspace: str | Path,
    state_dir: str | Path | None = None,
    codex_bin: str = "codex",
    model: str | None = None,
    timeout_seconds: float = DEFAULT_CODEX_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Exercise Codex -> hooks -> MCP -> service -> ledger -> hooks."""

    workspace_path = Path(workspace).expanduser().resolve()
    if state_dir is None:
        state_path = workspace_path / "runs" / "codex-smoke" / make_run_id()
    else:
        state_path = Path(state_dir).expanduser()
        if not state_path.is_absolute():
            state_path = workspace_path / state_path
        state_path = state_path.resolve()
    trace_path = state_path / "codex-hooks.jsonl"
    if state_path.exists() or trace_path.exists():
        raise FileExistsError(f"smoke-test destination already exists: {state_path}")
    launch = build_codex_launch(
        SMOKE_PROMPT,
        workspace=workspace_path,
        state_dir=state_path,
        git_policy="record",
        codex_bin=codex_bin,
        model=model,
        json_output=True,
        hook_trace=trace_path,
        sandbox_mode="read-only",
        trust_project_config=False,
    )
    try:
        completed = subprocess.run(
            launch.command,
            env=launch.environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"codex smoke test exceeded the {timeout_seconds:g}-second timeout"
        ) from error
    if completed.stdout:
        sys.stdout.write(completed.stdout)
    if completed.stderr:
        sys.stderr.write(completed.stderr)
    if completed.returncode != 0:
        raise RuntimeError(f"codex exec failed with status {completed.returncode}")
    final_message = _final_agent_message(completed.stdout)
    if final_message is None or not final_message.rstrip().endswith(
        "EVIDENCETREE_SMOKE_OK"
    ):
        raise RuntimeError(
            "Codex final agent message did not end with EVIDENCETREE_SMOKE_OK"
        )
    report = verify_run(state_path)
    snapshot = load_snapshot(state_path)
    _assert_smoke_snapshot(report, snapshot)
    records = _read_trace(trace_path)
    _assert_hook_chain(records)

    run_directory_variables = (
        "EVIDENCE_TREE_RUN_DIR",
        "EVIDENCE_TREE_DEMO_RUN_DIR",
    )
    previous = {name: os.environ.get(name) for name in run_directory_variables}
    for name in run_directory_variables:
        os.environ[name] = str(state_path)
    try:
        resumed = load_host(DEFAULT_FACTORY)
        try:
            if resumed.tree.run_id != report["run_id"]:
                raise RuntimeError("the demo factory did not resume the same run")
        finally:
            resumed.tree.close()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    return {
        "ok": True,
        "run_dir": str(state_path),
        "hook_trace": str(trace_path),
        "codex_events": len(completed.stdout.splitlines()),
        "hook_receipts": len(records),
        "verification": report,
        "active_verifications": list(snapshot.active_verification_ids),
        "restart_resume_verified": True,
    }
