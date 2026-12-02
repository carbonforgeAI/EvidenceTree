from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import pytest
import tomllib

import evidence_tree.codex_runner as codex_runner_module
from evidence_tree import Claim, OneSidedHypothesis
from evidence_tree.codex_runner import (
    DEFAULT_FACTORY,
    CodexPermissionProfile,
    StdioMCPServerConfig,
    _assert_hook_chain,
    _final_agent_message,
    _validate_project_hooks,
    build_codex_launch,
    resolve_state_dir,
    reviewed_project_hooks,
    run_codex_smoke,
    run_discovery,
)
from evidence_tree.demo_host import build_host
from examples.async_walkthrough import main as run_async_walkthrough

REPOSITORY = Path(__file__).resolve().parents[1]
CODEX_WORKSPACE = REPOSITORY / "tests" / "fixtures" / "codex_workspace"
INSTALLED_BUNDLED_SYSTEM_SKILLS = (
    "imagegen",
    "openai-docs",
    "plugin-creator",
    "review-agent",
    "skill-creator",
    "skill-installer",
)


def _config_value(command: tuple[str, ...], key: str) -> object:
    prefix = f"{key}="
    for item in command:
        if item.startswith(prefix):
            return json.loads(item.removeprefix(prefix))
    raise AssertionError(f"missing Codex config override: {key}")


def _toml_config_value(command: tuple[str, ...], key: str) -> object:
    prefix = f"{key}="
    for item in command:
        if item.startswith(prefix):
            return tomllib.loads("value=" + item.removeprefix(prefix))["value"]
    raise AssertionError(f"missing Codex config override: {key}")


def _write_reviewed_workspace(path: Path, policy: str = "record") -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    codex_directory = path / ".codex"
    codex_directory.mkdir()
    (codex_directory / "hooks.json").write_text(
        json.dumps(reviewed_project_hooks(policy)), encoding="utf-8"
    )


def _prompt_input_payload(skills_block: str) -> str:
    return json.dumps(
        [
            {
                "type": "message",
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "<skills_instructions>\n"
                            + skills_block
                            + "\n</skills_instructions>"
                        ),
                    }
                ],
            }
        ]
    )


def test_prompt_input_parser_preserves_namespaced_skill_names() -> None:
    block = (
        "## Skills\n### Available skills\n"
        "- evidence-gated-investigation: Investigate. (file: /project/SKILL.md)\n"
        "- browser:control-in-app-browser: Browse. (file: /plugin/SKILL.md)"
    )

    names, observed = codex_runner_module._parse_visible_skill_catalog(
        _prompt_input_payload(block)
    )

    assert names == (
        "evidence-gated-investigation",
        "browser:control-in-app-browser",
    )
    assert observed == block


def test_skill_catalog_preflight_records_exact_entries_without_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    block = (
        "## Skills\n### Available skills\n"
        "- evidence-gated-investigation: Investigate. (file: /project/SKILL.md)"
    )
    executable = tmp_path / "codex"
    executable.write_bytes(b"test-codex")
    launch = codex_runner_module.CodexLaunch(
        command=(
            str(executable),
            "exec",
            "--cd",
            str(tmp_path),
            "--config",
            'skills.config=[{path="/project/SKILL.md",enabled=true}]',
            "prompt",
        ),
        environment={"PATH": "/bin"},
        state_dir=tmp_path / "state",
        skill_config_entries=(("/project/SKILL.md", True),),
    )
    seen: list[object] = []

    def fake_run(command: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        if command == [str(executable), "--version"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="codex-cli 0.test\n", stderr=""
            )
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=_prompt_input_payload(block),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    record = codex_runner_module.inspect_visible_skill_catalog(launch, "Investigate.")

    assert len(seen) == 2
    assert record["visible_skills"] == ["evidence-gated-investigation"]
    assert record["skill_config_entries"] == [
        {"path": "/project/SKILL.md", "enabled": True}
    ]
    assert record["model_request_made"] is False
    assert record["codex_version"] == "codex-cli 0.test"
    assert len(record["skills_block_sha256"]) == 64
    assert len(record["model_launch_command_sha256"]) == 64


def _claim() -> Claim:
    return Claim(
        statement="The candidate saves more than 0.10 J/token on average.",
        population="the declared serving workload",
        endpoint="energy difference (J/token)",
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="less", null_boundary=-0.10),
    )


def test_codex_launch_is_isolated_and_aligns_git_policy(tmp_path: Path) -> None:
    state_dir = tmp_path / "runs" / "persistent"

    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=state_dir,
        git_policy="record",
        codex_bin=sys.executable,
        json_output=True,
    )

    assert launch.command[1] == "exec"
    assert "--ignore-user-config" in launch.command
    assert "--dangerously-bypass-hook-trust" in launch.command
    assert "--json" in launch.command
    sandbox_index = launch.command.index("--sandbox")
    assert launch.command[sandbox_index + 1] == "workspace-write"
    assert any(
        item.startswith("projects={") and 'trust_level = "trusted"' in item
        for item in launch.command
    )
    assert any(
        item.startswith("mcp_servers.evidencetree.args=")
        and '"--git-policy","record"' in item
        for item in launch.command
    )
    assert _config_value(launch.command, "mcp_servers.evidencetree.command") == str(
        Path(sys.executable).absolute()
    )
    assert _config_value(launch.command, "mcp_servers.evidencetree.cwd") == str(
        state_dir.parent
    )
    assert _config_value(launch.command, "mcp_servers.evidencetree.cwd") != str(
        CODEX_WORKSPACE
    )
    mcp_args = _config_value(launch.command, "mcp_servers.evidencetree.args")
    assert isinstance(mcp_args, list)
    assert mcp_args[:4] == ["-I", "-m", "evidence_tree.cli", "mcp"]
    assert "uv" not in mcp_args
    assert _config_value(launch.command, "mcp_servers.evidencetree.disabled_tools") == [
        "finish_run"
    ]
    assert not any(item.startswith("model_reasoning_effort=") for item in launch.command)
    assert not any(item.startswith("model_reasoning_summary=") for item in launch.command)
    assert not any(item.startswith("skills.config=") for item in launch.command)
    assert not any(item.startswith("features.plugins=") for item in launch.command)
    assert launch.skill_config_entries is None
    assert launch.environment["EVIDENCE_TREE_GIT_POLICY"] == "record"
    assert launch.environment["EVIDENCE_TREE_DEMO_RUN_DIR"] == str(state_dir)
    assert launch.environment["EVIDENCE_TREE_RUN_DIR"] == str(state_dir)
    assert launch.environment["EVIDENCE_TREE_STATE_DIR"] == str(state_dir)
    assert launch.environment["EVIDENCE_TREE_PYTHON"] == str(
        Path(sys.executable).absolute()
    )


def test_permission_profile_replaces_legacy_sandbox_flags(tmp_path: Path) -> None:
    profile = codex_runner_module.CodexPermissionProfile(
        name="llmservingsim-investigator",
        filesystem_rules=((":minimal", "read"), ("/workspace", "write")),
        network_enabled=False,
    )
    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        sandbox_mode=None,
        permission_profile=profile,
    )
    assert "--sandbox" not in launch.command
    assert "--ignore-user-config" in launch.command
    assert "-P" not in launch.command
    assert _config_value(launch.command, "default_permissions") == (
        "llmservingsim-investigator"
    )
    assert _toml_config_value(
        launch.command,
        "permissions.llmservingsim-investigator.filesystem",
    ) == {":minimal": "read", "/workspace": "write"}
    assert _config_value(
        launch.command,
        "permissions.llmservingsim-investigator.network.enabled",
    ) is False
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_codex_launch(
            "investigate",
            workspace=CODEX_WORKSPACE,
            state_dir=tmp_path / "other-run",
            codex_bin=sys.executable,
            permission_profile=profile,
            sandbox_mode="read-only",
        )


def test_explicit_skill_allowlist_disables_every_discovered_ambient_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    workspace = repository / "experiment"
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    codex_directory = workspace / ".codex"
    codex_directory.mkdir(parents=True)
    (codex_directory / "hooks.json").write_text(
        json.dumps(reviewed_project_hooks("record")), encoding="utf-8"
    )

    def write_skill(root: Path, name: str) -> Path:
        manifest = root / name / "SKILL.md"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            f"---\nname: {name}\ndescription: Test skill.\n---\n", encoding="utf-8"
        )
        return manifest.resolve()

    allowed = write_skill(workspace / ".agents" / "skills", "allowed-method")
    ancestor = write_skill(repository / ".agents" / "skills", "ancestor-method")
    home = tmp_path / "home"
    codex_home = tmp_path / "codex-home"
    personal = write_skill(codex_home / "skills", "scientific-writing")
    system = write_skill(codex_home / "skills" / ".system", "system-helper")
    home_skill = write_skill(home / ".agents" / "skills", "home-helper")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    launch = build_codex_launch(
        "investigate",
        workspace=workspace,
        state_dir=tmp_path / "state",
        codex_bin=sys.executable,
        allowed_skill_manifests=(allowed,),
        multi_agent_enabled=False,
    )

    entries = _toml_config_value(launch.command, "skills.config")
    assert isinstance(entries, list)
    by_path = {Path(entry["path"]): entry["enabled"] for entry in entries}
    assert by_path == {
        allowed: True,
        ancestor: False,
        personal: False,
        system: False,
        home_skill: False,
        **{
            (codex_home / "skills" / ".system" / name / "SKILL.md").resolve(): False
            for name in INSTALLED_BUNDLED_SYSTEM_SKILLS
        },
    }
    assert launch.skill_config_entries == tuple(
        (entry["path"], entry["enabled"]) for entry in entries
    )
    assert _config_value(launch.command, "features.plugins") is False
    assert _config_value(launch.command, "features.multi_agent") is False


def test_skill_allowlist_follows_symlinked_ambient_skill_without_cycles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repository"
    _write_reviewed_workspace(workspace)
    allowed = workspace / ".agents" / "skills" / "allowed" / "SKILL.md"
    allowed.parent.mkdir(parents=True)
    allowed.write_text(
        "---\nname: allowed\ndescription: Test skill.\n---\n", encoding="utf-8"
    )

    outside_skill = tmp_path / "outside" / "scientific-writing"
    outside_skill.mkdir(parents=True)
    ambient_manifest = outside_skill / "SKILL.md"
    ambient_manifest.write_text(
        "---\nname: scientific-writing\ndescription: Ambient skill.\n---\n",
        encoding="utf-8",
    )
    codex_home = tmp_path / "codex-home"
    skill_root = codex_home / "skills"
    skill_root.mkdir(parents=True)
    (skill_root / "scientific-writing").symlink_to(outside_skill, target_is_directory=True)
    # A linked target can itself point back into a discovery root. The scanner
    # must follow the skill link but terminate on the directory identity cycle.
    (outside_skill / "cycle").symlink_to(skill_root, target_is_directory=True)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    launch = build_codex_launch(
        "investigate",
        workspace=workspace,
        state_dir=tmp_path / "state",
        codex_bin=sys.executable,
        allowed_skill_manifests=(allowed,),
    )

    entries = _toml_config_value(launch.command, "skills.config")
    by_path = {Path(entry["path"]): entry["enabled"] for entry in entries}
    assert by_path[ambient_manifest.resolve()] is False
    assert by_path[allowed.resolve()] is True


def test_skill_allowlist_predeclares_system_skills_for_empty_codex_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repository"
    _write_reviewed_workspace(workspace)
    allowed = workspace / ".agents" / "skills" / "allowed" / "SKILL.md"
    allowed.parent.mkdir(parents=True)
    allowed.write_text(
        "---\nname: allowed\ndescription: Test skill.\n---\n", encoding="utf-8"
    )
    home = tmp_path / "home"
    codex_home = tmp_path / "empty-codex-home"
    home.mkdir()
    codex_home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    launch = build_codex_launch(
        "investigate",
        workspace=workspace,
        state_dir=tmp_path / "state",
        codex_bin=sys.executable,
        allowed_skill_manifests=(allowed,),
    )

    entries = _toml_config_value(launch.command, "skills.config")
    by_path = {Path(entry["path"]): entry["enabled"] for entry in entries}
    expected_system_manifests = {
        (codex_home / "skills" / ".system" / name / "SKILL.md").resolve()
        for name in INSTALLED_BUNDLED_SYSTEM_SKILLS
    }
    assert not (codex_home / "skills").exists()
    assert {path for path in by_path if ".system" in path.parts} == (
        expected_system_manifests
    )
    assert all(by_path[path] is False for path in expected_system_manifests)
    assert by_path[allowed.resolve()] is True


def test_skill_allowlist_fails_closed_when_ambient_root_cannot_be_scanned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repository"
    _write_reviewed_workspace(workspace)
    allowed = workspace / ".agents" / "skills" / "allowed" / "SKILL.md"
    allowed.parent.mkdir(parents=True)
    allowed.write_text(
        "---\nname: allowed\ndescription: Test skill.\n---\n", encoding="utf-8"
    )
    home = tmp_path / "home"
    home.mkdir()
    codex_home = tmp_path / "codex-home"
    ambient_root = codex_home / "skills"
    ambient_root.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    real_scandir = os.scandir

    def denied_scandir(path: str | os.PathLike[str]) -> Iterator[os.DirEntry[str]]:
        if Path(path) == ambient_root:
            raise PermissionError("test denied")
        return real_scandir(path)

    monkeypatch.setattr(codex_runner_module.os, "scandir", denied_scandir)

    with pytest.raises(ValueError, match="cannot scan Codex skill directory"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "state",
            codex_bin=sys.executable,
            allowed_skill_manifests=(allowed,),
        )


def test_skill_allowlist_rejects_missing_or_nonworkspace_manifest(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _write_reviewed_workspace(workspace)
    outside = tmp_path / "outside" / "SKILL.md"
    outside.parent.mkdir()
    outside.write_text("---\nname: outside\ndescription: Test.\n---\n", encoding="utf-8")

    with pytest.raises(ValueError, match="inside the workspace"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "state-one",
            codex_bin=sys.executable,
            allowed_skill_manifests=(outside,),
        )
    with pytest.raises(ValueError, match="not a SKILL.md file"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "state-two",
            codex_bin=sys.executable,
            allowed_skill_manifests=(workspace / ".agents/skills/missing/SKILL.md",),
        )


def test_default_state_is_external_stable_and_workspace_specific(tmp_path: Path) -> None:
    first_workspace = tmp_path / "one" / "experiment"
    second_workspace = tmp_path / "two" / "experiment"
    first_workspace.mkdir(parents=True)
    second_workspace.mkdir(parents=True)

    first = resolve_state_dir(first_workspace, None, new_run=False)
    repeated = resolve_state_dir(first_workspace, None, new_run=False)
    second = resolve_state_dir(second_workspace, None, new_run=False)

    assert first == repeated
    assert first != second
    assert not first.is_relative_to(first_workspace)
    assert first.parts[-1] == "default"
    assert ".evidence-tree" in first.parts


def test_workspace_write_rejects_investigator_writable_state(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _write_reviewed_workspace(workspace)
    with pytest.raises(ValueError, match="authoritative EvidenceTree state"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=workspace / "runs" / "unsafe",
            codex_bin=sys.executable,
        )

    launch = build_codex_launch(
        "investigate",
        workspace=workspace,
        state_dir=workspace / "runs" / "disposable",
        codex_bin=sys.executable,
        allow_writable_state=True,
    )
    assert launch.state_dir.name == "disposable"


def test_workspace_network_access_is_explicit_opt_in(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _write_reviewed_workspace(workspace)
    launch = build_codex_launch(
        "investigate",
        workspace=workspace,
        state_dir=tmp_path / "state",
        codex_bin=sys.executable,
        sandbox_network_access=True,
    )
    assert _config_value(launch.command, "sandbox_workspace_write.network_access") is True
    with pytest.raises(ValueError, match="requires workspace-write"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "other-state",
            codex_bin=sys.executable,
            sandbox_mode="read-only",
            sandbox_network_access=True,
        )


def test_permission_profile_is_exact_inline_config_without_legacy_sandbox(
    tmp_path: Path,
) -> None:
    profile = CodexPermissionProfile(
        name="servingsim-investigator",
        description="Contained ServingSim investigator.",
        filesystem_rules=(
            (":root", "deny"),
            (":minimal", "read"),
            ("/workspace", "write"),
            ("/provider", "deny"),
        ),
    )

    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        sandbox_mode=None,
        permission_profile=profile,
        model_context_window=196_608,
        model_auto_compact_token_limit=163_840,
    )

    assert "--sandbox" not in launch.command
    assert "-P" not in launch.command
    assert "--ignore-user-config" in launch.command
    assert "--strict-config" in launch.command
    assert _config_value(launch.command, "default_permissions") == profile.name
    assert _toml_config_value(launch.command, f"permissions.{profile.name}.filesystem") == {
        ":minimal": "read",
        ":root": "deny",
        "/provider": "deny",
        "/workspace": "write",
    }
    assert (
        _config_value(
            launch.command,
            f"permissions.{profile.name}.network.enabled",
        )
        is False
    )
    assert (
        _config_value(launch.command, f"permissions.{profile.name}.description")
        == "Contained ServingSim investigator."
    )
    assert _config_value(launch.command, "model_context_window") == 196_608
    assert _config_value(launch.command, "model_auto_compact_token_limit") == 163_840
    assert not any(item.startswith("sandbox_workspace_write.") for item in launch.command)


def test_permission_profile_is_mutually_exclusive_with_legacy_sandbox(
    tmp_path: Path,
) -> None:
    profile = CodexPermissionProfile(
        name="servingsim-investigator",
        filesystem_rules=((":minimal", "read"),),
    )

    with pytest.raises(ValueError, match="mutually exclusive"):
        build_codex_launch(
            "investigate",
            workspace=CODEX_WORKSPACE,
            state_dir=tmp_path / "run",
            codex_bin=sys.executable,
            permission_profile=profile,
        )
    with pytest.raises(ValueError, match="legacy sandbox network"):
        build_codex_launch(
            "investigate",
            workspace=CODEX_WORKSPACE,
            state_dir=tmp_path / "other-run",
            codex_bin=sys.executable,
            sandbox_mode=None,
            permission_profile=profile,
            sandbox_network_access=True,
        )


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"filesystem_rules": (("relative", "read"),)},
            ValueError,
            "filesystem paths",
        ),
        (
            {"filesystem_rules": ((":minimal", "execute"),)},
            ValueError,
            "filesystem access",
        ),
        (
            {
                "filesystem_rules": (
                    (":minimal", "read"),
                    (":minimal", "deny"),
                )
            },
            ValueError,
            "duplicate",
        ),
        (
            {
                "filesystem_rules": ((":minimal", "read"),),
                "network_enabled": True,
            },
            ValueError,
            "network must remain disabled",
        ),
    ],
)
def test_permission_profile_rejects_unreviewable_rules(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        CodexPermissionProfile(name="test-profile", **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("context_window", "compact_limit", "error", "message"),
    [
        (196_608, None, ValueError, "specified together"),
        (None, 163_840, ValueError, "specified together"),
        (196_608, 196_608, ValueError, "below the context window"),
        (196_608, 200_000, ValueError, "below the context window"),
        (196_608, True, TypeError, "must be an integer"),
        (0, -1, ValueError, "must be positive"),
    ],
)
def test_context_overrides_are_validated_as_one_bounded_pair(
    tmp_path: Path,
    context_window: object,
    compact_limit: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        build_codex_launch(
            "investigate",
            workspace=CODEX_WORKSPACE,
            state_dir=tmp_path / "run",
            codex_bin=sys.executable,
            model_context_window=context_window,  # type: ignore[arg-type]
            model_auto_compact_token_limit=compact_limit,  # type: ignore[arg-type]
        )


def test_reasoning_effort_is_an_explicit_codex_override(tmp_path: Path) -> None:
    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        reasoning_effort="high",
        reasoning_summary="concise",
    )

    assert _config_value(launch.command, "model_reasoning_effort") == "high"
    assert _config_value(launch.command, "model_reasoning_summary") == "concise"


def test_mcp_environment_is_not_inherited_by_the_investigator(tmp_path: Path) -> None:
    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        mcp_environment={"TRUSTED_PROVIDER_PATH": "/private/provider"},
        investigator_environment={"PUBLIC_CLIENT_HANDLE": "episode-public"},
    )

    assert (
        _config_value(launch.command, "mcp_servers.evidencetree.env.TRUSTED_PROVIDER_PATH")
        == "/private/provider"
    )
    assert "TRUSTED_PROVIDER_PATH" not in launch.environment
    assert launch.environment["PUBLIC_CLIENT_HANDLE"] == "episode-public"
    assert not any(
        item.startswith("mcp_servers.evidencetree.env.PUBLIC_CLIENT_HANDLE=")
        for item in launch.command
    )


def test_additional_stdio_mcp_is_required_private_and_needs_no_network(
    tmp_path: Path,
) -> None:
    server_cwd = tmp_path / "trusted-lab"
    server_cwd.mkdir()
    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        additional_mcp_servers={
            "carbonforge_lab": StdioMCPServerConfig(
                command=sys.executable,
                args=("-I", "-m", "carbonforge_minilab_host.lab_mcp"),
                cwd=server_cwd,
                environment={"LAB_PRIVATE_STATE": "/private/lab"},
            )
        },
    )

    prefix = "mcp_servers.carbonforge_lab"
    assert _config_value(launch.command, f"{prefix}.command") == sys.executable
    assert _config_value(launch.command, f"{prefix}.args") == [
        "-I",
        "-m",
        "carbonforge_minilab_host.lab_mcp",
    ]
    assert _config_value(launch.command, f"{prefix}.cwd") == str(server_cwd)
    assert _config_value(launch.command, f"{prefix}.required") is True
    assert (
        _config_value(launch.command, f"{prefix}.env.LAB_PRIVATE_STATE") == "/private/lab"
    )
    assert "LAB_PRIVATE_STATE" not in launch.environment
    assert not any(
        item.startswith("sandbox_workspace_write.network_access=")
        for item in launch.command
    )


def test_additional_stdio_mcp_rejects_collisions_and_writable_cwd(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    _write_reviewed_workspace(workspace)
    config = StdioMCPServerConfig(
        command=sys.executable,
        args=("-m", "example"),
        cwd=workspace,
    )
    with pytest.raises(ValueError, match="cannot replace evidencetree"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "run-one",
            codex_bin=sys.executable,
            additional_mcp_servers={"evidencetree": config},
        )
    with pytest.raises(ValueError, match="outside the investigator-writable"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "run-two",
            codex_bin=sys.executable,
            additional_mcp_servers={"lab": config},
        )


def test_runner_can_hide_generic_evidencetree_tools_for_domain_facade(
    tmp_path: Path,
) -> None:
    hidden = {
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
    launch = build_codex_launch(
        "investigate through the domain facade",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        disabled_evidencetree_tools=sorted(hidden),
    )

    assert set(
        _config_value(launch.command, "mcp_servers.evidencetree.disabled_tools")
    ) == hidden


def test_runner_rejects_unknown_disabled_evidencetree_tool(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown core EvidenceTree tools"):
        build_codex_launch(
            "investigate",
            workspace=CODEX_WORKSPACE,
            state_dir=tmp_path / "run",
            codex_bin=sys.executable,
            disabled_evidencetree_tools=("raw_confirmation_rows",),
        )


def test_investigator_does_not_inherit_trusted_python_or_uv_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trusted_bin = str(Path(sys.executable).absolute().parent)
    monkeypatch.setenv("PATH", os.pathsep.join((trusted_bin, "/usr/bin", "/bin")))
    monkeypatch.setenv("PYTHONHOME", "/trusted/python-home")
    monkeypatch.setenv("PYTHONPATH", "/trusted/provider")
    monkeypatch.setenv("VIRTUAL_ENV", "/trusted/venv")
    monkeypatch.setenv("UV_RUN_RECURSION_DEPTH", "2")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/trusted/venv")
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
    )

    assert launch.command[0] == sys.executable
    assert launch.environment["PATH"] == os.pathsep.join(("/usr/bin", "/bin"))
    assert "PYTHONHOME" not in launch.environment
    assert "PYTHONPATH" not in launch.environment
    assert "VIRTUAL_ENV" not in launch.environment
    assert not any(key.startswith("UV_") for key in launch.environment)


def test_explicit_investigator_python_environment_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/trusted/provider")
    monkeypatch.setenv("VIRTUAL_ENV", "/trusted/venv")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/trusted/venv")
    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        investigator_environment={
            "PATH": "/public/tools:/usr/bin:/bin",
            "PYTHONPATH": "/public/client",
            "VIRTUAL_ENV": "/public/.venv",
            "UV_PROJECT_ENVIRONMENT": "/public/.venv",
        },
    )

    assert launch.environment["PATH"] == "/public/tools:/usr/bin:/bin"
    assert launch.environment["PYTHONPATH"] == "/public/client"
    assert launch.environment["VIRTUAL_ENV"] == "/public/.venv"
    assert launch.environment["UV_PROJECT_ENVIRONMENT"] == "/public/.venv"


def test_project_config_requires_explicit_trust(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _write_reviewed_workspace(workspace)
    config = workspace / ".codex" / "config.toml"
    config.write_text('model = "example"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="project Codex config"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "state",
            codex_bin=sys.executable,
        )
    launch = build_codex_launch(
        "investigate",
        workspace=workspace,
        state_dir=tmp_path / "state",
        codex_bin=sys.executable,
        trust_project_config=True,
    )
    assert launch.state_dir == (tmp_path / "state").resolve()


def test_ancestor_codex_hooks_are_never_trusted_implicitly(tmp_path: Path) -> None:
    root = tmp_path / "repository"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    ancestor_codex = root / ".codex"
    ancestor_codex.mkdir()
    (ancestor_codex / "hooks.json").write_text("{}", encoding="utf-8")
    workspace = root / "nested" / "workspace"
    (workspace / ".codex").mkdir(parents=True)
    (workspace / ".codex" / "hooks.json").write_text(
        json.dumps(reviewed_project_hooks("record")), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="ancestor Codex hooks"):
        build_codex_launch(
            "investigate",
            workspace=workspace,
            state_dir=tmp_path / "state",
            codex_bin=sys.executable,
        )


def test_hooks_are_an_explicit_project_opt_in() -> None:
    assert not (REPOSITORY / ".codex" / "hooks.json").exists()
    fixture = CODEX_WORKSPACE / ".codex" / "hooks.json"
    assert json.loads(fixture.read_text()) == reviewed_project_hooks("record")
    _validate_project_hooks(fixture)
    template = REPOSITORY / ".codex" / "hooks.json.example"
    assert json.loads(template.read_text()) == reviewed_project_hooks("require-clean")
    _validate_project_hooks(template)


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("hooks", "PreToolUse", 0, "matcher"), "^changed$"),
        (("hooks", "PreToolUse", 0, "event"), "PreToolUse"),
        (("hooks", "PreToolUse", 0, "hooks", 0, "type"), "prompt"),
        (("hooks", "PreToolUse", 0, "hooks", 0, "timeout"), 31),
        (("hooks", "PreToolUse", 0, "hooks", 0, "extra"), True),
        (("hooks", "PostToolUse", 0, "matcher"), "^changed$"),
    ],
)
def test_unattended_hook_trust_rejects_every_structural_change(
    tmp_path: Path, path: tuple[object, ...], replacement: object
) -> None:
    hooks = deepcopy(reviewed_project_hooks("require-clean"))
    target: object = hooks
    for component in path[:-1]:
        target = target[component]  # type: ignore[index]
    target[path[-1]] = replacement  # type: ignore[index]
    destination = tmp_path / "hooks.json"
    destination.write_text(json.dumps(hooks), encoding="utf-8")

    with pytest.raises(ValueError, match="differ structurally"):
        _validate_project_hooks(destination)


def test_unattended_hook_trust_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    destination = tmp_path / "hooks.json"
    destination.write_text('{"hooks":{},"hooks":{}}', encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate JSON key"):
        _validate_project_hooks(destination)


def test_finish_run_can_only_be_enabled_explicitly(tmp_path: Path) -> None:
    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=sys.executable,
        allow_finish_run=True,
    )
    assert not any(
        item.startswith("mcp_servers.evidencetree.disabled_tools=")
        for item in launch.command
    )


def test_runner_rejects_unrestricted_sandbox(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported Codex sandbox"):
        build_codex_launch(
            "investigate",
            workspace=CODEX_WORKSPACE,
            state_dir=tmp_path / "run",
            codex_bin=sys.executable,
            sandbox_mode="danger-full-access",
        )


def test_mcp_interpreter_preserves_virtual_environment_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_python = sys.executable
    shim = tmp_path / "venv" / "bin" / "python"
    shim.parent.mkdir(parents=True)
    shim.symlink_to(original_python)
    monkeypatch.setattr(codex_runner_module.sys, "executable", str(shim))

    launch = build_codex_launch(
        "investigate",
        workspace=CODEX_WORKSPACE,
        state_dir=tmp_path / "run",
        codex_bin=original_python,
    )

    assert _config_value(launch.command, "mcp_servers.evidencetree.command") == str(
        shim.absolute()
    )


def test_current_environment_can_import_cli_in_isolated_mode() -> None:
    completed = subprocess.run(
        [sys.executable, "-I", "-m", "evidence_tree.cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_demo_host_resumes_an_active_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "persistent" / "run"
    monkeypatch.setenv("EVIDENCE_TREE_RUN_DIR", str(run_dir))
    monkeypatch.delenv("EVIDENCE_TREE_DEMO_RUN_DIR", raising=False)
    first = build_host().tree
    prepared = first.request_verification(_claim(), resource_id="demo/held-out-v1")
    assert prepared.ok and prepared.verification_id is not None
    first.activate(prepared.verification_id)
    partial = first.collect(prepared.verification_id, max_observations=2)
    assert partial.state.value == "active"
    first.close()

    resumed = build_host().tree
    try:
        restored = resumed.status(prepared.verification_id)
        assert restored.state.value == "active"
        assert restored.observations == 2
        finished = resumed.collect(prepared.verification_id)
        assert finished.state.value in {"supported", "inconclusive"}
    finally:
        resumed.close()


def test_hook_cli_traces_and_denies_malformed_pre_input(tmp_path: Path) -> None:
    trace = tmp_path / "hooks.jsonl"
    environment = dict(os.environ)
    environment["EVIDENCE_TREE_HOOK_TRACE"] = str(trace)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "evidence_tree.codex_hooks",
            "pre-tool-use",
            "--git-policy",
            "record",
        ],
        input="{",
        text=True,
        capture_output=True,
        check=False,
        env=environment,
    )
    assert completed.returncode == 0
    output = json.loads(completed.stdout)
    assert output["hookSpecificOutput"]["hookEventName"] == "PreToolUse"
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"
    (receipt,) = [json.loads(line) for line in trace.read_text().splitlines()]
    assert receipt["command"] == "pre-tool-use"
    assert receipt["blocked"] is True
    assert receipt["tool_input"] == {}


def test_hook_trace_records_only_smoke_control_fields(tmp_path: Path) -> None:
    trace = tmp_path / "hooks.jsonl"
    environment = dict(os.environ)
    environment["EVIDENCE_TREE_HOOK_TRACE"] = str(trace)
    payload = {
        "tool_name": "mcp__evidencetree__collect_verification",
        "tool_input": {
            "verification_id": "v-test",
            "max_observations": 2,
            "provider_secret": "must-not-be-recorded",
        },
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "evidence_tree.codex_hooks",
            "pre-tool-use",
            "--git-policy",
            "off",
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
        env=environment,
    )
    assert completed.returncode == 0
    receipt = json.loads(trace.read_text())
    assert receipt["tool_input"] == {
        "verification_id": "v-test",
        "max_observations": 2,
    }
    assert "must-not-be-recorded" not in trace.read_text()


def test_smoke_trace_requires_ordered_bounded_terminal_and_audit_calls() -> None:
    def receipt(
        command: str,
        tool: str,
        *,
        tool_input: dict[str, object] | None = None,
        result: dict[str, object] | None = None,
    ) -> dict[str, object]:
        value: dict[str, object] = {
            "command": command,
            "tool_name": f"mcp__evidencetree__{tool}",
            "tool_input": tool_input or {},
            "blocked": False,
        }
        if result is not None:
            value["result"] = result
        return value

    records = [
        receipt("post-tool-use", "list_resources", result={"ok": True}),
        receipt("pre-tool-use", "request_verification"),
        receipt("post-tool-use", "request_verification", result={"ok": True}),
        receipt("pre-tool-use", "activate_verification"),
        receipt("post-tool-use", "activate_verification", result={"ok": True}),
        receipt(
            "pre-tool-use",
            "collect_verification",
            tool_input={"max_observations": 2},
        ),
        receipt(
            "post-tool-use",
            "collect_verification",
            result={"ok": True, "state": "active", "observations": 2},
        ),
        receipt("pre-tool-use", "collect_verification"),
        receipt(
            "post-tool-use",
            "collect_verification",
            result={"ok": True, "state": "supported", "observations": 6},
        ),
        receipt("post-tool-use", "get_verification", result={"ok": True}),
        receipt("post-tool-use", "get_state", result={"ok": True}),
        receipt(
            "post-tool-use",
            "verify_ledger",
            result={"ok": True, "verified": True},
        ),
    ]
    _assert_hook_chain(records)

    wrong_batch = deepcopy(records)
    wrong_batch[5]["tool_input"] = {"max_observations": 25}
    with pytest.raises(RuntimeError, match="collect_verification"):
        _assert_hook_chain(wrong_batch)


def test_smoke_sentinel_must_be_in_the_final_agent_message() -> None:
    prompt_echo = json.dumps(
        {
            "type": "item.completed",
            "item": {"type": "user_message", "text": "EVIDENCETREE_SMOKE_OK"},
        }
    )
    final = json.dumps(
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": "done\nEVIDENCETREE_SMOKE_OK"},
        }
    )
    assert _final_agent_message(prompt_echo) is None
    assert _final_agent_message(f"{prompt_echo}\n{final}\n") == (
        "done\nEVIDENCETREE_SMOKE_OK"
    )


def test_discovery_times_out_instead_of_hanging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = subprocess.run

    def time_out(*args: object, **kwargs: object) -> None:
        command = args[0]
        if isinstance(command, list) and command[:1] == ["git"] and "rev-parse" in command:
            return real_run(*args, **kwargs)  # type: ignore[return-value]
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", time_out)
    with pytest.raises(RuntimeError, match="7-second timeout"):
        run_discovery(
            "investigate",
            workspace=CODEX_WORKSPACE,
            state_dir=tmp_path / "run",
            codex_bin=sys.executable,
            timeout_seconds=7,
        )


def test_transcript_tee_is_append_only_and_returns_child_status(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "visible.txt"
    transcript.write_bytes(b"earlier invocation\n")
    command = (
        sys.executable,
        "-c",
        (
            "import os; "
            "os.write(1, b'visible stdout\\n'); "
            "os.write(2, b'visible stderr\\n'); "
            "raise SystemExit(7)"
        ),
    )

    returncode = codex_runner_module._run_and_tee(
        command,
        environment=dict(os.environ),
        transcript_path=transcript,
        timeout_seconds=5,
    )

    assert returncode == 7
    assert transcript.read_bytes() == (
        b"earlier invocation\nvisible stdout\nvisible stderr\n"
    )


def test_transcript_tee_kills_a_timed_out_child_and_keeps_emitted_bytes(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "visible.txt"
    command = (
        sys.executable,
        "-c",
        "import os, time; os.write(1, b'started\\n'); time.sleep(2)",
    )

    with pytest.raises(subprocess.TimeoutExpired):
        codex_runner_module._run_and_tee(
            command,
            environment=dict(os.environ),
            transcript_path=transcript,
            timeout_seconds=0.05,
        )

    assert transcript.read_bytes() == b"started\n"


def test_async_walkthrough_preserves_previous_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logdir = tmp_path / "walkthroughs"
    run_async_walkthrough(logdir)
    first_runs = {path.parent for path in logdir.glob("*/manifest.json")}
    run_async_walkthrough(logdir)
    second_runs = {path.parent for path in logdir.glob("*/manifest.json")}
    capsys.readouterr()

    assert len(first_runs) == 1
    assert len(second_runs) == 2
    assert first_runs < second_runs


@pytest.mark.live_codex
@pytest.mark.skipif(
    os.environ.get("EVIDENCE_TREE_RUN_LIVE_CODEX") != "1",
    reason="set EVIDENCE_TREE_RUN_LIVE_CODEX=1 to spend a live Codex invocation",
)
def test_live_codex_hooks_mcp_ledger_chain() -> None:
    result = run_codex_smoke(workspace=CODEX_WORKSPACE)
    assert result["ok"] is True
    assert result["restart_resume_verified"] is True
    assert result["verification"]["verified"] is True
    assert DEFAULT_FACTORY == "evidence_tree.demo_host:build_host"
