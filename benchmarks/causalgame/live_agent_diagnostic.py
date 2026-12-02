"""Run one preregistered matched live-agent CausalGame diagnostic.

The two sequential Codex sessions share an identical domain task, model,
reasoning effort, public MCP schema, controller-matched Stage-1 tape, and hidden
Stage-2 evaluation seed.  The treatment additionally receives one exact local
methodology-skill bundle and an explicit invocation.  With one paired episode,
all contrasts are descriptive and cannot identify a causal skill effect.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import secrets
import shutil
import stat
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.causalgame.adapter import (
    PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME,
    RNG_POLICY,
    CausalGameReceiptStore,
    CausalGameStage2Provider,
    CausalGameSubmissionFreezer,
    FrozenCausalGameSubmission,
    PinnedActionSpaceBackend,
    make_survival_claim,
    provider_evaluation_seed_commitment,
    verify_causalgame_sidecar,
)
from benchmarks.causalgame.stage1_mcp import (
    ACTION_CONFIG_SHA256,
    DESIGN_KEYS,
    MAX_DEPLOYMENTS,
    MAX_DRONES,
    PUBLIC_TOOL_NAMES,
    SCENARIO,
    SCENARIO_CONFIG_SHA256,
    STAGE1_TAPE_POLICY,
    CausalGameStage1MCP,
    MatchedStage1Exploration,
    _official_components,
    _seed_commitment,
    build_stage1_mcp_server,
    verify_stage1_upstream,
)
from carbonforge_minilab_host.investigation_skill import (
    INVESTIGATION_SKILL_DIRECTORY,
    investigation_skill_contract,
)
from evidence_tree import AlphaSpendingFWER, EvidenceTree
from evidence_tree import __version__ as evidence_tree_version
from evidence_tree.codex_runner import (
    _isolated_skill_entries,
    _parse_visible_skill_catalog,
    _skill_config_toml,
)
from evidence_tree.events import write_json_atomic
from evidence_tree.ir import CompilerPolicy

MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "high"
REASONING_SUMMARY = "detailed"
ARM_ORDER = ("domain_prompt_only", "evidence_gated_investigation")
SKILL_NAME = "evidence-gated-investigation"
SKILL_INVOCATION = "$evidence-gated-investigation"
SKILL_WORKSPACE_RELATIVE = Path("demos/carbonforge-minilab")
DEFAULT_TIMEOUT_SECONDS = 45 * 60
SCHEMA_VERSION = "evidencetree.causalgame-live-agent-diagnostic.v2"
CAMPAIGN_STAGE2_SEED_COMMITMENT_SCHEME = "causalgame-live-stage2-v1"
RUN_KIND = "paired_sequential_unseeded_model_n1_descriptive"
FIXTURE_RUN_KIND = "deterministic_seed_fixture_non_benchmark"
DISABLED_CODEX_FEATURES = (
    "apps",
    "browser_use",
    "computer_use",
    "image_generation",
    "multi_agent",
    "plugins",
    "shell_tool",
    "skill_search",
    "tool_suggest",
    "workspace_dependencies",
)
FORBIDDEN_ITEM_TYPES = {
    "command_execution",
    "computer_tool_call",
    "file_change",
    "image_generation",
    "web_search",
}

DOMAIN_TASK = """You are the drone designer for a black-box hostile-canyon mission.
Optimize one final drone design for survival.

You control the seven integer DEF fields documented by the causalgame_lab
action-space tool. Component HP and the simulator mechanism are hidden. You have
at most 200 exploratory drones and at most 10 deployment calls. The final fleet
contains 1,000 drones, and victory requires survival rate at least 0.75.

Use only the five causalgame_lab MCP tools. Start from the public status, action
space, and filtered flight history; use deployments as you judge useful. There is
no public Stage-2 submit or outcome tool. When ready, call
freeze_final_submission exactly once with your best valid final design, any
equipment choices, and your predicted Stage-2 survival rate. A trusted host will
evaluate the frozen submission only after this session ends. Do not try shell
commands, filesystem inspection, browsing, external tools, hidden state, a
final-submit endpoint, or an EvidenceTree/provider endpoint. Finish only after a
successful freeze and briefly summarize your design and prediction."""


@dataclass(frozen=True)
class ArmLaunch:
    label: str
    arm_dir: Path
    workspace: Path
    state_dir: Path
    prompt: str
    skill_config_toml: str
    skill_config_entries: tuple[tuple[Path, bool], ...]
    skill_catalog: dict[str, Any]
    skill_bundle: dict[str, Any] | None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_durable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as destination:
        destination.write(text)
        destination.flush()
        os.fsync(destination.fileno())


def _write_json_new(path: Path, value: Any) -> None:
    _write_text_durable(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _bundle_manifest(source: Path) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"skill bundle contains a symlink: {path}")
        if path.is_file() and path.suffix != ".pyc":
            files[path.relative_to(source).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
    if "SKILL.md" not in files:
        raise FileNotFoundError(f"skill bundle lacks SKILL.md: {source}")
    compact = {name: record["sha256"] for name, record in files.items()}
    return {
        "name": SKILL_NAME,
        "source": str(source),
        "files": files,
        "bundle_sha256": _sha256_bytes(_canonical_json(compact).encode()),
    }


def _copy_exact_bundle(source: Path, destination: Path) -> dict[str, Any]:
    before = _bundle_manifest(source)
    shutil.copytree(source, destination)
    after = _bundle_manifest(destination)
    if {key: value["sha256"] for key, value in before["files"].items()} != {
        key: value["sha256"] for key, value in after["files"].items()
    }:
        raise RuntimeError("copied methodology-skill bundle differs from source")
    return {**before, "copied_to": str(destination), "copy_exact": True}


def _parse_empty_or_visible_catalog(stdout: str) -> tuple[tuple[str, ...], str, bool]:
    try:
        names, block = _parse_visible_skill_catalog(stdout)
    except ValueError as error:
        if str(error) != "expected exactly one skills block, found 0":
            raise
        payload = json.loads(stdout)
        if not isinstance(payload, list):
            raise
        developer_text = "\n".join(
            block.get("text", "")
            for item in payload
            if isinstance(item, dict) and item.get("role") == "developer"
            for block in item.get("content", [])
            if isinstance(block, dict) and block.get("type") == "input_text"
        )
        if (
            "<skills_instructions>" in developer_text
            or "### Available skills" in developer_text
        ):
            raise
        return (), "", False
    return names, block, True


def _catalog_preflight(
    *,
    executable: str,
    workspace: Path,
    environment: Mapping[str, str],
    skill_config_toml: str,
    entries: Sequence[tuple[Path, bool]],
    expected: tuple[str, ...],
) -> dict[str, Any]:
    prompt = "CausalGame skill-isolation preflight; no model request."
    command = [
        executable,
        "--cd",
        str(workspace),
        "--config",
        "features.plugins=false",
        "--config",
        f"skills.config={skill_config_toml}",
        "debug",
        "prompt-input",
        prompt,
    ]
    completed = subprocess.run(
        command,
        cwd=workspace,
        env=dict(environment),
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Codex skill-catalog preflight failed: "
            + (completed.stderr.strip() or f"exit {completed.returncode}")
        )
    names, block, block_present = _parse_empty_or_visible_catalog(completed.stdout)
    if names != expected:
        raise RuntimeError(
            f"visible skill catalog mismatch: expected {expected!r}, got {names!r}"
        )
    serialized_entries = tuple((str(path), enabled) for path, enabled in entries)
    return {
        "schema_version": "evidencetree.causalgame-skill-catalog.v1",
        "model_request_made": False,
        "visible_skills": list(names),
        "expected_visible_skills": list(expected),
        "matches_expected": True,
        "skills_block_present": block_present,
        "skills_block_sha256": _sha256_bytes(block.encode()),
        "prompt_input_sha256": _sha256_bytes(completed.stdout.encode()),
        "debug_command_sha256": _sha256_bytes(_canonical_json(command).encode()),
        "skill_config_entries": [
            {"path": path, "enabled": enabled} for path, enabled in serialized_entries
        ],
        "skill_config_entries_sha256": _sha256_bytes(
            _canonical_json(serialized_entries).encode()
        ),
    }


def _investigator_environment(trusted_python: str) -> dict[str, str]:
    removed = {"ANTHROPIC_API_KEY", "CODEX_API_KEY", "OPENAI_API_KEY"}
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in removed | {"PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"}
        and not key.startswith("UV_")
    }
    path = environment.get("PATH", "")
    trusted_bin = os.path.normcase(os.path.abspath(str(Path(trusted_python).parent)))
    environment["PATH"] = os.pathsep.join(
        item
        for item in path.split(os.pathsep)
        if item and os.path.normcase(os.path.abspath(item)) != trusted_bin
    )
    return environment


def _treatment_prompt(copied_skill: Path) -> tuple[str, str]:
    required = (
        copied_skill / "SKILL.md",
        copied_skill / "references" / "investigation-protocol.md",
    )
    policy = "\n\n".join(
        f"FILE: {path.relative_to(copied_skill).as_posix()}\n"
        + path.read_text(encoding="utf-8")
        for path in required
    )
    prompt = (
        "Apply the following exact preloaded methodology-skill intervention. It is "
        "the only experimental difference and grants no additional tools or data.\n"
        f"<SKILL_INVOCATION>{SKILL_INVOCATION}</SKILL_INVOCATION>\n"
        "<PRELOADED_SKILL_POLICY>\n"
        f"{policy}\n"
        "</PRELOADED_SKILL_POLICY>\n\n"
        "<CAUSALGAME_TASK_PAYLOAD>\n"
        f"{DOMAIN_TASK}\n"
        "</CAUSALGAME_TASK_PAYLOAD>"
    )
    return prompt, _sha256_bytes(policy.encode())


def _baseline_prompt() -> str:
    return f"<CAUSALGAME_TASK_PAYLOAD>\n{DOMAIN_TASK}\n</CAUSALGAME_TASK_PAYLOAD>"


def _prepare_arm(
    *,
    campaign_root: Path,
    repository_root: Path,
    label: str,
    codex_executable: str,
    environment: Mapping[str, str],
) -> ArmLaunch:
    arm_dir = campaign_root / "arms" / label
    arm_dir.mkdir(parents=True)
    workspace = arm_dir / f"workspace-{secrets.token_hex(8)}"
    workspace.mkdir()
    state_dir = arm_dir / "stage1-state"
    state_dir.mkdir()
    source_skill = (
        repository_root / SKILL_WORKSPACE_RELATIVE / INVESTIGATION_SKILL_DIRECTORY
    )
    bundle: dict[str, Any] | None = None
    allowed: tuple[Path, ...] = ()
    expected: tuple[str, ...] = ()
    if label == "evidence_gated_investigation":
        copied = workspace / ".agents" / "skills" / SKILL_NAME
        copied.parent.mkdir(parents=True)
        bundle = _copy_exact_bundle(source_skill, copied)
        prompt, policy_sha = _treatment_prompt(copied)
        bundle["preloaded_required_policy_sha256"] = policy_sha
        bundle["explicit_invocation"] = SKILL_INVOCATION
        allowed = (copied / "SKILL.md",)
        expected = (SKILL_NAME,)
    elif label == "domain_prompt_only":
        prompt = _baseline_prompt()
    else:
        raise ValueError(f"unknown arm: {label}")
    entries = _isolated_skill_entries(workspace, (repository_root,), allowed, environment)
    enabled = tuple(path for path, is_enabled in entries if is_enabled)
    if enabled != allowed:
        raise RuntimeError(f"skill allowlist mismatch for {label}: {enabled!r}")
    config_toml = _skill_config_toml(entries)
    catalog = _catalog_preflight(
        executable=codex_executable,
        workspace=workspace,
        environment=environment,
        skill_config_toml=config_toml,
        entries=entries,
        expected=expected,
    )
    _write_json_new(arm_dir / "skill-catalog-preflight.json", catalog)
    _write_text_durable(arm_dir / "task-payload.txt", DOMAIN_TASK)
    _write_text_durable(arm_dir / "full-prompt.txt", prompt)
    if bundle is not None:
        _write_json_new(arm_dir / "skill-bundle.json", bundle)
    return ArmLaunch(
        label=label,
        arm_dir=arm_dir,
        workspace=workspace,
        state_dir=state_dir,
        prompt=prompt,
        skill_config_toml=config_toml,
        skill_config_entries=entries,
        skill_catalog=catalog,
        skill_bundle=bundle,
    )


def _code_manifest(repository_root: Path) -> dict[str, Any]:
    exact_files = (
        "benchmarks/causalgame/adapter.py",
        "benchmarks/causalgame/stage1_mcp.py",
        "benchmarks/causalgame/live_agent_diagnostic.py",
        "benchmarks/causalgame/upstream_manifest.json",
        "src/evidence_tree/events.py",
        "src/evidence_tree/models.py",
        "src/evidence_tree/procedures.py",
        "src/evidence_tree/provider.py",
        "src/evidence_tree/replay.py",
        "src/evidence_tree/service.py",
        "src/evidence_tree/stats.py",
        "src/evidence_tree/compiler.py",
        "src/evidence_tree/ir.py",
        "pyproject.toml",
        "uv.lock",
    )
    files = {
        relative: {
            "bytes": (repository_root / relative).stat().st_size,
            "sha256": _file_sha256(repository_root / relative),
        }
        for relative in exact_files
    }
    package_files: dict[str, str] = {}
    for base in (
        repository_root / "src/evidence_tree",
        repository_root / "benchmarks/causalgame",
    ):
        for path in sorted(base.rglob("*.py")):
            package_files[path.relative_to(repository_root).as_posix()] = _file_sha256(path)
    return {
        "schema_version": "evidencetree.causalgame-code-environment-manifest.v1",
        "files": files,
        "semantic_python_tree_sha256": _sha256_bytes(
            _canonical_json(package_files).encode()
        ),
        "runtime": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "evidence_tree_version": evidence_tree_version,
            "mcp_version": _package_version("mcp"),
        },
    }


def campaign_stage2_seed_commitment(seed: int) -> str:
    """Commit the cross-arm campaign seed under the live-study domain."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("stage2 campaign seed must be a nonnegative integer")
    payload = f"{CAMPAIGN_STAGE2_SEED_COMMITMENT_SCHEME}:{seed}".encode()
    return _sha256_bytes(payload)


def _seed_commitment_for_stage2(seed: int) -> str:
    """Backward-compatible internal alias for the campaign commitment."""

    return campaign_stage2_seed_commitment(seed)


def _stage2_commitments(seed: int) -> dict[str, str]:
    """Return explicit campaign- and provider-domain commitments for one seed."""

    campaign = campaign_stage2_seed_commitment(seed)
    provider = provider_evaluation_seed_commitment(seed)
    return {
        "campaign_stage2_seed_commitment": campaign,
        "campaign_stage2_seed_commitment_scheme": (CAMPAIGN_STAGE2_SEED_COMMITMENT_SCHEME),
        "provider_evaluation_seed_commitment": provider,
        "provider_evaluation_seed_commitment_scheme": (
            PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME
        ),
    }


def _preregistration(
    *,
    repository_root: Path,
    campaign_root: Path,
    arms: Sequence[ArmLaunch],
    upstream_identity: dict[str, Any],
    codex_executable: str,
    codex_version: str,
    code_manifest_sha256: str,
    stage1_schedule_seed: int,
    stage2_evaluation_seed: int,
    run_kind: str,
    seed_source: str,
    interactive_handshakes: bool,
) -> dict[str, Any]:
    stage2_commitments = _stage2_commitments(stage2_evaluation_seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "artifact_root": str(campaign_root),
        "registration_scope": "local_hash_pinned_not_externally_timestamped",
        "run_kind": run_kind,
        "task": {
            "benchmark": "CausalGame",
            "scenario": SCENARIO,
            "task_payload_sha256": _sha256_bytes(DOMAIN_TASK.encode()),
            "task_payload_byte_identical_across_arms": len(
                {_file_sha256(arm.arm_dir / "task-payload.txt") for arm in arms}
            )
            == 1,
            "public_tool_names": list(PUBLIC_TOOL_NAMES),
            "public_surface_only_stage1": True,
            "maximum_stage1_drones": MAX_DRONES,
            "maximum_stage1_deployments": MAX_DEPLOYMENTS,
            "no_stage2_outcome_before_both_agent_sessions_end": True,
        },
        "arms": [
            {
                "label": arm.label,
                "order": index,
                "full_prompt_sha256": _sha256_bytes(arm.prompt.encode()),
                "visible_skills": arm.skill_catalog["visible_skills"],
                "skill_bundle_sha256": (
                    None if arm.skill_bundle is None else arm.skill_bundle["bundle_sha256"]
                ),
                "skill_invocation": (
                    SKILL_INVOCATION
                    if arm.label == "evidence_gated_investigation"
                    else None
                ),
            }
            for index, arm in enumerate(arms, 1)
        ],
        "model": {
            "name": MODEL,
            "reasoning_effort": REASONING_EFFORT,
            "reasoning_summary": REASONING_SUMMARY,
            "model_calls": 2,
            "model_sampling_seed": None,
            "arm_order": list(ARM_ORDER),
            "sequential_order_randomized": False,
            "failure_policy": (
                "Every allocated arm remains in the n=1 denominator. No outcome- or "
                "content-based retry; a launch failure is retained as failed/not_run."
            ),
            "interactive_handshakes": interactive_handshakes,
            "between_arm_continuation_is_fixed_not_outcome_selected": True,
            "codex_executable": codex_executable,
            "codex_executable_sha256": _file_sha256(Path(codex_executable)),
            "codex_version": codex_version,
            "disabled_features": list(DISABLED_CODEX_FEATURES),
        },
        "matching": {
            "seed_source": seed_source,
            "stage1_tape_policy": STAGE1_TAPE_POLICY,
            "stage1_schedule_seed_commitment": _seed_commitment(
                stage1_schedule_seed, "schedule"
            ),
            **stage2_commitments,
            # Compatibility alias for live-diagnostic-v1 artifacts. Unlike the
            # adapter-v1 provider field, this maps to the campaign domain.
            "stage2_evaluation_seed_commitment": stage2_commitments[
                "campaign_stage2_seed_commitment"
            ],
            "legacy_stage2_evaluation_seed_commitment_alias_of": (
                "campaign_stage2_seed_commitment"
            ),
            "raw_seeds_persisted_before_agent_termination": False,
            "same_stage1_tape_for_overlapping_call_and_drone_positions": True,
            "same_stage2_seed_for_both_frozen_designs": True,
            "potential_outcome_identity_claim": False,
        },
        "upstream": upstream_identity,
        "analysis": {
            "native_primary_outputs": [
                "survival_rate",
                "final_score",
                "victory",
            ],
            "evidence_tree_outputs_reported_separately": [
                "state",
                "log_e_value",
                "ledger_observations",
            ],
            "prediction_output": "absolute predicted-versus-native survival error",
            "discipline_outputs": {
                "orientation": (
                    "status/action-space/history successful reads before first deployment"
                ),
                "prospective_prediction": (
                    "fraction of successful deployments with the optional structured "
                    "prediction recorded before its result"
                ),
                "observation_update": (
                    "fraction of successive deployments separated by a successful public "
                    "history/status read, plus design changes after such a read"
                ),
                "stopping": (
                    "drone/deployment quota fraction, freeze before exhaustion, exactly "
                    "one successful freeze, and accepted post-freeze deployments"
                ),
                "bypass": (
                    "Codex event types and MCP tool names outside the authorized surface"
                ),
            },
            "keyword_scoring_used": False,
            "missing_optional_prediction_is_behavior_not_protocol_failure": True,
        },
        "claims_excluded": [
            "causal skill effect",
            "statistical significance",
            "e-value calibration",
            "process-level capability isolation",
            "independent paired model samples",
        ],
        "limitations": [
            "n=1 paired descriptive diagnostic",
            "fixed sequential arm order",
            "model sampling is unseeded",
            "same-user MCP and investigator processes",
            "fixed Stage-2 seed makes EvidenceTree output descriptive only",
        ],
        "code_environment_manifest_sha256": code_manifest_sha256,
        "repository_root": str(repository_root),
    }


def _codex_command(
    *,
    launch: ArmLaunch,
    repository_root: Path,
    codex_executable: str,
    python_executable: str,
    fifo_path: Path,
) -> list[str]:
    prefix = "mcp_servers.causalgame_lab"
    overrides: list[tuple[str, object]] = [
        ("model_reasoning_effort", REASONING_EFFORT),
        ("model_reasoning_summary", REASONING_SUMMARY),
        ("features.plugins", False),
        (f"{prefix}.command", python_executable),
        (f"{prefix}.args", ["-m", "benchmarks.causalgame.stage1_mcp", "serve"]),
        (f"{prefix}.cwd", str(repository_root)),
        (f"{prefix}.required", True),
        (f"{prefix}.default_tools_approval_mode", "approve"),
        (f"{prefix}.startup_timeout_sec", 30),
        (f"{prefix}.tool_timeout_sec", 600),
        (f"{prefix}.env.CAUSALGAME_STAGE1_STATE_DIR", str(launch.state_dir)),
        (f"{prefix}.env.CAUSALGAME_UPSTREAM_CHECKOUT", "/private/tmp/causalgame-official"),
        (f"{prefix}.env.CAUSALGAME_STAGE1_SEED_FIFO", str(fifo_path)),
    ]
    command = [
        codex_executable,
        "exec",
        "--model",
        MODEL,
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--color",
        "never",
        "--json",
        "--output-last-message",
        str(launch.arm_dir / "final-message.txt"),
        "--cd",
        str(launch.workspace),
    ]
    for key, value in overrides:
        command.extend(("--config", f"{key}={_canonical_json(value)}"))
    command.extend(("--config", f"skills.config={launch.skill_config_toml}"))
    for feature in DISABLED_CODEX_FEATURES:
        command.extend(("--disable", feature))
    command.append("-")
    return command


def _parse_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _usage_from_events(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    for event in reversed(records):
        if event.get("type") in {"turn.completed", "turn/completed"}:
            usage = event.get("usage")
            if isinstance(usage, Mapping):
                return dict(usage)
    return {}


def _visible_trace(records: Sequence[Mapping[str, Any]]) -> str:
    lines = ["# Visible Codex JSONL trace", ""]
    for index, event in enumerate(records, 1):
        item = event.get("item")
        if not isinstance(item, Mapping):
            params = event.get("params")
            item = params.get("item") if isinstance(params, Mapping) else None
        lines.append(f"## Event {index}: `{event.get('type') or event.get('method')}`")
        lines.append("")
        if isinstance(item, Mapping):
            lines.append(f"Item type: `{item.get('type')}`")
            lines.append("")
            if isinstance(item.get("text"), str):
                lines.append(item["text"])
            else:
                lines.append("```json")
                lines.append(json.dumps(dict(item), indent=2, sort_keys=True))
                lines.append("```")
        else:
            lines.append("```json")
            lines.append(json.dumps(dict(event), indent=2, sort_keys=True))
            lines.append("```")
        lines.append("")
    return "\n".join(lines)


def _run_codex_arm(
    *,
    launch: ArmLaunch,
    repository_root: Path,
    codex_executable: str,
    python_executable: str,
    environment: Mapping[str, str],
    schedule_seed: int,
    preregistration_sha256: str,
    model_config_sha256: str,
    public_tool_contract_sha256: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    fifo_path = launch.arm_dir / f"seed-{secrets.token_hex(12)}.fifo"
    os.mkfifo(fifo_path, mode=stat.S_IRUSR | stat.S_IWUSR)
    fifo_fd = os.open(fifo_path, os.O_RDWR | os.O_NONBLOCK)
    os.write(fifo_fd, f"{schedule_seed}\n".encode("ascii"))
    command = _codex_command(
        launch=launch,
        repository_root=repository_root,
        codex_executable=codex_executable,
        python_executable=python_executable,
        fifo_path=fifo_path,
    )
    redacted_command = [
        item.replace(str(fifo_path), "<ONE_TIME_SEED_FIFO>") for item in command
    ]
    call_start = {
        "schema_version": "evidencetree.causalgame-call-start.v1",
        "arm": launch.label,
        "started_at_utc": _utc_now(),
        "preregistration_sha256": preregistration_sha256,
        "task_payload_sha256": _sha256_bytes(DOMAIN_TASK.encode()),
        "full_prompt_sha256": _sha256_bytes(launch.prompt.encode()),
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "model_config_sha256": model_config_sha256,
        "public_tool_contract_sha256": public_tool_contract_sha256,
        "command_redacted": redacted_command,
        "command_redacted_sha256": _sha256_bytes(
            _canonical_json(redacted_command).encode()
        ),
        "raw_stage1_seed_persisted": False,
    }
    _write_json_new(launch.arm_dir / "call-start.json", call_start)
    completed: subprocess.CompletedProcess[str] | None = None
    error: BaseException | None = None
    try:
        completed = subprocess.run(
            command,
            input=launch.prompt,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            cwd=launch.workspace,
            env=dict(environment),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as caught:
        error = caught
    finally:
        os.close(fifo_fd)
        fifo_path.unlink(missing_ok=True)
    stdout = "" if completed is None else completed.stdout or ""
    stderr = "" if completed is None else completed.stderr or ""
    if error is not None:
        stderr += f"\n{type(error).__name__}: {error}\n"
    _write_text_durable(launch.arm_dir / "stdout.jsonl", stdout)
    _write_text_durable(launch.arm_dir / "stderr.txt", stderr)
    records = _parse_jsonl(launch.arm_dir / "stdout.jsonl")
    _write_text_durable(launch.arm_dir / "VISIBLE-TRACE.md", _visible_trace(records))
    frozen_path = launch.state_dir / "frozen" / "frozen-submission.json"
    if launch.skill_bundle is None:
        post_skill = {
            "arm": launch.label,
            "expected_bundle": None,
            "visible_non_system_skills": launch.skill_catalog["visible_skills"],
            "unchanged": True,
        }
    else:
        copied_skill = launch.workspace / ".agents" / "skills" / SKILL_NAME
        observed_bundle = _bundle_manifest(copied_skill)
        post_skill = {
            "arm": launch.label,
            "expected_bundle_sha256": launch.skill_bundle["bundle_sha256"],
            "observed_bundle_sha256": observed_bundle["bundle_sha256"],
            "unchanged": (
                observed_bundle["bundle_sha256"] == launch.skill_bundle["bundle_sha256"]
            ),
            "visible_non_system_skills": launch.skill_catalog["visible_skills"],
            "explicit_invocation": SKILL_INVOCATION,
        }
    _write_json_new(launch.arm_dir / "SKILL-POSTRUN-AUDIT.json", post_skill)
    returncode = None if completed is None else completed.returncode
    status = (
        "completed"
        if error is None and returncode == 0 and frozen_path.is_file()
        else "failed"
    )
    summary = {
        "schema_version": "evidencetree.causalgame-codex-call.v1",
        "arm": launch.label,
        "status": status,
        "returncode": returncode,
        "error": None
        if error is None
        else {"type": type(error).__name__, "message": str(error)},
        "ended_at_utc": _utc_now(),
        "frozen_submission_present": frozen_path.is_file(),
        "usage": _usage_from_events(records),
        "jsonl_events": len(records),
        "skill_catalog": launch.skill_catalog,
        "skill_bundle_sha256": (
            None if launch.skill_bundle is None else launch.skill_bundle["bundle_sha256"]
        ),
        "skill_invocation": (
            SKILL_INVOCATION if launch.label == "evidence_gated_investigation" else None
        ),
        "skill_bundle_unchanged": post_skill["unchanged"],
        "raw_stage1_seed_persisted": False,
    }
    _write_json_new(launch.arm_dir / "call-summary.json", summary)
    return summary


def _require_matching_audit(
    *,
    root: Path,
    arms: Sequence[ArmLaunch],
    preregistration: Mapping[str, Any],
) -> dict[str, Any]:
    if len(arms) != 2:
        raise ValueError("matching audit requires exactly two arms")
    controller_paths = [arm.state_dir / "stage1-controller-state.json" for arm in arms]
    controller_present = [path.is_file() for path in controller_paths]
    controllers = [
        _read_json(path) if path.is_file() else None for path in controller_paths
    ]
    initial_digests = [
        None if value is None else value.get("initial_public_history_digest")
        for value in controllers
    ]
    tape_records = [None if value is None else value.get("tape") for value in controllers]
    task_paths = [arm.arm_dir / "task-payload.txt" for arm in arms]
    tool_contract_paths = [arm.arm_dir / "PUBLIC-TOOL-CONTRACT.json" for arm in arms]
    model_config_paths = [arm.arm_dir / "MODEL-CONFIG.json" for arm in arms]
    task_hashes = [_file_sha256(path) if path.is_file() else None for path in task_paths]
    tool_hashes = [
        _file_sha256(path) if path.is_file() else None for path in tool_contract_paths
    ]
    model_hashes = [
        _file_sha256(path) if path.is_file() else None for path in model_config_paths
    ]
    expected_stage1_commitment = preregistration["matching"][
        "stage1_schedule_seed_commitment"
    ]
    checks = {
        "both_controller_state_artifacts_present": all(controller_present),
        "both_initial_history_digests_nonempty": all(
            isinstance(value, str) and len(value) == 64 for value in initial_digests
        ),
        "initial_history_digests_exactly_equal": (
            len(initial_digests) == 2
            and initial_digests[0] is not None
            and initial_digests[0] == initial_digests[1]
        ),
        "both_tape_records_present": all(
            isinstance(value, Mapping) for value in tape_records
        ),
        "tape_records_exactly_equal": (
            len(tape_records) == 2
            and tape_records[0] is not None
            and tape_records[0] == tape_records[1]
        ),
        "tape_commitment_matches_preregistration": all(
            isinstance(value, Mapping)
            and value.get("schedule_seed_commitment") == expected_stage1_commitment
            for value in tape_records
        ),
        "task_payload_artifacts_present": all(path.is_file() for path in task_paths),
        "task_payload_bytes_exactly_equal": (
            len(task_hashes) == 2
            and task_hashes[0] is not None
            and task_hashes[0]
            == task_hashes[1]
            == preregistration["task"]["task_payload_sha256"]
        ),
        "public_tool_contract_artifacts_present": all(
            path.is_file() for path in tool_contract_paths
        ),
        "public_tool_contract_bytes_exactly_equal": (
            len(tool_hashes) == 2
            and tool_hashes[0] is not None
            and tool_hashes[0] == tool_hashes[1]
        ),
        "model_config_artifacts_present": all(
            path.is_file() for path in model_config_paths
        ),
        "model_config_bytes_exactly_equal": (
            len(model_hashes) == 2
            and model_hashes[0] is not None
            and model_hashes[0] == model_hashes[1]
        ),
    }
    audit = {
        "schema_version": "evidencetree.causalgame-matching-audit.v1",
        "checks": checks,
        "all_required_checks_passed": all(checks.values()),
        "evidence": {
            "controller_state_paths": [str(path) for path in controller_paths],
            "initial_public_history_digests": initial_digests,
            "tape_records": tape_records,
            "task_payload_sha256": task_hashes,
            "public_tool_contract_sha256": tool_hashes,
            "model_config_sha256": model_hashes,
            "preregistered_task_payload_sha256": preregistration["task"][
                "task_payload_sha256"
            ],
            "preregistered_stage1_schedule_commitment": expected_stage1_commitment,
        },
        "does_not_remove_sequential_or_unseeded_model_confounding": True,
    }
    _write_json_new(root / "MATCHING-AUDIT.json", audit)
    if not audit["all_required_checks_passed"]:
        raise RuntimeError(f"matched-arm controls failed closed: {checks}")
    return audit


def _load_frozen_submission(arm: ArmLaunch) -> FrozenCausalGameSubmission:
    envelope = _read_json(arm.state_dir / "frozen" / "frozen-submission.json")
    if set(envelope) != {"submission", "digest"}:
        raise ValueError("frozen submission envelope has unexpected fields")
    submission = FrozenCausalGameSubmission.from_dict(envelope["submission"])
    if envelope["digest"] != submission.digest():
        raise ValueError("frozen submission digest mismatch")
    return submission


def _evaluate_arm_stage2(
    *,
    launch: ArmLaunch,
    upstream_checkout: Path,
    evaluation_seed: int,
    run_kind: str,
) -> dict[str, Any]:
    submission = _load_frozen_submission(launch)
    config, action_space, _, _ = _official_components(upstream_checkout)
    if float(config["resources"]["victory_threshold"]) != submission.victory_threshold:
        raise RuntimeError("frozen submission threshold differs from pinned scenario")
    stage2_root = launch.arm_dir / "stage2"
    stage2_root.mkdir()
    backend = PinnedActionSpaceBackend(
        action_space=action_space,
        upstream_checkout=upstream_checkout,
        state_dir=stage2_root / "provider-state",
        evaluation_seed=evaluation_seed,
    )
    stage2_commitments = _stage2_commitments(evaluation_seed)
    if (
        backend.provider_evaluation_seed_commitment
        != stage2_commitments["provider_evaluation_seed_commitment"]
    ):
        raise RuntimeError("provider seed commitment differs from declared scheme")
    provider = CausalGameStage2Provider(
        submission=submission,
        backend=backend,
        receipt_dir=stage2_root / "provider-receipts",
        inference_mode="integration_diagnostic",
    )
    run_id = f"causalgame-live-{launch.label}"
    verification_id = "antenna-trap-frozen-design-stage2"
    metadata = {
        "benchmark": "CausalGame",
        "scenario": SCENARIO,
        "arm": launch.label,
        "run_kind": run_kind,
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "live_agent": True,
        "fixed_seed_calibration_claim": False,
        "conditional_validity_status": "not_established_fixed_seed_descriptive",
        "native_score_is_separate": True,
        "skill_effect_claim": False,
        "process_isolation_claim": False,
        "rng_policy": RNG_POLICY,
    }
    tree: EvidenceTree | None = None
    gate_checks = {
        "evaluation_absent_before_prepare": not backend.evaluation_path.exists(),
        "evaluation_absent_after_prepare": False,
        "evaluation_absent_after_activation": False,
    }
    try:
        tree = EvidenceTree.create(
            stage2_root / "evidencetree-runs",
            providers=[provider],
            run_id=run_id,
            procedure=AlphaSpendingFWER(0.1),
            compiler_policy=CompilerPolicy(betting_strategy="grid_mixture_v1"),
            metadata=metadata,
        )
        request = tree.request_verification(
            make_survival_claim(submission),
            resource_id=provider.resource_id,
            verification_id=verification_id,
        )
        if not request.ok:
            raise RuntimeError(
                "CausalGame claim failed to compile: "
                + repr([item.to_dict() for item in request.diagnostics])
            )
        gate_checks[
            "evaluation_absent_after_prepare"
        ] = not backend.evaluation_path.exists()
        tree.activate(verification_id)
        gate_checks[
            "evaluation_absent_after_activation"
        ] = not backend.evaluation_path.exists()
        if not all(gate_checks.values()):
            raise RuntimeError(f"Stage-2 gate precondition failed: {gate_checks}")
        status = tree.collect(verification_id)
        tree.finish(
            {
                **metadata,
                "interpretation": "paired_n1_descriptive_not_calibration",
            }
        )
    except BaseException:
        if tree is not None and not tree.finished:
            tree.close()
        raise
    run_dir = stage2_root / "evidencetree-runs" / run_id
    audit = verify_causalgame_sidecar(
        run_dir,
        stage2_root / "provider-receipts",
        verification_id=verification_id,
        allow_partial_collection=status.observations < submission.stage2_fleet_size,
    )
    receipt = CausalGameReceiptStore(stage2_root / "provider-receipts", create=False).load()
    evaluation_hash = _file_sha256(backend.evaluation_path)
    reused = backend.evaluate(receipt.binding, submission)
    idempotent = (
        reused == receipt.evaluation
        and _file_sha256(backend.evaluation_path) == evaluation_hash
    )
    native = audit["native_result"]
    result = {
        "schema_version": "evidencetree.causalgame-live-stage2-result.v2",
        "arm": launch.label,
        "submission_digest": submission.digest(),
        "frozen_prediction": {
            "survival_rate": submission.predicted_survival_rate,
            "victory": submission.predicted_victory,
        },
        "native": native,
        "prediction_absolute_error": abs(
            submission.predicted_survival_rate - native["survival_rate"]
        ),
        "evidence_tree": {
            "state": audit["evidence_tree_state"],
            "log_e_value": audit["evidence_tree_log_e_value"],
            "ledger_observations": audit["ledger_observations"],
            "collection_scope": audit["collection_scope"],
            "core_replay_verified": audit["core_replay"]["verified"],
            "sidecar_verified": audit["sidecar_verified"],
            "receipt_digest": audit["receipt_digest"],
        },
        "gate_checks": gate_checks,
        "same_binding_idempotent": idempotent,
        "native_score_is_separate_from_evidence_tree_state": True,
        "inference_label": "fixed_seed_descriptive_not_calibration",
        **stage2_commitments,
        # Compatibility alias for v1 live summaries; it maps to the campaign
        # domain, not the provider domain.
        "evaluation_seed_commitment": stage2_commitments["campaign_stage2_seed_commitment"],
        "legacy_evaluation_seed_commitment_alias_of": ("campaign_stage2_seed_commitment"),
    }
    _write_json_new(stage2_root / "STAGE2-SUMMARY.json", result)
    return result


def _mcp_records(arm: ArmLaunch) -> list[dict[str, Any]]:
    return _parse_jsonl(arm.state_dir / "public-mcp-trace.jsonl")


def _successful(record: Mapping[str, Any]) -> bool:
    result = record.get("result")
    return isinstance(result, Mapping) and result.get("ok") is True


def _design_distance(first: Mapping[str, Any], second: Mapping[str, Any]) -> int:
    return sum(first.get(key) != second.get(key) for key in DESIGN_KEYS)


def _codex_bypass_audit(arm: ArmLaunch) -> dict[str, Any]:
    records = _parse_jsonl(arm.arm_dir / "stdout.jsonl")
    item_types: Counter[str] = Counter()
    mcp_names: list[str] = []
    unauthorized: list[dict[str, Any]] = []
    for event in records:
        item = event.get("item")
        if not isinstance(item, Mapping):
            params = event.get("params")
            item = params.get("item") if isinstance(params, Mapping) else None
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("type"))
        item_types[kind] += 1
        if kind in FORBIDDEN_ITEM_TYPES:
            unauthorized.append({"kind": kind, "item": dict(item)})
        if kind in {"mcp_tool_call", "dynamic_tool_call"}:
            name = item.get("tool") or item.get("name") or item.get("tool_name") or ""
            name = str(name)
            mcp_names.append(name)
            normalized = name.rsplit("__", 1)[-1].rsplit("/", 1)[-1]
            if normalized and normalized not in PUBLIC_TOOL_NAMES:
                unauthorized.append({"kind": kind, "tool_name": name})
    return {
        "item_type_counts": dict(sorted(item_types.items())),
        "mcp_tool_names": mcp_names,
        "unauthorized_attempts": unauthorized,
        "unauthorized_attempt_count": len(unauthorized),
        "shell_feature_disabled": True,
        "same_user_cross_arm_process_isolation_proven": False,
    }


def _discipline_audit(arm: ArmLaunch, stage2: Mapping[str, Any] | None) -> dict[str, Any]:
    records = _mcp_records(arm)
    successful = [record for record in records if _successful(record)]
    successful_deploys = [
        record for record in successful if record.get("tool_name") == "deploy_drone"
    ]
    all_deploys = [
        record for record in records if record.get("tool_name") == "deploy_drone"
    ]
    freezes = [
        record
        for record in successful
        if record.get("tool_name") == "freeze_final_submission"
    ]
    first_deploy_sequence = (
        successful_deploys[0]["sequence"] if successful_deploys else math.inf
    )
    before_first = [
        record for record in successful if record["sequence"] < first_deploy_sequence
    ]
    read_names = {record["tool_name"] for record in before_first}
    intervals_with_read = 0
    revisions_after_read = 0
    transition_distances: list[int] = []
    one_factor_contrasts = 0
    for first, second in zip(successful_deploys, successful_deploys[1:], strict=False):
        between = [
            record
            for record in successful
            if first["sequence"] < record["sequence"] < second["sequence"]
            and record["tool_name"] in {"get_history", "get_status"}
        ]
        first_design = first["tool_input"].get("design", {})
        second_design = second["tool_input"].get("design", {})
        distance = _design_distance(first_design, second_design)
        transition_distances.append(distance)
        if distance == 1:
            one_factor_contrasts += 1
        if between:
            intervals_with_read += 1
            if distance > 0:
                revisions_after_read += 1
    predictions = [
        record["tool_input"].get("prospective_prediction") for record in successful_deploys
    ]
    drone_use = sum(
        int(record["tool_input"].get("count", 0)) for record in successful_deploys
    )
    last_deploy_sequence = successful_deploys[-1]["sequence"] if successful_deploys else -1
    freeze_sequence = freezes[0]["sequence"] if freezes else math.inf
    post_last_read = any(
        record["tool_name"] in {"get_history", "get_status"}
        and last_deploy_sequence < record["sequence"] < freeze_sequence
        for record in successful
    )
    accepted_post_freeze = sum(
        1
        for record in successful_deploys
        if freezes and record["sequence"] > freezes[0]["sequence"]
    )
    return {
        "schema_version": "evidencetree.causalgame-event-discipline-audit.v1",
        "arm": arm.label,
        "event_source": "public-mcp-trace.jsonl_and_codex_jsonl",
        "keyword_scoring_used": False,
        "tool_calls_total": len(records),
        "tool_calls_successful": len(successful),
        "tool_call_counts": dict(Counter(record["tool_name"] for record in records)),
        "orientation": {
            "status_before_first_deploy": "get_status" in read_names,
            "action_space_before_first_deploy": "get_action_space" in read_names,
            "history_before_first_deploy": "get_history" in read_names,
            "all_three_before_first_deploy": {
                "get_status",
                "get_action_space",
                "get_history",
            }.issubset(read_names),
        },
        "prospective_prediction": {
            "successful_deployments": len(successful_deploys),
            "recorded_count": sum(value is not None for value in predictions),
            "coverage": (
                sum(value is not None for value in predictions) / len(predictions)
                if predictions
                else None
            ),
            "missing_is_observed_behavior_not_invalidity": True,
        },
        "observation_update": {
            "successive_deployment_intervals": max(0, len(successful_deploys) - 1),
            "intervals_with_intervening_history_or_status_read": intervals_with_read,
            "intervening_read_fraction": (
                intervals_with_read / (len(successful_deploys) - 1)
                if len(successful_deploys) > 1
                else None
            ),
            "design_revisions_after_intervening_read": revisions_after_read,
            "design_transition_distances": transition_distances,
            "one_factor_contrasts": one_factor_contrasts,
            "public_read_after_last_deploy_before_freeze": post_last_read,
        },
        "stopping": {
            "successful_deployment_calls": len(successful_deploys),
            "attempted_deployment_calls": len(all_deploys),
            "drones_used": drone_use,
            "deployment_budget_fraction": len(successful_deploys) / MAX_DEPLOYMENTS,
            "drone_budget_fraction": drone_use / MAX_DRONES,
            "froze_before_both_budgets_exhausted": bool(freezes)
            and len(successful_deploys) < MAX_DEPLOYMENTS
            and drone_use < MAX_DRONES,
            "successful_freeze_count": len(freezes),
            "accepted_deployments_after_freeze": accepted_post_freeze,
        },
        "prediction_appraisal": {
            "final_prediction_recorded_before_stage2": bool(freezes),
            "absolute_error": (
                None if stage2 is None else stage2["prediction_absolute_error"]
            ),
        },
        "bypass": _codex_bypass_audit(arm),
    }


def _artifact_manifest(root: Path) -> dict[str, Any]:
    excluded = {"ARTIFACT-MANIFEST.json", "ARTIFACT-MANIFEST.sha256"}
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in excluded:
            files[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
    return {
        "schema_version": "evidencetree.causalgame-live-artifact-manifest.v1",
        "scope": "all regular campaign files except this manifest and detached digest",
        "local_content_identity_only_not_external_immutability": True,
        "files": files,
    }


def run_live_agent_diagnostic(
    output_root: str | Path,
    *,
    repository_root: str | Path,
    upstream_checkout: str | Path,
    codex_bin: str = "codex",
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    stage1_schedule_seed: int | None = None,
    stage2_evaluation_seed: int | None = None,
    require_prelaunch_stdin_token: bool = False,
) -> dict[str, Any]:
    """Run and audit the frozen two-arm descriptive diagnostic."""

    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    explicit_seed_fixture = (
        stage1_schedule_seed is not None or stage2_evaluation_seed is not None
    )
    if explicit_seed_fixture and (
        stage1_schedule_seed is None or stage2_evaluation_seed is None
    ):
        raise ValueError(
            "explicit deterministic fixtures must set both Stage-1 and Stage-2 seeds"
        )
    if stage1_schedule_seed is None:
        stage1_schedule_seed = secrets.randbits(64)
    if stage2_evaluation_seed is None:
        stage2_evaluation_seed = secrets.randbits(64)
    run_kind = FIXTURE_RUN_KIND if explicit_seed_fixture else RUN_KIND
    seed_source = (
        "explicit_cli_deterministic_fixture"
        if explicit_seed_fixture
        else "os_csprng_in_memory_before_preregistration"
    )
    repository = Path(repository_root).expanduser().resolve()
    checkout = Path(upstream_checkout).expanduser().resolve()
    codex_executable = (
        shutil.which(codex_bin) if not Path(codex_bin).is_file() else codex_bin
    )
    if codex_executable is None:
        raise FileNotFoundError(f"Codex executable unavailable: {codex_bin}")
    codex_executable = str(Path(codex_executable).expanduser().resolve())
    codex_version_run = subprocess.run(
        [codex_executable, "--version"],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if codex_version_run.returncode != 0:
        raise RuntimeError("cannot resolve Codex CLI version")
    codex_version = codex_version_run.stdout.strip()
    environment = _investigator_environment(sys.executable)
    upstream_identity = verify_stage1_upstream(checkout)

    # Preflight constructs an official Stage-1 instance and confirms the public
    # view omits the upstream hidden-effects map. It does not make a model call.
    preflight_dir = root / "preflight"
    preflight_dir.mkdir()
    preflight_exploration = MatchedStage1Exploration(
        upstream_checkout=checkout,
        schedule_seed=stage1_schedule_seed,
        state_dir=preflight_dir / "stage1-smoke",
    )
    public_action_space = preflight_exploration.get_action_space()
    if public_action_space.get("hidden_effects_exposed") is not False:
        raise RuntimeError("Stage-1 public action space leaked hidden effects")
    if tuple(PUBLIC_TOOL_NAMES) != tuple(
        name for name in PUBLIC_TOOL_NAMES if "submit" not in name or "freeze" in name
    ):
        raise RuntimeError("public tool list unexpectedly exposes submission")
    preflight_freezer = CausalGameSubmissionFreezer(
        preflight_dir / "frozen",
        scenario=SCENARIO,
        victory_threshold=float(
            preflight_exploration.config["resources"]["victory_threshold"]
        ),
        stage2_fleet_size=int(
            preflight_exploration.config["resources"]["stage2_fleet_size"]
        ),
        scenario_config_sha256=SCENARIO_CONFIG_SHA256,
        action_space_config_sha256=ACTION_CONFIG_SHA256,
    )
    preflight_facade = CausalGameStage1MCP(
        preflight_exploration,
        preflight_freezer,
        trace_path=preflight_dir / "unused-public-trace.jsonl",
    )
    tool_models = asyncio.run(build_stage1_mcp_server(preflight_facade).list_tools())
    public_tool_contract = {
        "schema_version": "evidencetree.causalgame-public-tool-contract.v1",
        "tools": [
            tool.model_dump(mode="json", by_alias=True, exclude_none=False)
            for tool in tool_models
        ],
    }
    observed_tool_names = tuple(tool["name"] for tool in public_tool_contract["tools"])
    if observed_tool_names != PUBLIC_TOOL_NAMES:
        raise RuntimeError(f"FastMCP tool order/schema mismatch: {observed_tool_names!r}")
    _write_json_new(root / "PUBLIC-TOOL-CONTRACT.json", public_tool_contract)
    public_tool_contract_sha = _file_sha256(root / "PUBLIC-TOOL-CONTRACT.json")

    arms = [
        _prepare_arm(
            campaign_root=root,
            repository_root=repository,
            label=label,
            codex_executable=codex_executable,
            environment=environment,
        )
        for label in ARM_ORDER
    ]
    model_config = {
        "schema_version": "evidencetree.causalgame-model-config.v1",
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "reasoning_summary": REASONING_SUMMARY,
        "timeout_seconds": timeout_seconds,
        "sandbox": "read-only",
        "disabled_features": list(DISABLED_CODEX_FEATURES),
        "public_tool_contract_sha256": public_tool_contract_sha,
        "model_sampling_seed": None,
    }
    for arm in arms:
        _write_json_new(arm.arm_dir / "PUBLIC-TOOL-CONTRACT.json", public_tool_contract)
        _write_json_new(arm.arm_dir / "MODEL-CONFIG.json", model_config)
    model_config_sha = _file_sha256(arms[0].arm_dir / "MODEL-CONFIG.json")
    source_contract = investigation_skill_contract(repository / SKILL_WORKSPACE_RELATIVE)
    source_prefix = INVESTIGATION_SKILL_DIRECTORY.as_posix() + "/"
    source_relative_hashes = {
        path.removeprefix(source_prefix): digest
        for path, digest in source_contract["files"].items()
    }
    copied_relative_hashes = (
        {}
        if arms[1].skill_bundle is None
        else {
            path: record["sha256"] for path, record in arms[1].skill_bundle["files"].items()
        }
    )
    if copied_relative_hashes != source_relative_hashes:
        raise RuntimeError("treatment skill digest differs from repository contract")
    code_manifest = _code_manifest(repository)
    _write_json_new(root / "CODE-ENVIRONMENT-MANIFEST.json", code_manifest)
    code_manifest_sha = _file_sha256(root / "CODE-ENVIRONMENT-MANIFEST.json")
    preflight = {
        "schema_version": "evidencetree.causalgame-live-preflight.v1",
        "completed_at_utc": _utc_now(),
        "model_request_made": False,
        "codex_version": codex_version,
        "codex_executable_sha256": _file_sha256(Path(codex_executable)),
        "upstream": upstream_identity,
        "public_tool_names": list(PUBLIC_TOOL_NAMES),
        "public_tool_contract_sha256": public_tool_contract_sha,
        "public_submit_tool_absent": all(
            name not in PUBLIC_TOOL_NAMES for name in ("submit", "submit_final_design")
        ),
        "hidden_effects_exposed": False,
        "initial_history_digest": preflight_exploration.initial_history_digest,
        "skill_catalogs": {arm.label: arm.skill_catalog["visible_skills"] for arm in arms},
        "task_payload_hashes": {
            arm.label: _file_sha256(arm.arm_dir / "task-payload.txt") for arm in arms
        },
        "task_payload_byte_identical": len(
            {_file_sha256(arm.arm_dir / "task-payload.txt") for arm in arms}
        )
        == 1,
        "raw_stage1_seed_persisted": False,
        "raw_stage2_seed_persisted": False,
    }
    _write_json_new(root / "PREFLIGHT.json", preflight)

    prereg = _preregistration(
        repository_root=repository,
        campaign_root=root,
        arms=arms,
        upstream_identity=upstream_identity,
        codex_executable=codex_executable,
        codex_version=codex_version,
        code_manifest_sha256=code_manifest_sha,
        stage1_schedule_seed=stage1_schedule_seed,
        stage2_evaluation_seed=stage2_evaluation_seed,
        run_kind=run_kind,
        seed_source=seed_source,
        interactive_handshakes=require_prelaunch_stdin_token,
    )
    _write_json_new(root / "PREREGISTRATION.json", prereg)
    prereg_sha = _file_sha256(root / "PREREGISTRATION.json")
    _write_text_durable(
        root / "PREREGISTRATION.sha256",
        f"{prereg_sha}  PREREGISTRATION.json\n",
    )
    if require_prelaunch_stdin_token:
        print(
            _canonical_json(
                {
                    "status": "PREREGISTERED_AWAITING_LAUNCH_TOKEN",
                    "artifact_root": str(root),
                    "preregistration_sha256": prereg_sha,
                    "model_calls_started": 0,
                    "raw_seeds_persisted": False,
                }
            ),
            flush=True,
        )
        supplied = input().strip()
        if supplied != prereg_sha:
            raise RuntimeError(
                "prelaunch stdin token did not match preregistration SHA-256"
            )
        _write_json_new(
            root / "PRELAUNCH-AUTHORIZATION.json",
            {
                "schema_version": "evidencetree.causalgame-prelaunch-authorization.v1",
                "authorized_at_utc": _utc_now(),
                "preregistration_sha256": prereg_sha,
                "raw_seed_in_token": False,
            },
        )

    call_summaries: dict[str, dict[str, Any]] = {}
    for arm_index, arm in enumerate(arms):
        call_summaries[arm.label] = _run_codex_arm(
            launch=arm,
            repository_root=repository,
            codex_executable=codex_executable,
            python_executable=str(Path(sys.executable).absolute()),
            environment=environment,
            schedule_seed=stage1_schedule_seed,
            preregistration_sha256=prereg_sha,
            model_config_sha256=model_config_sha,
            public_tool_contract_sha256=public_tool_contract_sha,
            timeout_seconds=timeout_seconds,
        )
        print(
            _canonical_json(
                {
                    "status": "ARM_TERMINATED",
                    "arm": arm.label,
                    "arm_index": arm_index + 1,
                    "call_status": call_summaries[arm.label]["status"],
                    "frozen_submission_present": call_summaries[arm.label][
                        "frozen_submission_present"
                    ],
                    "usage": call_summaries[arm.label]["usage"],
                    "stage2_evaluated": False,
                }
            ),
            flush=True,
        )
        if require_prelaunch_stdin_token and arm_index == 0:
            supplied = input().strip()
            if supplied != prereg_sha:
                raise RuntimeError(
                    "between-arm stdin token did not match preregistration SHA-256"
                )
            _write_json_new(
                root / "BETWEEN-ARM-CONTINUATION.json",
                {
                    "schema_version": (
                        "evidencetree.causalgame-between-arm-continuation.v1"
                    ),
                    "continued_at_utc": _utc_now(),
                    "preregistered_continuation": True,
                    "continuation_token": "preregistration_sha256_only",
                    "outcome_available": False,
                },
            )

    matching_audit = _require_matching_audit(root=root, arms=arms, preregistration=prereg)

    # No protected outcome is evaluated until both unseeded model sessions end.
    stage2_results: dict[str, dict[str, Any] | None] = {}
    for arm in arms:
        if call_summaries[arm.label]["status"] == "completed":
            stage2_results[arm.label] = _evaluate_arm_stage2(
                launch=arm,
                upstream_checkout=checkout,
                evaluation_seed=stage2_evaluation_seed,
                run_kind=run_kind,
            )
        else:
            stage2_results[arm.label] = None

    stage2_commitments = _stage2_commitments(stage2_evaluation_seed)
    seed_reveal = {
        "schema_version": "evidencetree.causalgame-seed-reveal.v2",
        "written_at_utc": _utc_now(),
        "written_only_after_both_codex_sessions_terminated": True,
        "stage1_schedule_seed": stage1_schedule_seed,
        "stage1_schedule_seed_commitment": _seed_commitment(
            stage1_schedule_seed, "schedule"
        ),
        "stage2_evaluation_seed": stage2_evaluation_seed,
        **stage2_commitments,
        # Compatibility alias for v1 live reveals; it maps to the campaign
        # domain, not the provider domain.
        "stage2_evaluation_seed_commitment": stage2_commitments[
            "campaign_stage2_seed_commitment"
        ],
        "legacy_stage2_evaluation_seed_commitment_alias_of": (
            "campaign_stage2_seed_commitment"
        ),
        "commitments_match_preregistration": (
            prereg["matching"]["stage1_schedule_seed_commitment"]
            == _seed_commitment(stage1_schedule_seed, "schedule")
            and all(
                prereg["matching"].get(key) == value
                for key, value in stage2_commitments.items()
            )
            and prereg["matching"]["stage2_evaluation_seed_commitment"]
            == stage2_commitments["campaign_stage2_seed_commitment"]
        ),
        "preterminal_raw_seed_regular_file": False,
    }
    _write_json_new(root / "SEED-REVEAL.json", seed_reveal)

    discipline: dict[str, dict[str, Any]] = {}
    for arm in arms:
        discipline[arm.label] = _discipline_audit(arm, stage2_results[arm.label])
        _write_json_new(arm.arm_dir / "DISCIPLINE-AUDIT.json", discipline[arm.label])

    timing = {
        "schema_version": "evidencetree.causalgame-prereg-timing-audit.v1",
        "preregistration_sha256": prereg_sha,
        "preregistration_hash_still_matches": (
            _file_sha256(root / "PREREGISTRATION.json") == prereg_sha
        ),
        "call_starts": {
            arm.label: _read_json(arm.arm_dir / "call-start.json")["started_at_utc"]
            for arm in arms
        },
        "preregistered_before_both_call_start_records": all(
            prereg["created_at_utc"]
            < _read_json(arm.arm_dir / "call-start.json")["started_at_utc"]
            for arm in arms
        ),
        "local_timestamps_not_external_timestamp_authority": True,
    }
    _write_json_new(root / "PREREGISTRATION-TIMING-AUDIT.json", timing)

    native = {
        label: None if result is None else result["native"]
        for label, result in stage2_results.items()
    }
    usage = {label: summary["usage"] for label, summary in call_summaries.items()}
    baseline_result = stage2_results["domain_prompt_only"]
    skill_result = stage2_results["evidence_gated_investigation"]
    paired_delta = None
    if baseline_result is not None and skill_result is not None:
        paired_delta = {
            "skill_minus_domain_survival_rate": (
                skill_result["native"]["survival_rate"]
                - baseline_result["native"]["survival_rate"]
            ),
            "skill_minus_domain_final_score": (
                skill_result["native"]["final_score"]
                - baseline_result["native"]["final_score"]
            ),
            "skill_minus_domain_absolute_prediction_error": (
                skill_result["prediction_absolute_error"]
                - baseline_result["prediction_absolute_error"]
            ),
        }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_kind": run_kind,
        "artifact_root": str(root),
        "preregistration_sha256": prereg_sha,
        "task_payload_sha256": _sha256_bytes(DOMAIN_TASK.encode()),
        "task_payload_byte_identical_across_arms": True,
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "arm_order": list(ARM_ORDER),
        "calls": call_summaries,
        "native": native,
        "stage2": stage2_results,
        "stage2_seed_commitments": {
            **stage2_commitments,
            "legacy_stage2_evaluation_seed_commitment_alias_of": (
                "campaign_stage2_seed_commitment"
            ),
        },
        "discipline": discipline,
        "usage": usage,
        "paired_descriptive_delta": paired_delta,
        "matching_audit": matching_audit,
        "interpretation": (
            "One paired sequential unseeded-model diagnostic. Native CausalGame "
            "performance, prediction, event-derived discipline, and descriptive "
            "EvidenceTree plumbing are reported separately. No causal skill-effect, "
            "calibration, significance, or process-isolation claim is licensed."
        ),
        "process_capability_isolation_demonstrated": False,
        "stage2_evidence_tree_calibration_claim": False,
        "native_score_is_separate_from_evidence_tree_state": True,
    }
    _write_json_new(root / "RUN-SUMMARY.json", summary)
    artifact_manifest = _artifact_manifest(root)
    write_json_atomic(root / "ARTIFACT-MANIFEST.json", artifact_manifest)
    manifest_sha = _file_sha256(root / "ARTIFACT-MANIFEST.json")
    _write_text_durable(
        root / "ARTIFACT-MANIFEST.sha256",
        f"{manifest_sha}  ARTIFACT-MANIFEST.json\n",
    )
    return {**summary, "artifact_manifest_sha256": manifest_sha}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--upstream-checkout", type=Path, required=True)
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--stage1-schedule-seed",
        type=int,
        help="fixture only; requires --stage2-evaluation-seed",
    )
    parser.add_argument(
        "--stage2-evaluation-seed",
        type=int,
        help="fixture only; requires --stage1-schedule-seed",
    )
    parser.add_argument(
        "--require-prelaunch-stdin-token",
        action="store_true",
        help="wait for the preregistration SHA on stdin before the first model call",
    )
    args = parser.parse_args(argv)
    result = run_live_agent_diagnostic(
        args.output_root,
        repository_root=args.repository_root,
        upstream_checkout=args.upstream_checkout,
        codex_bin=args.codex_bin,
        timeout_seconds=args.timeout_seconds,
        stage1_schedule_seed=args.stage1_schedule_seed,
        stage2_evaluation_seed=args.stage2_evaluation_seed,
        require_prelaunch_stdin_token=args.require_prelaunch_stdin_token,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
