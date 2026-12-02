"""Run and audit one matched interleaved-scientist campaign episode."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks.llmservingsim_discovery.infra.budget import init_ledger
from benchmarks.llmservingsim_discovery.infra.safe_codex import run_authenticated
from benchmarks.llmservingsim_mcp_pilot import verify_trace
from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import (
    INTERLEAVED_RUN_ID,
    CampaignAuditLog,
    CampaignCondition,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json
from evidence_tree.replay import load_snapshot, verify_run

MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "medium"
MIN_EXPERIMENTS = 8
EXPERIMENT_BUDGET = 10
POLICY_EVALUATION_BUDGET = 20
RESERVATION_USD = "5.00"
FORBIDDEN_ITEM_TYPES = {
    "computer_tool_call",
    "image_generation",
    "web_search",
}
DISABLED_CODEX_FEATURES = (
    "apps",
    "browser_use",
    "computer_use",
    "image_generation",
    "multi_agent",
    "plugins",
    "skill_search",
    "tool_suggest",
    "workspace_dependencies",
)

_COMMON_PROMPT = """You are a scientific investigator with a live black-box
LLM-serving laboratory. Use its MCP for every intervention. You may write and
run Python code only inside your scratch workspace. Do not browse, use network
services, inspect simulator/provider implementation or private state, use other
tools, or make parallel lab calls.

Call lab_status exactly once. State a falsifiable question, then run distinct,
sequential matched experiments comparing one cache-off/cache-on policy pair at
a time. Use eight to ten experiments in total and include a boundary condition,
replication across realizations, and conditions chosen because of earlier
results. Both conditions have the same ten-experiment and twenty-policy-run
ceilings.

The native content-addressed artifacts are the evidence. Maintain analysis.py
using only the Python standard library. It must read workload JSONL, request
CSV, and aggregate energy JSON; join requests by (instance id, request id); and
analyze paired request distributions without assigning aggregate energy to
individual requests. Run and refine it throughout the episode. It must write
analysis.json. Write study_manifest.json binding every cited experiment ID to
the artifact hashes used, and REPORT.md explaining the question, choices,
results, claim selection, limitations, and next experiment.

Before finish_run, compute the SHA-256 of analysis.json. Its report argument
must contain exactly selected_claim_id, conclusion, scientific_summary,
caveats, evidence_experiment_ids, and analysis_artifact_sha256.
"""

_EVIDENCETREE_PROMPT = (
    _COMMON_PROMPT
    + """

This is the EvidenceTree condition. After two or three initial experiments,
list the typed claim templates and freeze the best factor-interaction claim as
claim A, citing its exploratory experiments. Advance confirmation one protected
observation at a time. You see cumulative log E, its threshold, and status, but
never confirmation rows, seeds, workloads, or artifacts.

After the first two protected updates, return to LLMServingSim and run a
targeted experiment before requesting more confirmation. Use the new raw result
in your analysis. You are encouraged to interleave further informative lab
work, but it is not mechanically required after every later update. Then either
continue claim A, freeze a scientifically distinct claim B, or, once A is
terminal, request an exact replication of A. The protocol requires at least two
successful claim registrations (a second claim or an exact replication) and a
simulator experiment after protected feedback. Claims already frozen remain
immutable and their evidence cannot be discarded.
Complete all active confirmations before finishing. Select a final claim and
set conclusion to its exact EvidenceTree state, supported or inconclusive.
Never describe exploratory evidence as confirmation. End your final response
with LLMSERVINGSIM_INTERLEAVED_ET_DONE.
"""
)

_CONTROL_PROMPT = (
    _COMMON_PROMPT
    + """

This is the matched no-EvidenceTree condition. No evaluator tape exists in the
episode and no protected result is available. Use the live experiments and raw
analysis to freeze one or two typed claims, then select the single claim you
would publish. The typed submission is immutable and will be scored later on an
untouched evaluator tape. Set conclusion to unvalidated; do not imply that
exploratory replication is protected confirmation. End your final response
with LLMSERVINGSIM_INTERLEAVED_CONTROL_DONE.
"""
)


def scientist_prompt(condition: CampaignCondition) -> str:
    if condition == "evidencetree":
        return _EVIDENCETREE_PROMPT
    if condition == "no_evidencetree":
        return _CONTROL_PROMPT
    raise ValueError("condition must be evidencetree or no_evidencetree")


def _toml(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _filesystem_toml(rules: Mapping[str, str]) -> str:
    return (
        "{"
        + ",".join(
            f"{_toml(path)}={_toml(access)}" for path, access in sorted(rules.items())
        )
        + "}"
    )


def _inside(path: Path, parent: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(parent.resolve()):
        raise ValueError(f"{label} must remain under task-local scratch")
    return resolved


def build_codex_command(
    *,
    condition: CampaignCondition,
    codex: Path,
    python: Path,
    project_root: Path,
    workspace: Path,
    runtime_root: Path,
    campaign_root: Path,
    trace: Path,
    final_message: Path,
    confirmation_seed: int,
) -> list[str]:
    profile = "llmservingsim-interleaved-scientist"
    prefix = "mcp_servers.llmservingsim"
    mcp_home = campaign_root / "mcp-home"
    public_artifacts = campaign_root / "public"
    xdg = campaign_root / "xdg"
    for directory in (
        workspace,
        mcp_home,
        public_artifacts,
        campaign_root / "tmp",
        xdg / "cache",
        xdg / "config",
        xdg / "data",
    ):
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o700)
    pythonpath = os.pathsep.join((str(project_root), str(project_root / "src")))
    server_args = [
        "-B",
        "-m",
        "benchmarks.llmservingsim_mcp_pilot.interleaved_campaign",
        "--condition",
        condition,
        "--run-root",
        str(campaign_root),
        "--runtime-root",
        str(runtime_root),
        "--trace",
        str(trace),
        "--engine",
        "singularity",
        "--max-experiments",
        str(EXPERIMENT_BUDGET),
        "--max-policy-evaluations",
        str(POLICY_EVALUATION_BUDGET),
        "--confirmation-seed",
        str(confirmation_seed),
    ]
    overrides: list[tuple[str, object]] = [
        ("model_reasoning_effort", REASONING_EFFORT),
        ("model_context_window", 196_608),
        ("model_auto_compact_token_limit", 163_840),
        ("features.plugins", False),
        (f"{prefix}.command", str(python)),
        (f"{prefix}.args", server_args),
        (f"{prefix}.cwd", str(project_root)),
        (f"{prefix}.required", True),
        (f"{prefix}.default_tools_approval_mode", "approve"),
        (f"{prefix}.startup_timeout_sec", 180),
        (f"{prefix}.tool_timeout_sec", 1_800),
        (f"{prefix}.supports_parallel_tool_calls", False),
        (f"{prefix}.env.HOME", str(mcp_home)),
        (f"{prefix}.env.PATH", os.environ.get("PATH", "/usr/bin:/bin")),
        (f"{prefix}.env.PYTHONPATH", pythonpath),
        (f"{prefix}.env.PYTHONDONTWRITEBYTECODE", "1"),
        (f"{prefix}.env.PYTHONNOUSERSITE", "1"),
        (f"{prefix}.env.RUN_ROOT", str(campaign_root)),
        (f"{prefix}.env.TMPDIR", str(campaign_root / "tmp")),
        (f"{prefix}.env.XDG_CACHE_HOME", str(xdg / "cache")),
        (f"{prefix}.env.XDG_CONFIG_HOME", str(xdg / "config")),
        (f"{prefix}.env.XDG_DATA_HOME", str(xdg / "data")),
    ]
    command = [
        "/usr/bin/env",
        f"HOME={workspace}",
        f"PATH={python.parent}:/usr/bin:/bin",
        f"XDG_CACHE_HOME={workspace / '.cache'}",
        f"XDG_CONFIG_HOME={workspace / '.config'}",
        f"XDG_DATA_HOME={workspace / '.local/share'}",
        str(codex),
        "exec",
        "--model",
        MODEL,
        "--ephemeral",
        "--ignore-user-config",
        "--strict-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--color",
        "never",
        "--json",
        "--output-last-message",
        str(final_message),
        "--cd",
        str(workspace),
        "--config",
        f"default_permissions={_toml(profile)}",
        "--config",
        (
            f"permissions.{profile}.filesystem="
            + _filesystem_toml(
                {
                    ":root": "deny",
                    ":minimal": "read",
                    str(codex.parent.parent): "read",
                    str(python.parent.parent): "read",
                    str(public_artifacts): "read",
                    str(workspace): "write",
                }
            )
        ),
        "--config",
        f"permissions.{profile}.network.enabled=false",
        "--config",
        "skills.config=[]",
    ]
    for key, value in overrides:
        command.extend(("--config", f"{key}={_toml(value)}"))
    for feature in DISABLED_CODEX_FEATURES:
        command.extend(("--disable", feature))
    command.append(scientist_prompt(condition))
    return command


def _event_items(output: str) -> tuple[Counter[str], list[str], int]:
    item_types: Counter[str] = Counter()
    mcp_names: list[str] = []
    successful_commands = 0
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, Mapping):
            continue
        item = event.get("item")
        if not isinstance(item, Mapping):
            params = event.get("params")
            item = params.get("item") if isinstance(params, Mapping) else None
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("type"))
        item_types[kind] += 1
        if kind in {"mcp_tool_call", "dynamic_tool_call"}:
            name = item.get("tool") or item.get("name") or item.get("tool_name") or ""
            mcp_names.append(str(name))
        if (
            kind == "command_execution"
            and item.get("status") == "completed"
            and item.get("exit_code") == 0
        ):
            successful_commands += 1
    return item_types, mcp_names, successful_commands


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _analysis_ready(workspace: Path) -> tuple[bool, list[dict[str, Any]]]:
    artifacts: list[dict[str, Any]] = []
    for name in ("analysis.py", "study_manifest.json", "analysis.json", "REPORT.md"):
        path = workspace / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size < 1:
            return False, artifacts
        artifacts.append(
            {
                "name": name,
                "size_bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
        )
    try:
        analysis = json.loads((workspace / "analysis.json").read_text(encoding="utf-8"))
        manifest = json.loads(
            (workspace / "study_manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False, artifacts
    return isinstance(analysis, (dict, list)) and isinstance(manifest, dict), artifacts


def _uses_one_matched_cache_pair(record: Mapping[str, Any]) -> bool:
    params = record.get("params")
    policies = params.get("policy_ids") if isinstance(params, Mapping) else None
    if (
        not isinstance(policies, list)
        or len(policies) != 2
        or any(not isinstance(item, str) for item in policies)
    ):
        return False
    return set(policies) in (
        {
            "cache_off_batch_conservative",
            "cache_on_batch_conservative",
        },
        {
            "cache_off_batch_aggressive",
            "cache_on_batch_aggressive",
        },
    )


def _interleaving_is_valid(actions: list[dict[str, Any]]) -> bool:
    names = [item["action"] for item in actions]
    advance_positions = [
        index for index, name in enumerate(names) if name == "advance_claim"
    ]
    if len(advance_positions) < 2:
        return False
    second_evidence = advance_positions[1]
    return any(
        names[index] == "run_experiment"
        and any(
            later in {"advance_claim", "register_serving_claim"}
            for later in names[index + 1 :]
        )
        for index in range(second_evidence + 1, len(names))
    )


def summarize_episode(
    *,
    condition: CampaignCondition,
    log: Path,
    trace: Path,
    final_message: Path,
    output: Path,
    workspace: Path,
    campaign_root: Path,
    confirmation_seed: int,
) -> dict[str, Any]:
    job_log = json.loads(log.read_text(encoding="utf-8"))
    records = verify_trace(trace) if trace.is_file() else ()
    run_records = [item for item in records if item["method"] == "run_experiment"]
    methods = [item["method"] for item in records]
    actions = list(
        CampaignAuditLog(campaign_root / "private" / "campaign-actions.jsonl").records()
    )
    names = [item["action"] for item in actions]
    evaluator_design = json.loads(
        (campaign_root / "private" / "sealed-evaluator-design.json").read_text(
            encoding="utf-8"
        )
    )
    evaluator_commitment = json.loads(
        (campaign_root / "private" / "evaluator-commitment.json").read_text(
            encoding="utf-8"
        )
    )
    evaluator_digest = hashlib.sha256(canonical_json(evaluator_design).encode()).hexdigest()
    evaluator_committed = bool(
        evaluator_commitment.get("design_sha256") == evaluator_digest
        and evaluator_commitment.get("tape_status") == "committed_not_instantiated"
        and names[:1] == ["preregister_evaluator"]
        and actions[0]["payload"].get("design_sha256") == evaluator_digest
    )
    output_text = str(job_log.get("output_redacted", ""))
    item_types, mcp_names, successful_commands = _event_items(output_text)
    analysis_ready, analysis_artifacts = _analysis_ready(workspace)
    expected_marker = (
        "LLMSERVINGSIM_INTERLEAVED_ET_DONE"
        if condition == "evidencetree"
        else "LLMSERVINGSIM_INTERLEAVED_CONTROL_DONE"
    )
    trace_ok = (
        methods[:1] == ["lab_status"]
        and methods.count("lab_status") == 1
        and all(item == "run_experiment" for item in methods[1:])
        and MIN_EXPERIMENTS <= len(run_records) <= EXPERIMENT_BUDGET
        and all(_uses_one_matched_cache_pair(item) for item in run_records)
        and len({item["result"]["request_digest"] for item in run_records})
        == len(run_records)
    )
    condition_audit: dict[str, Any]
    if condition == "evidencetree":
        run_dir = campaign_root / "private" / "evidence-tree" / INTERLEAVED_RUN_ID
        evidence_audit = verify_run(run_dir)
        snapshot = load_snapshot(run_dir)
        claim_families = list(snapshot.claims.values())
        condition_ok = bool(
            evidence_audit.get("verified") is True
            and evidence_audit.get("finished") is True
            and names.count("register_serving_claim") >= 2
            and names.count("advance_claim") >= 2
            and _interleaving_is_valid(actions)
            and evaluator_committed
            and claim_families
            and sum(len(item.verification_ids) for item in claim_families) >= 2
            and all(item.active_verification_id is None for item in claim_families)
        )
        condition_audit = {
            "evidence_tree": evidence_audit,
            "claim_families": len(claim_families),
            "verification_count": sum(
                len(item.verification_ids) for item in claim_families
            ),
            "interleaving_valid": _interleaving_is_valid(actions),
            "evaluator_design_sha256": evaluator_digest,
            "evaluator_preregistered": evaluator_committed,
        }
    else:
        submission_path = campaign_root / "private" / "control-submission.json"
        submission = json.loads(submission_path.read_text(encoding="utf-8"))
        untouched = (
            submission.get("evaluator_tape_status") == "not_instantiated"
            and submission.get("evaluator_commitment_sha256") == evaluator_digest
            and not (campaign_root / "private" / "evidence-tree").exists()
            and not (campaign_root / "private" / "sealed-confirmation").exists()
        )
        condition_ok = bool(
            names.count("advance_claim") == 0
            and names.count("register_serving_claim") >= 1
            and names[-1:] == ["finish_run"]
            and untouched
            and evaluator_committed
        )
        condition_audit = {
            "submission_sha256": _file_sha256(submission_path),
            "evaluator_tape_untouched": untouched,
            "selected_claim_id": submission["final_report"]["selected_claim_id"],
            "evaluator_design_sha256": evaluator_digest,
            "evaluator_preregistered": evaluator_committed,
        }
    forbidden = sorted(set(item_types) & FORBIDDEN_ITEM_TYPES)
    completed = bool(
        job_log.get("return_code") == 0
        and trace_ok
        and actions
        and names[-1:] == ["finish_run"]
        and condition_ok
        and analysis_ready
        and successful_commands > 0
        and not forbidden
        and final_message.is_file()
        and final_message.read_text(encoding="utf-8").rstrip().endswith(expected_marker)
    )
    summary = {
        "schema_version": "evidencetree.llmservingsim-interleaved-episode.v1",
        "completed": completed,
        "condition": condition,
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "model_calls": 1,
        "confirmation_seed": confirmation_seed,
        "experiment_budget": EXPERIMENT_BUDGET,
        "policy_evaluation_budget": POLICY_EVALUATION_BUDGET,
        "unique_experiments": len(run_records),
        "trace_methods": methods,
        "campaign_actions": names,
        "condition_audit": condition_audit,
        "analysis_artifacts_verified": analysis_ready,
        "analysis_artifacts": analysis_artifacts,
        "codex_item_type_counts": dict(sorted(item_types.items())),
        "codex_mcp_tool_names": mcp_names,
        "successful_command_executions": successful_commands,
        "forbidden_item_types": forbidden,
        "model_usage": job_log.get("model_usage"),
        "final_message": (
            final_message.read_text(encoding="utf-8") if final_message.is_file() else None
        ),
    }
    output.write_text(
        json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=("evidencetree", "no_evidencetree"),
        required=True,
    )
    parser.add_argument("--codex", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--secret-file", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--final-message", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--confirmation-seed", default=0, type=int)
    args = parser.parse_args()
    task_tmp = Path(os.environ["EVIDENCETREE_TASK_TMPDIR"]).resolve()
    for path, label in (
        (args.log, "log"),
        (args.summary, "summary"),
        (args.final_message, "final message"),
        (args.workspace, "workspace"),
        (args.runtime_root, "runtime root"),
        (args.campaign_root, "campaign root"),
        (args.trace, "trace"),
    ):
        _inside(path, task_tmp, label)
    args.workspace.mkdir(parents=True, exist_ok=True)
    args.campaign_root.mkdir(parents=True, exist_ok=True)
    init_ledger(args.ledger.resolve())
    command = build_codex_command(
        condition=args.condition,
        codex=args.codex.resolve(),
        python=args.python.resolve(),
        project_root=args.project_root.resolve(),
        workspace=args.workspace.resolve(),
        runtime_root=args.runtime_root.resolve(),
        campaign_root=args.campaign_root.resolve(),
        trace=args.trace.resolve(),
        final_message=args.final_message.resolve(),
        confirmation_seed=args.confirmation_seed,
    )
    status = run_authenticated(
        codex=args.codex.resolve(),
        secret_file=args.secret_file.resolve(),
        ledger=args.ledger.resolve(),
        stage="smoke",
        episode_id=(f"interleaved-{args.condition}-{os.environ['SLURM_JOB_ID']}"),
        reservation_usd=RESERVATION_USD,
        local_tmp=task_tmp,
        log_path=args.log.resolve(),
        command=command,
        command_timeout_seconds=42_000,
    )
    if not args.log.is_file():
        return status or 65
    try:
        summary = summarize_episode(
            condition=args.condition,
            log=args.log.resolve(),
            trace=args.trace.resolve(),
            final_message=args.final_message.resolve(),
            output=args.summary.resolve(),
            workspace=args.workspace.resolve(),
            campaign_root=args.campaign_root.resolve(),
            confirmation_seed=args.confirmation_seed,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return status or 65
    return 0 if status == 0 and summary["completed"] is True else status or 65


if __name__ == "__main__":
    raise SystemExit(main())
