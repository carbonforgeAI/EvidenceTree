"""Run exactly two authenticated turns of the fixed LLMServingSim fallback."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import traceback
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.llmservingsim_discovery.infra.budget import (
    init_ledger,
    reserve,
    settle,
)
from benchmarks.llmservingsim_discovery.infra.pins import INFRA_ROOT
from benchmarks.llmservingsim_discovery.infra.safe_codex import (
    _parse_one_turn_usage,
    _private_codex_home,
    _read_private_secret,
)
from benchmarks.llmservingsim_discovery.infra.secret_safety import (
    assert_secret_absent,
    redact_argv,
    redact_text,
    safe_subprocess_environment,
)
from benchmarks.llmservingsim_mcp_pilot import verify_trace
from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import (
    INTERLEAVED_RUN_ID,
    CampaignAuditLog,
    CampaignCondition,
)
from benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit import (
    verify_launch_receipt,
)
from benchmarks.llmservingsim_mcp_pilot.two_turn_fallback import (
    TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION,
    TWO_TURN_CAMPAIGN_LABEL,
    TWO_TURN_EXPERIMENTS,
    TWO_TURN_GLOBAL_EVALUATOR_SEED,
    TWO_TURN_MODEL_CALLS,
    TWO_TURN_POLICY_RUNS,
    TWO_TURN_STATE_SCHEMA_VERSION,
    load_two_turn_precommit,
    validate_final_analysis_binding,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json
from evidence_tree.replay import load_snapshot, verify_run
from slurm.llmservingsim_mcp_pilot.run_interleaved_scientist import (
    DISABLED_CODEX_FEATURES,
    FORBIDDEN_ITEM_TYPES,
    MODEL,
    REASONING_EFFORT,
    _analysis_ready,
    _event_items,
    _filesystem_toml,
    _inside,
    _interleaving_is_valid,
    _toml,
    _uses_one_matched_cache_pair,
)

RESULT_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-fallback-episode.v1"
MODEL_CALL_AUDIT_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-model-call.v1"
AUTHENTICATION_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-authentication.v1"
RESERVATION_USD = "10.00"
TURN_TIMEOUT_SECONDS = 42_000

_COMMON_TURN_ONE = """You are a scientific investigator with a live black-box
LLM-serving laboratory. This is the first of exactly two planned turns in the
same Codex thread. Use only the LLMServingSim MCP and local Python in the
scratch workspace. Do not browse, inspect implementation/private state, or use
parallel lab calls.

A lab call may take up to twenty-five minutes to return, and a hung or
stalled run returns a retryable timeout error within that window. While a call
is pending, keep waiting; never
end the turn with a call still in progress. If a call fails with a timeout
error, the run left no result and consumed no protected observation; retry
the same call.
Work tersely: keep messages to one short sentence, never restate tool
results, and never emit filler while waiting.
Call lab_status exactly once. State a falsifiable question. Run distinct,
sequential matched cache-off/cache-on experiments, one pair at a time. Analyze
the native workload JSONL, per-request CSV, and aggregate-energy JSON with a
standard-library analysis.py. Join requests by (instance id, request id), never
row position, and never assign aggregate energy to individual requests. Keep
analysis.json, study_manifest.json, and REPORT.md current. In
study_manifest.json record, for every experiment, its experiment id and
every native artifact sha256 string exactly as returned by run_experiment.
Include boundary
conditions, replication across realizations, and adaptive follow-ups. Complete
exactly eight public experiments (sixteen policy runs, two per experiment) in
this turn. Turn two cannot run any new public experiment.
"""

_ET_TURN_ONE = (
    _COMMON_TURN_ONE
    + """

This is the EvidenceTree arm. Run enough initial experiments to motivate a
factor-interaction claim A, freeze it, and advance it one protected observation
at a time until terminal (supported or inconclusive; a claim reaches a
terminal state after at most eight protected observations). The lab blocks
advancing only ONCE per episode: after your first two protected observations
it requires one public experiment before further advances, and that single
required return unblocks advancing permanently. After it, advance claim A
consecutively to terminal; do not spend public experiments between
observations, because up to eight protected observations never consume the
public experiment budget.

Budget your eight experiments so the checkpoint stays reachable: the
checkpoint requires at least one public experiment run strictly AFTER claim A
becomes terminal and BEFORE claim B is registered. So freeze claim A early,
spend at most seven experiments before claim A is terminal, and keep at least
one in reserve. Once claim A is terminal, run your remaining experiment(s) to
reach exactly eight total, then freeze a scientifically distinct claim B whose
evidence_experiment_ids cite at least one experiment run after claim A became
terminal. Do not advance B. Call checkpoint_turn only when claim A is terminal
and claim B is active. Do not call finish_run. Compute analysis.json's SHA-256
and pass it to checkpoint_turn. After the checkpoint succeeds, stop immediately
and end with
LLMSERVINGSIM_TWO_TURN_CHECKPOINT.
"""
)

_CONTROL_TURN_ONE = (
    _COMMON_TURN_ONE
    + """

This is the no-EvidenceTree arm. No protected outcomes exist. Reach exactly
eight public experiments, complete the native analysis, and freeze exactly two
scientifically distinct typed candidate claims. Do not select a final claim and
do not call finish_run. Compute analysis.json's SHA-256 and pass it to
checkpoint_turn, then stop immediately and end
with LLMSERVINGSIM_TWO_TURN_CHECKPOINT.
"""
)

_BINDING_SPEC = f"""
Before calling finish_run, set the "two_turn_provenance" key of analysis.json
to exactly this object, filling only the <...> placeholders and changing no
key name or fixed string:

{{"schema_version": "{TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION}",
 "campaign_label": "{TWO_TURN_CAMPAIGN_LABEL}",
 "condition": "<your condition>",
 "turn1_checkpoint_record_sha256": "<the checkpoint_record_sha256 that
checkpoint_turn returned in turn one>",
 "claim_b_final": {{"claim_id": "<claim B id>", "state": "<claim B final
state>", "observation_count": <claim B observation count>}},
 "selected_claim_id": "<your selected claim id>"}}

Also append these three exact lines to REPORT.md, with the same values:

Two-turn checkpoint: <the same checkpoint_record_sha256>
Claim B final: <claim B id> | <claim B final state> | observations=<count>
Selected claim: <your selected claim id>

Ensure study_manifest.json contains, for every experiment id you cite in
evidence_experiment_ids, that experiment id and every native artifact
sha256 from its run_experiment result. Then compute analysis.json's SHA-256
and call finish_run with a report containing exactly these six fields:
selected_claim_id, conclusion, scientific_summary, caveats,
evidence_experiment_ids, analysis_artifact_sha256.
"""

_ET_TURN_TWO = f"""Continue the same investigation. This is the second and final
planned turn. The durable MCP has resumed the exact simulator trace,
EvidenceTree ledger, and turn-one checkpoint. Do not call lab_status, run a new
experiment, or register another claim. List claims, identify active claim B,
and advance it one protected observation at a time until terminal. A call may
take up to twenty-five minutes; keep waiting while it is pending, and if an
advance fails with a timeout error, it consumed no observation; retry it. Update
analysis.json and REPORT.md to distinguish exploratory findings from both
protected outcomes; preserve study_manifest.json.
{_BINDING_SPEC}
Your condition is "evidencetree". Claim B is the claim left active at the
turn-one checkpoint; use the state and observation count returned by your
final advance_claim call for it. Select one frozen claim and make conclusion
equal to its EvidenceTree state. End with
LLMSERVINGSIM_TWO_TURN_ET_DONE.
"""

_CONTROL_TURN_TWO = f"""Continue the same investigation. This is the second and
final planned turn. The durable MCP has resumed the exact simulator trace and
the two immutable candidate claims from turn one. Do not call lab_status or
register another claim, and do not run a new public experiment. Update
analysis.py, analysis.json, study_manifest.json, and REPORT.md, then select
exactly one frozen claim.
{_BINDING_SPEC}
Your condition is "no_evidencetree". Claim B is the second claim you
registered in turn one; its final state is "frozen_unvalidated" and its
observation_count is 0, even if it is the claim you select. Make conclusion
"unvalidated". End with
LLMSERVINGSIM_TWO_TURN_CONTROL_DONE.
"""


def turn_prompt(condition: CampaignCondition, turn_index: int) -> str:
    if (condition, turn_index) == ("evidencetree", 1):
        return _ET_TURN_ONE
    if (condition, turn_index) == ("evidencetree", 2):
        return _ET_TURN_TWO
    if (condition, turn_index) == ("no_evidencetree", 1):
        return _CONTROL_TURN_ONE
    if (condition, turn_index) == ("no_evidencetree", 2):
        return _CONTROL_TURN_TWO
    raise ValueError("condition and turn_index must identify one planned turn")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = value.encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _write_json(path: Path, value: object) -> None:
    _write_text(path, canonical_json(value) + "\n")


def _thread_id(output: str) -> str | None:
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, Mapping):
            continue
        value = event.get("thread_id")
        if not isinstance(value, str) and isinstance(event.get("params"), Mapping):
            value = event["params"].get("thread_id")
        if isinstance(value, str) and value:
            return value
    return None


def _aggregate_usage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    token_fields = (
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_output_tokens",
    )
    totals = {field: 0 for field in token_fields}
    cost = 0.0
    for record in records:
        wrapper = record["usage"]
        tokens = wrapper["usage"]
        for field in token_fields:
            totals[field] += int(tokens[field])
        cost += float(wrapper["nominal_estimated_api_cost_usd"])
    return {
        "codex_turns": len(records),
        "usage": totals,
        "nominal_estimated_api_cost_usd": cost,
        "per_turn": [dict(record) for record in records],
    }


def build_codex_turn_command(
    *,
    condition: CampaignCondition,
    turn_index: int,
    thread_id: str | None,
    codex: Path,
    python: Path,
    project_root: Path,
    workspace: Path,
    runtime_root: Path,
    campaign_root: Path,
    trace: Path,
    final_message: Path,
    confirmation_seed: int,
    precommit: Path,
) -> list[str]:
    if (turn_index == 1) != (thread_id is None):
        raise ValueError("turn one starts a thread and turn two resumes it")
    profile = "llmservingsim-two-turn-fallback"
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
    # Bind a task-local copy of the infra directory into the simulator
    # container: an NFS read stalling inside the container leaves the process
    # in uninterruptible sleep, beyond the reach of any timeout.
    local_infra = runtime_root / "infra-local"
    if not local_infra.is_dir():
        shutil.copytree(
            INFRA_ROOT, local_infra, ignore=shutil.ignore_patterns("__pycache__")
        )
    server_args = [
        "-B",
        "-m",
        "benchmarks.llmservingsim_mcp_pilot.two_turn_fallback",
        "--condition",
        condition,
        "--turn-index",
        str(turn_index),
        "--precommit",
        str(precommit),
        "--run-root",
        str(campaign_root),
        "--runtime-root",
        str(runtime_root),
        "--trace",
        str(trace),
        "--engine",
        "singularity",
        "--max-experiments",
        str(TWO_TURN_EXPERIMENTS),
        "--max-policy-evaluations",
        str(TWO_TURN_POLICY_RUNS),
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
        (f"{prefix}.tool_timeout_sec", 3_600),
        (f"{prefix}.supports_parallel_tool_calls", False),
        (f"{prefix}.env.HOME", str(mcp_home)),
        (f"{prefix}.env.PATH", os.environ.get("PATH", "/usr/bin:/bin")),
        (f"{prefix}.env.PYTHONPATH", pythonpath),
        (f"{prefix}.env.PYTHONDONTWRITEBYTECODE", "1"),
        (f"{prefix}.env.PYTHONNOUSERSITE", "1"),
        (f"{prefix}.env.EVIDENCETREE_CONTAINER_INFRA", str(local_infra)),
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
    ]
    if turn_index == 2:
        command.append("resume")
    command.extend(
        [
            "--model",
            MODEL,
            "--ignore-user-config",
            "--strict-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--output-last-message",
            str(final_message),
        ]
    )
    if turn_index == 1:
        command.extend(("--color", "never", "--cd", str(workspace)))
    else:
        overrides.insert(0, ("sandbox_mode", "workspace-write"))
    command.extend(("--config", f"default_permissions={_toml(profile)}"))
    command.extend(
        (
            "--config",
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
            ),
        )
    )
    command.extend(("--config", f"permissions.{profile}.network.enabled=false"))
    command.extend(("--config", "skills.config=[]"))
    for key, value in overrides:
        command.extend(("--config", f"{key}={_toml(value)}"))
    for feature in DISABLED_CODEX_FEATURES:
        command.extend(("--disable", feature))
    if thread_id is not None:
        command.append(thread_id)
    command.append(turn_prompt(condition, turn_index))
    return command


def _checkpoint_receipt(
    campaign_root: Path, workspace: Path, turn_root: Path
) -> dict[str, Any]:
    actions = list(
        CampaignAuditLog(campaign_root / "private" / "campaign-actions.jsonl").records()
    )
    checkpoints = [item for item in actions if item["action"] == "checkpoint_turn_1"]
    if len(checkpoints) != 1:
        raise ValueError("turn one did not create exactly one campaign checkpoint")
    checkpoint = checkpoints[0]
    analysis = workspace / "analysis.json"
    if analysis.is_symlink() or not analysis.is_file():
        raise ValueError("turn one checkpoint has no regular analysis.json")
    expected_analysis = checkpoint["payload"].get("analysis_artifact_sha256")
    if expected_analysis != _sha256_file(analysis):
        raise ValueError("turn-one analysis.json differs from its checkpoint digest")
    checkpoint_analysis = turn_root / "analysis-at-checkpoint.json"
    shutil.copyfile(analysis, checkpoint_analysis)
    os.chmod(checkpoint_analysis, 0o600)
    state_path = campaign_root / "private" / "two-turn-facade-state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if (
        state.get("schema_version") != TWO_TURN_STATE_SCHEMA_VERSION
        or state.get("checkpoint_record_sha256") != checkpoint["record_sha256"]
        or state.get("audit_head_sha256") != actions[-1]["record_sha256"]
    ):
        raise ValueError("durable facade state does not authenticate its checkpoint")
    return {
        "checkpoint_record_sha256": checkpoint["record_sha256"],
        "campaign_action_head_sha256": actions[-1]["record_sha256"],
        "facade_state_sha256": _sha256_file(state_path),
        "analysis_at_checkpoint_sha256": _sha256_file(checkpoint_analysis),
    }


def _run_call(
    command: list[str],
    *,
    environment: Mapping[str, str],
    cwd: Path,
    timeout: int,
) -> tuple[int, str, str, float]:
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            cwd=cwd,
            env=dict(environment),
            timeout=timeout,
        )
        return (
            completed.returncode,
            completed.stdout or "",
            completed.stderr or "",
            time.monotonic() - started,
        )
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return 124, stdout, stderr + "\nTimeoutExpired\n", time.monotonic() - started


def _append_call_audit(
    records: list[dict[str, Any]],
    *,
    turn_index: int,
    prompt_path: Path,
    transcript_path: Path,
    stderr_path: Path,
    final_message_path: Path,
    return_code: int,
    wall_time_seconds: float,
    thread_id: str,
    usage: Mapping[str, Any],
    checkpoint: Mapping[str, Any] | None,
) -> None:
    previous = "0" * 64 if not records else records[-1]["record_sha256"]
    record: dict[str, Any] = {
        "schema_version": MODEL_CALL_AUDIT_SCHEMA_VERSION,
        "sequence": len(records) + 1,
        "previous_sha256": previous,
        "turn_index": turn_index,
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "thread_id": thread_id,
        "return_code": return_code,
        "wall_time_seconds": wall_time_seconds,
        "prompt_sha256": _sha256_file(prompt_path),
        "transcript_sha256": _sha256_file(transcript_path),
        "stderr_sha256": _sha256_file(stderr_path),
        "final_message_sha256": _sha256_file(final_message_path),
        "usage": dict(usage),
        "checkpoint_after_turn": None if checkpoint is None else dict(checkpoint),
    }
    record["record_sha256"] = hashlib.sha256(canonical_json(record).encode()).hexdigest()
    records.append(record)


def run_authenticated_two_turns(
    *,
    condition: CampaignCondition,
    codex: Path,
    python: Path,
    secret_file: Path,
    ledger: Path,
    project_root: Path,
    workspace: Path,
    runtime_root: Path,
    campaign_root: Path,
    trace: Path,
    confirmation_seed: int,
    precommit: Path,
    launch_receipt: Path,
    run_root: Path,
    frozen_evaluator_source: Path,
    evaluator_setup_root: Path,
    array_job_id: str,
    turns_root: Path,
    authentication_output: Path,
) -> int:
    """Authenticate once, then start and resume one Codex thread exactly once."""

    task_tmp = Path(os.environ["EVIDENCETREE_TASK_TMPDIR"]).resolve()
    if not turns_root.resolve().is_relative_to(task_tmp):
        raise ValueError("turn transcripts must remain in task-local scratch")
    execution_verification = verify_launch_receipt(
        receipt_path=launch_receipt,
        precommit_path=precommit,
        staged_source=project_root,
        run_root=run_root,
        frozen_evaluator_source=frozen_evaluator_source,
        evaluator_setup_root=evaluator_setup_root,
        array_job_id=array_job_id,
    )
    precommit_value = load_two_turn_precommit(precommit)
    precommit_sha256 = hashlib.sha256(canonical_json(precommit_value).encode()).hexdigest()
    secret = _read_private_secret(secret_file)
    sensitive_values = [secret]
    episode_id = f"two-turn-{condition}-{os.environ['SLURM_JOB_ID']}"
    reserve(ledger, "smoke", episode_id, RESERVATION_USD)
    turn_audit: list[dict[str, Any]] = []
    login_output = ""
    status = 65
    thread_id: str | None = None
    checkpoint: dict[str, Any] | None = None
    turns_root.mkdir(parents=True, exist_ok=True)
    try:
        with _private_codex_home(task_tmp) as codex_home:
            environment = safe_subprocess_environment()
            environment.update(
                {
                    "CODEX_HOME": str(codex_home),
                    "OTEL_SDK_DISABLED": "true",
                    "CODEX_DISABLE_ANALYTICS": "1",
                }
            )
            login = subprocess.run(
                [
                    str(codex),
                    "login",
                    "--with-api-key",
                    "-c",
                    "features.plugins=false",
                    "-c",
                    "features.multi_agent=false",
                ],
                input=secret + "\n",
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
                env=environment,
                timeout=60,
            )
            login_output = redact_text(login.stdout, sensitive_values)
            secret = ""
            if login.returncode != 0:
                raise RuntimeError(f"Codex API-key login failed: {login_output[-1000:]}")
            auth_json = codex_home / "auth.json"
            if auth_json.exists():
                os.chmod(auth_json, 0o600)
            for turn_index in (1, 2):
                turn_root = turns_root / f"turn-{turn_index}"
                turn_root.mkdir(parents=True, exist_ok=False)
                prompt_path = turn_root / "prompt.txt"
                transcript_path = turn_root / "transcript.jsonl"
                stderr_path = turn_root / "stderr.txt"
                final_message_path = turn_root / "final-message.txt"
                _write_text(prompt_path, turn_prompt(condition, turn_index))
                command = build_codex_turn_command(
                    condition=condition,
                    turn_index=turn_index,
                    thread_id=thread_id,
                    codex=codex,
                    python=python,
                    project_root=project_root,
                    workspace=workspace,
                    runtime_root=runtime_root,
                    campaign_root=campaign_root,
                    trace=trace,
                    final_message=final_message_path,
                    confirmation_seed=confirmation_seed,
                    precommit=precommit,
                )
                assert_secret_absent(command, sensitive_values)
                _write_json(
                    turn_root / "call-start.json",
                    {
                        "schema_version": AUTHENTICATION_SCHEMA_VERSION,
                        "turn_index": turn_index,
                        "thread_id_before_turn": thread_id,
                        "prompt_sha256": _sha256_file(prompt_path),
                        "command_redacted": redact_argv(command, sensitive_values),
                        "started_monotonic_recorded": True,
                    },
                )
                return_code, stdout, stderr, wall_time = _run_call(
                    command,
                    environment=environment,
                    cwd=workspace,
                    timeout=TURN_TIMEOUT_SECONDS,
                )
                stdout = redact_text(stdout, sensitive_values)
                stderr = redact_text(stderr, sensitive_values)
                _write_text(transcript_path, stdout)
                _write_text(stderr_path, stderr)
                if not final_message_path.is_file():
                    _write_text(final_message_path, "")
                observed_thread = _thread_id(stdout)
                usage = _parse_one_turn_usage(stdout)
                expected_marker = (
                    "LLMSERVINGSIM_TWO_TURN_CHECKPOINT"
                    if turn_index == 1
                    else (
                        "LLMSERVINGSIM_TWO_TURN_ET_DONE"
                        if condition == "evidencetree"
                        else "LLMSERVINGSIM_TWO_TURN_CONTROL_DONE"
                    )
                )
                final_text = final_message_path.read_text(encoding="utf-8").rstrip()
                continuity = observed_thread is not None and (
                    thread_id is None or observed_thread == thread_id
                )
                if (
                    return_code != 0
                    or not continuity
                    or not final_text.endswith(expected_marker)
                ):
                    raise RuntimeError(
                        f"planned turn {turn_index} failed its process/session marker audit"
                    )
                thread_id = observed_thread
                if turn_index == 1:
                    checkpoint = _checkpoint_receipt(campaign_root, workspace, turn_root)
                _append_call_audit(
                    turn_audit,
                    turn_index=turn_index,
                    prompt_path=prompt_path,
                    transcript_path=transcript_path,
                    stderr_path=stderr_path,
                    final_message_path=final_message_path,
                    return_code=return_code,
                    wall_time_seconds=wall_time,
                    thread_id=thread_id,
                    usage=usage,
                    checkpoint=checkpoint if turn_index == 1 else None,
                )
                _write_json(
                    turn_root / "call-end.json",
                    {
                        "schema_version": AUTHENTICATION_SCHEMA_VERSION,
                        "turn_index": turn_index,
                        "thread_id_after_turn": thread_id,
                        "return_code": return_code,
                        "wall_time_seconds": wall_time,
                        "transcript_sha256": _sha256_file(transcript_path),
                        "final_message_sha256": _sha256_file(final_message_path),
                    },
                )
            status = 0
    finally:
        settle(ledger, "smoke", episode_id)
        call_audit_path = authentication_output.parent / "model-call-audit.jsonl"
        if turn_audit:
            _write_text(
                call_audit_path,
                "".join(canonical_json(record) + "\n" for record in turn_audit),
            )
        authentication = {
            "schema_version": AUTHENTICATION_SCHEMA_VERSION,
            "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
            "condition": condition,
            "planned_model_calls": TWO_TURN_MODEL_CALLS,
            "completed_model_calls": len(turn_audit),
            "same_codex_thread": (
                len(turn_audit) == 2
                and len({item["thread_id"] for item in turn_audit}) == 1
            ),
            "thread_id": thread_id,
            "precommit_sha256": precommit_sha256,
            "launch_receipt_sha256": execution_verification["launch_receipt_sha256"],
            "source_tree_sha256": execution_verification["source_tree_sha256"],
            "array_job_id": execution_verification["array_job_id"],
            "evaluator_output_gate_at_runner_start": execution_verification[
                "evaluator_output_gate"
            ],
            "precommit_evaluator_design_sha256": precommit_value["evaluator"][
                "design_sha256"
            ],
            "login_output_redacted": login_output,
            "model_call_audit_sha256": (
                _sha256_file(call_audit_path) if call_audit_path.is_file() else None
            ),
            "turn_record_sha256": [item["record_sha256"] for item in turn_audit],
            "checkpoint": checkpoint,
            "status": "completed" if status == 0 else "failed",
        }
        _write_json(authentication_output, authentication)
    return status


def _load_call_audit(path: Path, turns_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    previous = "0" * 64
    for sequence, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        record = json.loads(line)
        supplied = record.pop("record_sha256")
        expected = hashlib.sha256(canonical_json(record).encode()).hexdigest()
        record["record_sha256"] = supplied
        turn_root = turns_root / f"turn-{sequence}"
        if (
            record.get("schema_version") != MODEL_CALL_AUDIT_SCHEMA_VERSION
            or record.get("sequence") != sequence
            or record.get("previous_sha256") != previous
            or supplied != expected
            or record.get("turn_index") != sequence
            or record.get("transcript_sha256")
            != _sha256_file(turn_root / "transcript.jsonl")
            or record.get("prompt_sha256") != _sha256_file(turn_root / "prompt.txt")
            or record.get("final_message_sha256")
            != _sha256_file(turn_root / "final-message.txt")
        ):
            raise ValueError("two-turn model-call audit chain is invalid")
        _parse_one_turn_usage((turn_root / "transcript.jsonl").read_text(encoding="utf-8"))
        previous = supplied
        records.append(record)
    if (
        len(records) != TWO_TURN_MODEL_CALLS
        or len({item["thread_id"] for item in records}) != 1
    ):
        raise ValueError("episode must authenticate two calls in one Codex thread")
    return records


def summarize_episode(
    *,
    condition: CampaignCondition,
    trace: Path,
    output: Path,
    workspace: Path,
    campaign_root: Path,
    turns_root: Path,
    authentication_path: Path,
    precommit_path: Path,
    launch_receipt_path: Path,
    confirmation_seed: int,
) -> dict[str, Any]:
    records = verify_trace(trace)
    run_records = [item for item in records if item["method"] == "run_experiment"]
    methods = [item["method"] for item in records]
    actions = list(
        CampaignAuditLog(campaign_root / "private" / "campaign-actions.jsonl").records()
    )
    names = [item["action"] for item in actions]
    checkpoints = [item for item in actions if item["action"] == "checkpoint_turn_1"]
    call_audit_path = authentication_path.parent / "model-call-audit.jsonl"
    calls = _load_call_audit(call_audit_path, turns_root)
    authentication = json.loads(authentication_path.read_text(encoding="utf-8"))
    precommit = load_two_turn_precommit(precommit_path)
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
    analysis_ready, analysis_artifacts = _analysis_ready(workspace)
    item_types: Counter[str] = Counter()
    mcp_names: list[str] = []
    successful_commands = 0
    forbidden: set[str] = set()
    for turn_index in (1, 2):
        text = (turns_root / f"turn-{turn_index}" / "transcript.jsonl").read_text(
            encoding="utf-8"
        )
        counts, names_for_turn, commands = _event_items(text)
        item_types.update(counts)
        mcp_names.extend(names_for_turn)
        successful_commands += commands
        forbidden.update(set(counts) & FORBIDDEN_ITEM_TYPES)
    trace_ok = bool(
        methods[:1] == ["lab_status"]
        and methods.count("lab_status") == 1
        and all(item == "run_experiment" for item in methods[1:])
        and len(run_records) == TWO_TURN_EXPERIMENTS
        and sum(len(item["params"]["policy_ids"]) for item in run_records)
        == TWO_TURN_POLICY_RUNS
        and all(_uses_one_matched_cache_pair(item) for item in run_records)
        and len({item["result"]["request_digest"] for item in run_records})
        == len(run_records)
    )
    checkpoint_ok = bool(
        len(checkpoints) == 1
        and checkpoints[0]["payload"].get("final_selection_frozen") is False
        and names.index("checkpoint_turn_1") < names.index("finish_run")
        and calls[0].get("checkpoint_after_turn", {}).get("checkpoint_record_sha256")
        == checkpoints[0]["record_sha256"]
        and checkpoints[0]["payload"].get("experiment_count") == TWO_TURN_EXPERIMENTS
        and checkpoints[0]["payload"].get("policy_run_count") == TWO_TURN_POLICY_RUNS
    )
    evaluator_ok = bool(
        evaluator_commitment.get("design_sha256") == evaluator_digest
        and evaluator_digest == precommit["evaluator"]["design_sha256"]
        and evaluator_commitment.get("tape_status") == "committed_not_instantiated"
        and evaluator_design.get("confirmation_seed") == TWO_TURN_GLOBAL_EVALUATOR_SEED
        and evaluator_design.get("instantiated_during_scientist_episode") is False
        and names[:2] == ["preregister_evaluator", "bind_two_turn_precommit"]
    )
    if condition == "evidencetree":
        run_dir = campaign_root / "private" / "evidence-tree" / INTERLEAVED_RUN_ID
        evidence_audit = verify_run(run_dir)
        snapshot = load_snapshot(run_dir)
        families = list(snapshot.claims.values())
        condition_ok = bool(
            evidence_audit.get("verified") is True
            and evidence_audit.get("finished") is True
            and len(families) == 2
            and all(item.active_verification_id is None for item in families)
            and _interleaving_is_valid(actions)
        )
        condition_audit: dict[str, Any] = {
            "evidence_tree": evidence_audit,
            "claim_families": len(families),
            "verification_count": sum(len(item.verification_ids) for item in families),
            "interleaving_valid": _interleaving_is_valid(actions),
            "evaluator_design_sha256": evaluator_digest,
            "evaluator_preregistered": evaluator_ok,
            "two_turn_checkpoint_verified": checkpoint_ok,
        }
        claim_b_id = checkpoints[0]["payload"]["claim_ids_in_order"][1]
        claim_b_updates = [
            item["payload"]
            for item in actions
            if item["action"] == "advance_claim"
            and item["payload"].get("claim_id") == claim_b_id
        ]
        if not claim_b_updates:
            raise ValueError("claim B has no second-turn protected observations")
        claim_b_state = claim_b_updates[-1].get("state")
        claim_b_observations = claim_b_updates[-1].get("observations")
        selected_claim_id = snapshot.summary.get("selected_claim_id")
    else:
        submission_path = campaign_root / "private" / "control-submission.json"
        submission = json.loads(submission_path.read_text(encoding="utf-8"))
        untouched = bool(
            submission.get("evaluator_tape_status") == "not_instantiated"
            and submission.get("evaluator_commitment_sha256") == evaluator_digest
            and not (campaign_root / "private" / "evidence-tree").exists()
            and not (campaign_root / "private" / "sealed-confirmation").exists()
        )
        condition_ok = bool(
            names.count("advance_claim") == 0
            and names.count("register_serving_claim") == 2
            and names[-1:] == ["finish_run"]
            and untouched
        )
        condition_audit = {
            "submission_sha256": _sha256_file(submission_path),
            "evaluator_tape_untouched": untouched,
            "selected_claim_id": submission["final_report"]["selected_claim_id"],
            "evaluator_design_sha256": evaluator_digest,
            "evaluator_preregistered": evaluator_ok,
            "two_turn_checkpoint_verified": checkpoint_ok,
        }
        claim_b_id = checkpoints[0]["payload"]["claim_ids_in_order"][1]
        claim_b_state = "frozen_unvalidated"
        claim_b_observations = 0
        selected_claim_id = submission["final_report"]["selected_claim_id"]
    if (
        not isinstance(claim_b_state, str)
        or claim_b_state not in {"supported", "inconclusive", "frozen_unvalidated"}
        or isinstance(claim_b_observations, bool)
        or not isinstance(claim_b_observations, int)
        or claim_b_observations < 0
        or not isinstance(selected_claim_id, str)
    ):
        raise ValueError("final claim-B or selected-claim state is malformed")
    final_analysis_binding = validate_final_analysis_binding(
        analysis_path=workspace / "analysis.json",
        report_path=workspace / "REPORT.md",
        condition=condition,
        checkpoint_record_sha256=checkpoints[0]["record_sha256"],
        claim_b_id=claim_b_id,
        claim_b_final_state=claim_b_state,
        claim_b_final_observations=claim_b_observations,
        selected_claim_id=selected_claim_id,
    )
    expected_turn_markers = (
        "LLMSERVINGSIM_TWO_TURN_CHECKPOINT",
        (
            "LLMSERVINGSIM_TWO_TURN_ET_DONE"
            if condition == "evidencetree"
            else "LLMSERVINGSIM_TWO_TURN_CONTROL_DONE"
        ),
    )
    markers_ok = all(
        (turns_root / f"turn-{turn_index}" / "final-message.txt")
        .read_text(encoding="utf-8")
        .rstrip()
        .endswith(marker)
        for turn_index, marker in enumerate(expected_turn_markers, 1)
    )
    completed = bool(
        trace_ok
        and checkpoint_ok
        and evaluator_ok
        and condition_ok
        and analysis_ready
        and successful_commands > 0
        and not forbidden
        and markers_ok
        and authentication.get("completed_model_calls") == TWO_TURN_MODEL_CALLS
        and authentication.get("same_codex_thread") is True
        and authentication.get("precommit_sha256")
        == hashlib.sha256(canonical_json(precommit).encode()).hexdigest()
        and authentication.get("launch_receipt_sha256") == _sha256_file(launch_receipt_path)
        and authentication.get("source_tree_sha256")
        == precommit["source_tree_manifest"]["tree_sha256"]
        and names[-1:] == ["finish_run"]
    )
    summary = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "completed": completed,
        "condition": condition,
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "model_calls": TWO_TURN_MODEL_CALLS,
        "same_codex_thread": authentication.get("same_codex_thread"),
        "confirmation_seed": confirmation_seed,
        "experiment_budget": TWO_TURN_EXPERIMENTS,
        "policy_evaluation_budget": TWO_TURN_POLICY_RUNS,
        "unique_experiments": len(run_records),
        "trace_methods": methods,
        "campaign_actions": names,
        "checkpoint_record_sha256": checkpoints[0]["record_sha256"]
        if checkpoint_ok
        else None,
        "condition_audit": condition_audit,
        "analysis_artifacts_verified": analysis_ready,
        "analysis_artifacts": analysis_artifacts,
        "codex_item_type_counts": dict(sorted(item_types.items())),
        "codex_mcp_tool_names": mcp_names,
        "successful_command_executions": successful_commands,
        "forbidden_item_types": sorted(forbidden),
        "model_usage": _aggregate_usage(calls),
        "model_call_audit_sha256": _sha256_file(call_audit_path),
        "authentication_sha256": _sha256_file(authentication_path),
        "precommit_sha256": hashlib.sha256(canonical_json(precommit).encode()).hexdigest(),
        "launch_receipt_sha256": _sha256_file(launch_receipt_path),
        "source_tree_sha256": precommit["source_tree_manifest"]["tree_sha256"],
        "final_analysis_binding": final_analysis_binding,
        "turn_final_messages": [
            (turns_root / f"turn-{index}" / "final-message.txt").read_text(encoding="utf-8")
            for index in (1, 2)
        ],
    }
    _write_json(output, summary)
    return summary


def _write_failure_note(directory: Path, stage: str) -> None:
    """Persist the swallowed failure cause so a failed cell stays diagnosable."""

    try:
        note = f"stage: {stage}\n{traceback.format_exc()}"
        (directory / "summary-error.txt").write_text(note, encoding="utf-8")
    except OSError:
        pass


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
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--turns-root", required=True, type=Path)
    parser.add_argument("--authentication", required=True, type=Path)
    parser.add_argument("--precommit", required=True, type=Path)
    parser.add_argument("--launch-receipt", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--frozen-evaluator-source", required=True, type=Path)
    parser.add_argument("--evaluator-setup-root", required=True, type=Path)
    parser.add_argument("--array-job-id", required=True)
    parser.add_argument("--confirmation-seed", required=True, type=int)
    args = parser.parse_args()
    task_tmp = Path(os.environ["EVIDENCETREE_TASK_TMPDIR"]).resolve()
    for path, label in (
        (args.summary, "summary"),
        (args.workspace, "workspace"),
        (args.runtime_root, "runtime root"),
        (args.campaign_root, "campaign root"),
        (args.trace, "trace"),
        (args.turns_root, "turns root"),
        (args.authentication, "authentication"),
    ):
        _inside(path, task_tmp, label)
    args.workspace.mkdir(parents=True, exist_ok=True)
    args.campaign_root.mkdir(parents=True, exist_ok=True)
    init_ledger(args.ledger.resolve())
    try:
        status = run_authenticated_two_turns(
            condition=args.condition,
            codex=args.codex.resolve(),
            python=args.python.resolve(),
            secret_file=args.secret_file.resolve(),
            ledger=args.ledger.resolve(),
            project_root=args.project_root.resolve(),
            workspace=args.workspace.resolve(),
            runtime_root=args.runtime_root.resolve(),
            campaign_root=args.campaign_root.resolve(),
            trace=args.trace.resolve(),
            confirmation_seed=args.confirmation_seed,
            precommit=args.precommit.resolve(),
            launch_receipt=args.launch_receipt.resolve(),
            run_root=args.run_root.resolve(),
            frozen_evaluator_source=args.frozen_evaluator_source.resolve(),
            evaluator_setup_root=args.evaluator_setup_root.resolve(),
            array_job_id=args.array_job_id,
            turns_root=args.turns_root.resolve(),
            authentication_output=args.authentication.resolve(),
        )
    except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        _write_failure_note(args.authentication.resolve().parent, "run_episode")
        return 65
    if status != 0:
        return status
    try:
        summary = summarize_episode(
            condition=args.condition,
            trace=args.trace.resolve(),
            output=args.summary.resolve(),
            workspace=args.workspace.resolve(),
            campaign_root=args.campaign_root.resolve(),
            turns_root=args.turns_root.resolve(),
            authentication_path=args.authentication.resolve(),
            precommit_path=args.precommit.resolve(),
            launch_receipt_path=args.launch_receipt.resolve(),
            confirmation_seed=args.confirmation_seed,
        )
    except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        _write_failure_note(args.authentication.resolve().parent, "summarize_episode")
        return 65
    return 0 if summary["completed"] is True else 65


if __name__ == "__main__":
    raise SystemExit(main())
