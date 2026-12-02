#!/usr/bin/env python3
"""Verify and project a frozen 18-pair CausalGame campaign evidence bundle.

The verifier intentionally ignores model transcripts.  Its claims are limited
to facts reproducible from the public MCP calls, frozen submissions, provider
receipts, and EvidenceTree event logs retained in the bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Keep the documented file-path invocation working from both the repository
# root and ``paper/``.  Module execution already has the repository on sys.path.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.causalgame.adapter import (
    FrozenCausalGameSubmission,
    PinnedActionSpaceBackend,
    provider_evaluation_seed_commitment,
)
from benchmarks.causalgame.official_campaign_mcp import (
    PUBLIC_TOOL_NAMES,
    _derive_seed,
    seed_commitment,
    verify_upstream_suite,
)
from evidence_tree.ir import canonical_digest
from evidence_tree.provider import ResourceBinding
from evidence_tree.replay import load_snapshot, verify_run

CAMPAIGN_SCHEMA = "evidencetree.causalgame-official-campaign.v5"
BUNDLE_SCHEMA = "evidencetree.causalgame-complete-bundle.v1"
AUDIT_SCHEMA = "evidencetree.causalgame-complete-audit.v1"
ARMS = ("domain_prompt_only", "evidence_gated_investigation")
SESSION_FILES = (
    "SESSION-SUMMARY.json",
    "mcp-state/public-mcp-trace.jsonl",
    "mcp-state/frozen/frozen-submission.json",
    "mcp-state/stage2/STAGE2-SUMMARY.json",
    "mcp-state/stage2/provider-receipts/campaign-stage2-receipt.json",
)
TOP_RAW_FILES = (
    "RUN-SUMMARY.json",
    "SEED-REVEAL.json",
    "ADAPTED-MCP-CONTRACT.json",
    "RNG-PREFLIGHT.json",
    "PREREGISTRATION.sha256",
)
NATIVE_FIELDS = (
    "fleet_size",
    "survived",
    "survival_rate",
    "victory",
    "victory_threshold",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class AuditError(RuntimeError):
    """A checkable bundle invariant failed."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise AuditError(message)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read JSON {path}: {exc}") from exc


def read_json_object(path: Path) -> dict[str, Any]:
    value = read_json(path)
    require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                require(
                    isinstance(value, dict),
                    f"expected object at {path}:{line_number}",
                )
                records.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read JSONL {path}: {exc}") from exc
    return records


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise AuditError(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def detached_digest(path: Path, expected_name: str) -> str:
    fields = path.read_text(encoding="utf-8").split()
    require(len(fields) == 2, f"malformed detached digest: {path}")
    require(_SHA256.fullmatch(fields[0]) is not None, f"bad SHA-256: {path}")
    require(fields[1] == expected_name, f"detached digest names wrong file: {path}")
    return fields[0]


def same_float(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-15)


def assert_native_equal(
    left: Mapping[str, Any], right: Mapping[str, Any], label: str
) -> None:
    for field in NATIVE_FIELDS:
        require(field in left and field in right, f"{label}: missing native field {field}")
        if field in {"survival_rate", "victory_threshold"}:
            require(same_float(left[field], right[field]), f"{label}: {field} differs")
        else:
            require(left[field] == right[field], f"{label}: {field} differs")


def verify_bundle_manifest(root: Path) -> dict[str, Any]:
    path = root / "BUNDLE-MANIFEST.json"
    detached = root / "BUNDLE-MANIFEST.sha256"
    require(path.is_file() and detached.is_file(), "bundle manifest or digest is missing")
    digest = file_sha256(path)
    require(
        detached_digest(detached, "BUNDLE-MANIFEST.json") == digest,
        "bundle-manifest detached digest mismatch",
    )
    manifest = read_json_object(path)
    require(manifest.get("schema_version") == BUNDLE_SCHEMA, "bundle schema mismatch")
    files = manifest.get("files")
    require(isinstance(files, dict), "bundle manifest files must be an object")
    expected = set(files) | {"BUNDLE-MANIFEST.json", "BUNDLE-MANIFEST.sha256"}
    observed = {
        item.relative_to(root).as_posix() for item in root.rglob("*") if item.is_file()
    }
    require(
        observed == expected,
        f"unmanifested or missing bundle files: {sorted(observed ^ expected)}",
    )
    for relative, record in files.items():
        require(isinstance(record, dict), f"bad bundle manifest entry: {relative}")
        path = root / relative
        require(path.is_file(), f"missing bundle member: {relative}")
        require(path.stat().st_size == record.get("bytes"), f"size mismatch: {relative}")
        require(file_sha256(path) == record.get("sha256"), f"digest mismatch: {relative}")
    return manifest


def verify_source_bindings(root: Path) -> dict[str, Any]:
    manifest_path = root / "ARTIFACT-MANIFEST.json"
    detached_path = root / "ARTIFACT-MANIFEST.sha256"
    require(
        manifest_path.is_file() and detached_path.is_file(), "source manifest is missing"
    )
    source_manifest_sha = file_sha256(manifest_path)
    require(
        detached_digest(detached_path, "ARTIFACT-MANIFEST.json") == source_manifest_sha,
        "source artifact-manifest detached digest mismatch",
    )
    source_manifest = read_json_object(manifest_path)
    require(
        source_manifest.get("schema_version") == CAMPAIGN_SCHEMA,
        "source manifest schema mismatch",
    )
    files = source_manifest.get("files")
    require(isinstance(files, dict), "source manifest files must be an object")

    anonymization = read_json_object(root / "ANONYMIZATION.json")
    transformations = anonymization.get("transformations")
    require(isinstance(transformations, list), "anonymization transformations missing")
    sanitized_by_output = {
        item["output_path"]: item
        for item in transformations
        if isinstance(item, dict) and isinstance(item.get("output_path"), str)
    }
    prereg_transform = sanitized_by_output.get("PREREGISTRATION.anonymous.json")
    require(isinstance(prereg_transform, dict), "preregistration transformation missing")
    require(
        detached_digest(root / "PREREGISTRATION.sha256", "PREREGISTRATION.json")
        == prereg_transform.get("source_sha256"),
        "original preregistration detached digest mismatch",
    )

    checked = 0
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in {
            "ARTIFACT-MANIFEST.json",
            "ARTIFACT-MANIFEST.sha256",
            "BUNDLE-MANIFEST.json",
            "BUNDLE-MANIFEST.sha256",
            "ANONYMIZATION.json",
            "complete-run-audit.json",
        }:
            continue
        if relative in sanitized_by_output:
            transform = sanitized_by_output[relative]
            source_relative = transform.get("source_path")
            record = files.get(source_relative)
            require(
                isinstance(record, dict),
                f"sanitized source is not source-manifest bound: {relative}",
            )
            require(
                record.get("sha256") == transform.get("source_sha256"),
                f"sanitized source digest differs: {relative}",
            )
            require(
                file_sha256(path) == transform.get("output_sha256"),
                f"sanitized output digest differs: {relative}",
            )
            checked += 1
            continue
        record = files.get(relative)
        require(
            isinstance(record, dict),
            f"bundle raw file is not source-manifest bound: {relative}",
        )
        require(
            path.stat().st_size == record.get("bytes"),
            f"source-bound size mismatch: {relative}",
        )
        require(
            file_sha256(path) == record.get("sha256"),
            f"source-bound digest mismatch: {relative}",
        )
        checked += 1
    return {
        "source_artifact_manifest_sha256": source_manifest_sha,
        "source_bound_bundle_files": checked,
        "anonymized_files": len(sanitized_by_output),
    }


def verify_no_identity_paths(root: Path) -> None:
    for path in (item for item in root.rglob("*") if item.is_file()):
        data = path.read_bytes()
        require(
            b"/Users/" not in data, f"identity-bearing macOS home path remains in {path}"
        )
        require(
            b"\\Users\\" not in data,
            f"identity-bearing Windows home path remains in {path}",
        )


def schedule_from_preregistration(
    root: Path, expected_tasks: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prereg = read_json_object(root / "PREREGISTRATION.anonymous.json")
    require(
        prereg.get("schema_version") == CAMPAIGN_SCHEMA, "preregistration schema mismatch"
    )
    schedule = prereg.get("design", {}).get("exact_allocation_schedule")
    require(isinstance(schedule, list), "allocation schedule missing")
    require(len(schedule) == expected_tasks, f"expected {expected_tasks} scheduled tasks")
    task_ids: set[str] = set()
    for ordinal, task in enumerate(schedule, start=1):
        require(isinstance(task, dict), f"schedule row {ordinal} is not an object")
        require(task.get("ordinal") == ordinal, f"schedule ordinal mismatch at {ordinal}")
        require(
            task.get("arm_order") in [list(ARMS), list(reversed(ARMS))],
            f"bad arm order at {ordinal}",
        )
        task_id = task.get("task_id")
        require(
            isinstance(task_id, str) and task_id not in task_ids,
            f"bad or duplicate task id at {ordinal}",
        )
        require(
            task_id == f"{task.get('scenario')}__trial-{task.get('trial')}",
            f"task identity mismatch at {ordinal}",
        )
        task_ids.add(task_id)
    return prereg, schedule


def verify_seed_reveal(prereg: Mapping[str, Any], reveal: Mapping[str, Any]) -> None:
    require(reveal.get("schema_version") == CAMPAIGN_SCHEMA, "seed-reveal schema mismatch")
    require(
        reveal.get("written_after_all_investigator_sessions") is True,
        "seed reveal was not marked post-campaign",
    )
    matching = prereg.get("matching")
    require(isinstance(matching, dict), "preregistration matching block missing")
    checks = (
        ("schedule_seed", "arm_order", "schedule_seed_commitment"),
        ("stage1_master_seed", "stage1_master", "stage1_master_seed_commitment"),
        ("stage2_master_seed", "stage2_master", "stage2_master_seed_commitment"),
    )
    for seed_field, purpose, commitment_field in checks:
        seed = reveal.get(seed_field)
        require(
            isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
            f"bad {seed_field}",
        )
        require(
            seed_commitment(seed, purpose) == matching.get(commitment_field),
            f"{seed_field} commitment mismatch",
        )
    require(
        reveal.get("commitments_match") is True,
        "runner did not attest matching commitments",
    )


def expected_family_path(root: Path, arm: str) -> Path:
    return root / "evidencetree" / arm / f"causalgame-official-{arm}-e-lond"


def new_official_action_space(checkout: Path, scenario: str) -> Any:
    """Construct the same fresh pinned action space used by the campaign host."""

    checkout_text = str(checkout)
    if checkout_text not in sys.path:
        sys.path.insert(0, checkout_text)
    registry = importlib.import_module("api.modules.environment.scm_registry")
    action_module = importlib.import_module("api.modules.agent.action_space")
    config = read_json_object(checkout / "experiments" / scenario / "game.json")
    try:
        scm = registry.get_scm_for_experiment(scenario, config)
    except ValueError:
        # This is the pinned upstream AgentSessionManager fallback for the
        # categorical no-selection-bias scenario.
        scm = registry.get_scm_for_experiment("base", config)
    return action_module.AgentActionSpace(scm, config)


def compare_reexecution(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    label: str,
) -> None:
    expected_outcomes = expected.get("outcomes")
    actual_outcomes = actual.get("outcomes")
    require(
        isinstance(expected_outcomes, list) and isinstance(actual_outcomes, list),
        f"upstream replay outcomes missing: {label}",
    )
    require(
        len(expected_outcomes) == len(actual_outcomes) == 1000,
        f"upstream replay did not produce exactly 1,000 outcomes: {label}",
    )
    require(
        actual_outcomes == expected_outcomes,
        f"pinned upstream produced a different 1,000-outcome sequence: {label}",
    )
    for field in (
        "submission_digest",
        "evaluation_seed",
        "fleet_size",
        "survived",
        "survival_rate",
        "final_score",
        "victory",
        "victory_threshold",
        "instrumentation_kind",
        "schema_version",
        "upstream_commit",
        "upstream_action_space_sha256",
        "upstream_submit_method_sha256",
    ):
        require(
            actual.get(field) == expected.get(field),
            f"pinned upstream replay differs on {field}: {label}",
        )


def verify_upstream_reexecution(
    root: Path,
    *,
    checkout: Path,
    expected_tasks: int,
) -> dict[str, Any]:
    """Re-run all frozen submissions against the clean pinned checkout."""

    root = root.expanduser().resolve()
    checkout = checkout.expanduser().resolve()
    upstream = verify_upstream_suite(checkout)
    _, schedule = schedule_from_preregistration(root, expected_tasks)
    witnesses: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="evidencetree-cg-upstream-replay-") as raw:
        state_root = Path(raw)
        for task in schedule:
            task_id = str(task["task_id"])
            scenario = str(task["scenario"])
            for arm in ARMS:
                session = root / "sessions" / arm / task_id
                frozen_envelope = read_json_object(
                    session / "mcp-state/frozen/frozen-submission.json"
                )
                receipt_envelope = read_json_object(
                    session / "mcp-state/stage2/provider-receipts/"
                    "campaign-stage2-receipt.json"
                )
                submission_raw = frozen_envelope.get("submission")
                receipt = receipt_envelope.get("receipt")
                require(
                    isinstance(submission_raw, dict) and isinstance(receipt, dict),
                    f"replay inputs malformed: {arm}/{task_id}",
                )
                expected_evaluation = receipt.get("evaluation")
                binding_raw = receipt.get("binding")
                require(
                    isinstance(expected_evaluation, dict) and isinstance(binding_raw, dict),
                    f"replay receipt malformed: {arm}/{task_id}",
                )
                seed = expected_evaluation.get("evaluation_seed")
                require(
                    isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
                    f"bad released replay seed: {arm}/{task_id}",
                )
                submission = FrozenCausalGameSubmission.from_dict(submission_raw)
                binding = ResourceBinding.from_dict(binding_raw)
                backend = PinnedActionSpaceBackend(
                    action_space=new_official_action_space(checkout, scenario),
                    upstream_checkout=checkout,
                    state_dir=state_root / arm / task_id,
                    evaluation_seed=seed,
                )
                actual_evaluation = backend.evaluate(binding, submission).to_dict()
                compare_reexecution(
                    expected_evaluation,
                    actual_evaluation,
                    label=f"{arm}/{task_id}",
                )
                witnesses.append(
                    {
                        "arm": arm,
                        "task_id": task_id,
                        "evaluation_seed": seed,
                        "submission_digest": submission.digest(),
                        "outcomes_sha256": canonical_digest(actual_evaluation["outcomes"]),
                        "survived": actual_evaluation["survived"],
                        "survival_rate": actual_evaluation["survival_rate"],
                        "final_score": actual_evaluation["final_score"],
                        "victory": actual_evaluation["victory"],
                        "all_1000_outcomes_equal": True,
                        "native_metrics_equal": True,
                    }
                )
    return {
        "schema_version": "evidencetree.causalgame-upstream-reexecution.v1",
        "upstream": upstream,
        "scope": {
            "task_pairs": expected_tasks,
            "sessions": len(witnesses),
            "arms": list(ARMS),
        },
        "all_submissions_reexecuted": True,
        "all_1000_outcome_sequences_equal": True,
        "all_native_metrics_equal": True,
        "session_witnesses": witnesses,
    }


def verify_session(
    *,
    root: Path,
    run_summary: Mapping[str, Any],
    reveal: Mapping[str, Any],
    task: Mapping[str, Any],
    arm: str,
    snapshot: Any,
) -> dict[str, Any]:
    task_id = str(task["task_id"])
    ordinal = int(task["ordinal"])
    session_root = root / "sessions" / arm / task_id
    for relative in SESSION_FILES:
        require((session_root / relative).is_file(), f"missing {arm}/{task_id}/{relative}")

    summary = read_json_object(session_root / "SESSION-SUMMARY.json")
    embedded = run_summary.get("sessions", {}).get(f"{arm}/{task_id}")
    require(
        summary == embedded, f"session summary differs from RUN-SUMMARY: {arm}/{task_id}"
    )
    require(
        summary.get("schema_version") == CAMPAIGN_SCHEMA,
        f"session schema mismatch: {arm}/{task_id}",
    )
    require(
        summary.get("arm") == arm and summary.get("task_id") == task_id,
        f"session identity mismatch: {arm}/{task_id}",
    )
    require(summary.get("assigned") is True, f"session was not assigned: {arm}/{task_id}")
    require(summary.get("status") == "completed", f"session incomplete: {arm}/{task_id}")
    require(
        summary.get("terminal_reason") == "successful_submission",
        f"session did not end in submission: {arm}/{task_id}",
    )
    require(
        summary.get("native_result_present") is True,
        f"session lacks native result: {arm}/{task_id}",
    )
    require(
        summary.get("error") is None and summary.get("returncode") == 0,
        f"session error: {arm}/{task_id}",
    )
    require(
        summary.get("post_spawn_retry_performed") is False,
        f"session was retried: {arm}/{task_id}",
    )
    require(
        summary.get("expected_claim_index") == ordinal,
        f"claim index differs from schedule: {arm}/{task_id}",
    )

    frozen_envelope = read_json_object(
        session_root / "mcp-state/frozen/frozen-submission.json"
    )
    submission = frozen_envelope.get("submission")
    require(isinstance(submission, dict), f"frozen submission missing: {arm}/{task_id}")
    submission_digest = canonical_digest(submission)
    require(
        frozen_envelope.get("digest") == submission_digest,
        f"frozen submission digest mismatch: {arm}/{task_id}",
    )

    receipt_envelope = read_json_object(
        session_root / "mcp-state/stage2/provider-receipts/campaign-stage2-receipt.json"
    )
    receipt = receipt_envelope.get("receipt")
    require(isinstance(receipt, dict), f"receipt missing: {arm}/{task_id}")
    receipt_digest = canonical_digest(receipt)
    require(
        receipt_envelope.get("digest") == receipt_digest,
        f"receipt digest mismatch: {arm}/{task_id}",
    )
    require(receipt.get("task_id") == task_id, f"receipt task mismatch: {arm}/{task_id}")
    require(
        receipt.get("submission") == submission,
        f"receipt submission mismatch: {arm}/{task_id}",
    )
    evaluation = receipt.get("evaluation")
    binding = receipt.get("binding")
    require(
        isinstance(evaluation, dict) and isinstance(binding, dict),
        f"receipt payload malformed: {arm}/{task_id}",
    )
    require(
        evaluation.get("submission_digest") == submission_digest,
        f"receipt evaluation submission mismatch: {arm}/{task_id}",
    )
    outcomes = evaluation.get("outcomes")
    require(
        isinstance(outcomes, list) and len(outcomes) == 1000,
        f"receipt must hold 1,000 outcomes: {arm}/{task_id}",
    )
    require(
        all(value in (0, 1) and not isinstance(value, bool) for value in outcomes),
        f"receipt outcomes are not binary: {arm}/{task_id}",
    )
    survived = sum(outcomes)
    require(
        evaluation.get("fleet_size") == len(outcomes),
        f"fleet size mismatch: {arm}/{task_id}",
    )
    require(
        evaluation.get("survived") == survived, f"survival count mismatch: {arm}/{task_id}"
    )
    require(
        same_float(evaluation.get("survival_rate"), survived / len(outcomes)),
        f"survival rate mismatch: {arm}/{task_id}",
    )
    require(
        evaluation.get("victory")
        == (evaluation["survival_rate"] >= evaluation["victory_threshold"]),
        f"victory mismatch: {arm}/{task_id}",
    )

    stage2 = read_json_object(session_root / "mcp-state/stage2/STAGE2-SUMMARY.json")
    require(
        stage2.get("schema_version") == "evidencetree.causalgame-official-stage2.v1",
        f"Stage-2 schema mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("arm") == arm and stage2.get("session_id") == f"{arm}__{task_id}",
        f"Stage-2 identity mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("scenario") == task.get("scenario")
        and stage2.get("trial") == task.get("trial"),
        f"Stage-2 task mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("expected_claim_index") == ordinal,
        f"Stage-2 claim index mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("submission_digest") == submission_digest,
        f"Stage-2 submission digest mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("receipt", {}).get("digest") == receipt_digest,
        f"Stage-2 receipt digest mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("receipt", {}).get("official_sequence_length") == 1000,
        f"Stage-2 sequence length mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("receipt", {}).get("official_sequence_prefix_matches_ledger") is True,
        f"Stage-2 prefix audit false: {arm}/{task_id}",
    )
    require(
        stage2.get("receipt_native_projection_matches") is True,
        f"Stage-2 native projection false: {arm}/{task_id}",
    )
    require(
        stage2.get("gate_checks")
        == {
            "evaluation_absent_after_activation": True,
            "evaluation_absent_after_prepare": True,
            "evaluation_absent_before_prepare": True,
        },
        f"prospective gate checks failed: {arm}/{task_id}",
    )
    assert_native_equal(
        stage2.get("native", {}), evaluation, f"Stage-2/receipt {arm}/{task_id}"
    )
    require(
        same_float(
            stage2.get("native", {}).get("final_score"), evaluation.get("final_score")
        ),
        f"native score mismatch: {arm}/{task_id}",
    )
    require(
        same_float(
            stage2.get("prediction", {}).get("survival_rate"),
            submission.get("prediction", {}).get("survival_rate"),
        ),
        f"prediction mismatch: {arm}/{task_id}",
    )

    trace = read_jsonl(session_root / "mcp-state/public-mcp-trace.jsonl")
    require(trace, f"empty MCP trace: {arm}/{task_id}")
    require(
        [record.get("sequence") for record in trace] == list(range(1, len(trace) + 1)),
        f"noncontiguous MCP trace: {arm}/{task_id}",
    )
    require(
        all(record.get("tool_name") in PUBLIC_TOOL_NAMES for record in trace),
        f"unknown public MCP tool: {arm}/{task_id}",
    )
    successes = [
        record
        for record in trace
        if record.get("tool_name") == "submit_final_design"
        and isinstance(record.get("result"), dict)
        and record["result"].get("ok") is True
    ]
    require(
        len(successes) == 1 and successes[0] is trace[-1],
        f"successful submission was not unique and last: {arm}/{task_id}",
    )
    final = successes[0]
    require(
        final.get("tool_input", {}).get("design") == submission.get("design"),
        f"trace design mismatch: {arm}/{task_id}",
    )
    require(
        (final.get("tool_input", {}).get("equipment") or {}) == submission.get("equipment"),
        f"trace equipment mismatch: {arm}/{task_id}",
    )
    raw_prediction = final.get("tool_input", {}).get("predicted_survival_rate")
    expected_prediction = (
        submission.get("victory_threshold") if raw_prediction is None else raw_prediction
    )
    require(
        same_float(
            expected_prediction,
            submission.get("prediction", {}).get("survival_rate"),
        ),
        f"trace prediction mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("prediction", {}).get("source")
        == ("missing_default" if raw_prediction is None else "agent"),
        f"prediction-source mismatch: {arm}/{task_id}",
    )
    assert_native_equal(
        final.get("result", {}), evaluation, f"trace/receipt {arm}/{task_id}"
    )

    expected_stage2_seed = _derive_seed(
        int(reveal["stage2_master_seed"]), "task-stage2", ordinal
    )
    require(
        evaluation.get("evaluation_seed") == expected_stage2_seed,
        f"Stage-2 seed derivation mismatch: {arm}/{task_id}",
    )
    provider_commitment = provider_evaluation_seed_commitment(expected_stage2_seed)
    campaign_commitment = seed_commitment(expected_stage2_seed, "stage2_evaluation")
    require(
        stage2.get("provider_evaluation_seed_commitment") == provider_commitment,
        f"provider seed commitment mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("campaign_stage2_seed_commitment") == campaign_commitment,
        f"campaign seed commitment mismatch: {arm}/{task_id}",
    )

    candidates = [
        view
        for view in snapshot.verifications.values()
        if view.plan.get("metadata", {}).get("campaign_task_id") == task_id
    ]
    require(
        len(candidates) == 1,
        f"task does not identify exactly one verification: {arm}/{task_id}",
    )
    view = candidates[0]
    require(view.claim_index == ordinal, f"ledger claim order mismatch: {arm}/{task_id}")
    require(view.binding == binding, f"ledger/receipt binding mismatch: {arm}/{task_id}")
    require(
        view.plan.get("metadata", {}).get("submission_digest") == submission_digest,
        f"ledger submission digest mismatch: {arm}/{task_id}",
    )
    allocation = view.plan.get("protocol", {}).get("experimental_allocation", {})
    require(
        allocation.get("submission_digest") == submission_digest,
        f"protocol submission digest mismatch: {arm}/{task_id}",
    )
    require(
        allocation.get("provider_evaluation_seed_commitment") == provider_commitment,
        f"protocol provider commitment mismatch: {arm}/{task_id}",
    )
    require(
        view.prepared_sequence is not None and view.activated_sequence is not None,
        f"ledger ordering fields missing: {arm}/{task_id}",
    )
    require(view.observations, f"ledger has no released outcomes: {arm}/{task_id}")
    require(
        view.prepared_sequence < view.activated_sequence < view.observations[0]["sequence"],
        f"outcome preceded registration: {arm}/{task_id}",
    )
    for position, observation in enumerate(view.observations, start=1):
        require(
            observation.get("position") == position, f"ledger position gap: {arm}/{task_id}"
        )
        require(
            observation.get("observation_id")
            == f"causalgame-campaign-v1:{receipt_digest}:{position:04d}",
            f"ledger observation id mismatch: {arm}/{task_id}/{position}",
        )
        require(
            same_float(observation.get("value"), outcomes[position - 1]),
            f"ledger outcome mismatch: {arm}/{task_id}/{position}",
        )

    et = stage2.get("evidence_tree", {})
    require(
        et.get("claim_index") == view.claim_index,
        f"Stage-2/ledger claim mismatch: {arm}/{task_id}",
    )
    require(
        et.get("state") == view.state and et.get("close_reason") == view.close_reason,
        f"Stage-2/ledger terminal state mismatch: {arm}/{task_id}",
    )
    require(
        et.get("observations") == len(view.observations),
        f"Stage-2/ledger observation count mismatch: {arm}/{task_id}",
    )
    require(
        stage2.get("receipt", {}).get("ledger_prefix_length") == len(view.observations),
        f"receipt prefix count mismatch: {arm}/{task_id}",
    )
    for field, actual in (
        ("log_e_value", view.log_e_value),
        ("log_threshold", view.log_threshold),
        ("allocated_alpha", view.allocated_alpha),
    ):
        require(
            same_float(et.get(field), actual),
            f"Stage-2/ledger {field} mismatch: {arm}/{task_id}",
        )
    require(
        stage2.get("replay", {}).get("verified") is True
        and stage2.get("replay", {}).get("finished") is False,
        f"per-session replay semantics mismatch: {arm}/{task_id}",
    )

    return {
        "arm": arm,
        "task_id": task_id,
        "ordinal": ordinal,
        "claim_index": view.claim_index,
        "verification_id": view.verification_id,
        "submission_digest": submission_digest,
        "receipt_digest": receipt_digest,
        "trace_calls": len(trace),
        "state": view.state,
        "observations": len(view.observations),
        "log_e_value": view.log_e_value,
        "survival_rate": evaluation["survival_rate"],
        "victory": evaluation["victory"],
        "prospective_order_verified": True,
        "receipt_prefix_matches_ledger": True,
    }


def verify_complete_bundle(
    root: Path, *, expected_tasks: int, require_manifest: bool
) -> dict[str, Any]:
    root = root.expanduser().resolve()
    require(root.is_dir(), f"bundle directory does not exist: {root}")
    if require_manifest:
        verify_bundle_manifest(root)
    source_integrity = verify_source_bindings(root)
    verify_no_identity_paths(root)
    prereg, schedule = schedule_from_preregistration(root, expected_tasks)
    reveal = read_json_object(root / "SEED-REVEAL.json")
    verify_seed_reveal(prereg, reveal)
    run_summary = read_json_object(root / "RUN-SUMMARY.json")
    require(
        run_summary.get("schema_version") == CAMPAIGN_SCHEMA, "RUN-SUMMARY schema mismatch"
    )
    require(
        set(run_summary.get("sessions", {}))
        == {f"{arm}/{task['task_id']}" for task in schedule for arm in ARMS},
        "RUN-SUMMARY session scope mismatch",
    )

    snapshots: dict[str, Any] = {}
    family_replays: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        family = expected_family_path(root, arm)
        require(family.is_dir(), f"family is missing: {arm}")
        snapshots[arm] = load_snapshot(family)
        replay = verify_run(family)
        require(
            replay.get("verified") is True and replay.get("finished") is True,
            f"final family replay failed: {arm}",
        )
        require(
            replay.get("claims") == expected_tasks
            and replay.get("verifications") == expected_tasks,
            f"final family scope mismatch: {arm}",
        )
        require(snapshots[arm].finished is True, f"family lacks finish event: {arm}")
        require(
            snapshots[arm].summary
            == {
                "arm": arm,
                "assigned_tasks": expected_tasks,
                "completed_frozen_submissions": expected_tasks,
                "fixed_seed_truth_or_calibration_claim": False,
            },
            f"family finish summary mismatch: {arm}",
        )
        published = run_summary.get("evidence_tree_families", {}).get(arm, {})
        require(
            published.get("replay") == replay, f"RUN-SUMMARY family replay mismatch: {arm}"
        )
        require(
            published.get("supports") == replay.get("supports"),
            f"RUN-SUMMARY supports mismatch: {arm}",
        )
        require(
            published.get("inconclusives") == expected_tasks - replay.get("supports"),
            f"RUN-SUMMARY inconclusives mismatch: {arm}",
        )
        family_replays[arm] = replay

    witnesses = [
        verify_session(
            root=root,
            run_summary=run_summary,
            reveal=reveal,
            task=task,
            arm=arm,
            snapshot=snapshots[arm],
        )
        for task in schedule
        for arm in ARMS
    ]
    for arm in ARMS:
        indices = sorted(item["claim_index"] for item in witnesses if item["arm"] == arm)
        require(
            indices == list(range(1, expected_tasks + 1)),
            f"noncontiguous claim indices: {arm}",
        )

    per_arm = {}
    for arm in ARMS:
        rows = [item for item in witnesses if item["arm"] == arm]
        replay = family_replays[arm]
        per_arm[arm] = {
            "sessions": len(rows),
            "claims": replay["claims"],
            "verifications": replay["verifications"],
            "supports": replay["supports"],
            "inconclusives": replay["claims"] - replay["supports"],
            "observations": replay["observations"],
            "events": replay["events"],
            "final_replay_verified": replay["verified"],
            "finished": replay["finished"],
        }
    return {
        "schema_version": AUDIT_SCHEMA,
        "source_artifact_manifest_sha256": source_integrity[
            "source_artifact_manifest_sha256"
        ],
        "scope": {
            "task_pairs": expected_tasks,
            "arms": list(ARMS),
            "sessions": len(witnesses),
            "campaign_schema": CAMPAIGN_SCHEMA,
            "complete_preregistered_prefix_not_full_14_scenario_benchmark": True,
        },
        "integrity": {
            **source_integrity,
            "published_bundle_requires_manifest_verification": True,
            "identity_bearing_home_paths_absent": True,
            "session_summaries_match_run_summary": True,
            "seed_commitments_verified": True,
            "public_mcp_traces_verified": True,
            "frozen_submission_and_receipt_digests_verified": True,
            "prospective_ledger_order_verified": True,
            "receipt_outcome_prefixes_match_ledgers": True,
            "final_family_replays_verified": True,
        },
        "per_arm": per_arm,
        "totals": {
            "sessions": len(witnesses),
            "supports": sum(item["state"] == "supported" for item in witnesses),
            "inconclusives": sum(item["state"] != "supported" for item in witnesses),
            "observations": sum(item["observations"] for item in witnesses),
            "events": sum(item["events"] for item in per_arm.values()),
        },
        "session_witnesses": witnesses,
        "scope_limits": {
            "provider_simulator_execution_reproduced": False,
            "provider_receipts_treated_as_authoritative_for_simulator_output": True,
            "unrecorded_channel_bypass_excluded_by_this_bundle": False,
            "public_mcp_tool_allowlist_and_terminal_submission_verified": True,
            "conditional_evalue_validity_or_calibration_established": False,
            "released_resources_retired_from_future_confirmation": True,
        },
    }


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--expected-task-count", type=int, default=18)
    parser.add_argument(
        "--bootstrap-projection",
        action="store_true",
        help="write complete-run-audit.json before BUNDLE-MANIFEST exists",
    )
    parser.add_argument(
        "--output", type=Path, help="write the regenerated audit outside the bundle"
    )
    parser.add_argument(
        "--upstream-checkout",
        type=Path,
        help=(
            "also re-execute every frozen submission using its released Stage-2 "
            "seed against this clean pinned CausalGame checkout"
        ),
    )
    parser.add_argument(
        "--upstream-report",
        type=Path,
        help="write the optional simulator re-execution report",
    )
    args = parser.parse_args(argv)
    try:
        audit = verify_complete_bundle(
            args.bundle,
            expected_tasks=args.expected_task_count,
            require_manifest=not args.bootstrap_projection,
        )
        if args.bootstrap_projection:
            output = args.bundle / "complete-run-audit.json"
            require(not output.exists(), f"refusing to overwrite {output}")
            write_json(output, audit)
        elif args.output is not None:
            require(
                not args.output.expanduser()
                .resolve()
                .is_relative_to(args.bundle.expanduser().resolve()),
                "--output must not mutate the manifested bundle",
            )
            write_json(args.output, audit)
        else:
            existing = args.bundle / "complete-run-audit.json"
            require(existing.is_file(), "complete-run-audit.json is missing")
            persisted = read_json(existing)
            require(
                persisted == audit, "persisted complete-run-audit differs from regeneration"
            )
        upstream_report = None
        if args.upstream_checkout is not None:
            upstream_report = verify_upstream_reexecution(
                args.bundle,
                checkout=args.upstream_checkout,
                expected_tasks=args.expected_task_count,
            )
            if args.upstream_report is not None:
                require(
                    not args.upstream_report.expanduser()
                    .resolve()
                    .is_relative_to(args.bundle.expanduser().resolve()),
                    "--upstream-report must not mutate the manifested bundle",
                )
                write_json(args.upstream_report, upstream_report)
        else:
            require(
                args.upstream_report is None,
                "--upstream-report requires --upstream-checkout",
            )
        print(
            json.dumps(
                {
                    "status": "verified",
                    "sessions": audit["totals"]["sessions"],
                    "upstream_sessions_reexecuted": (
                        None
                        if upstream_report is None
                        else upstream_report["scope"]["sessions"]
                    ),
                },
                sort_keys=True,
            )
        )
        return 0
    except (
        AuditError,
        KeyError,
        OSError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
