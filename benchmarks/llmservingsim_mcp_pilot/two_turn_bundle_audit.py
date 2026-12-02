"""Strict audit for one published fixed two-turn fallback episode."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks.llmservingsim_discovery.costs import validate_usage_record
from carbonforge_minilab_host.servingsim.schema import canonical_json
from evidence_tree.replay import load_snapshot, verify_run

from .interleaved_campaign import (
    INTERLEAVED_RUN_ID,
    CampaignAuditLog,
    CampaignCondition,
    _confirmation_design,
)
from .interleaved_oracle import (
    _selected_control_claim,
    _selected_evidencetree_claim,
    validate_evaluator_design,
)
from .prepare_two_turn_precommit import source_tree_manifest
from .published_bundle_audit import (
    _bundle_manifest,
    _load_canonical_object,
    _sha256_file,
    _validate_analysis,
    _validate_trace,
)
from .two_turn_fallback import (
    TWO_TURN_CAMPAIGN_LABEL,
    TWO_TURN_EXPERIMENTS,
    TWO_TURN_GLOBAL_EVALUATOR_SEED,
    TWO_TURN_MODEL_CALLS,
    TWO_TURN_POLICY_RUNS,
    TWO_TURN_STATE_SCHEMA_VERSION,
    _expected_evidence_metadata,
    load_two_turn_precommit,
    validate_final_analysis_binding,
)

AUDIT_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-bundle-audit.v1"
CAMPAIGN_AUDIT_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-campaign-audit.v1"
MODEL_CALL_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-model-call.v1"
RESULT_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-fallback-episode.v1"
AUTHENTICATION_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-authentication.v1"


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _write_once(path: Path, value: object) -> None:
    encoded = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _thread_ids(path: Path) -> set[str]:
    identifiers: set[str] = set()
    completed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if not isinstance(event, Mapping):
            raise ValueError("Codex transcript events must be objects")
        value = event.get("thread_id")
        if not isinstance(value, str) and isinstance(event.get("params"), Mapping):
            value = event["params"].get("thread_id")
        if isinstance(value, str) and value:
            identifiers.add(value)
        if (event.get("type") or event.get("method")) in {
            "turn.completed",
            "turn/completed",
        }:
            completed += 1
    if completed != 1 or len(identifiers) != 1:
        raise ValueError("each transcript must contain one completed turn and thread id")
    return identifiers


def _audit_model_calls(episode_root: Path) -> dict[str, Any]:
    path = episode_root / "model-call-audit.jsonl"
    if path.is_symlink() or not path.is_file():
        raise ValueError("model-call audit must be a regular file")
    lines = path.read_bytes().splitlines()
    if len(lines) != TWO_TURN_MODEL_CALLS:
        raise ValueError("model-call audit must contain exactly two records")
    previous = "0" * 64
    records: list[dict[str, Any]] = []
    transcript_thread_ids: list[set[str]] = []
    for sequence, line in enumerate(lines, 1):
        raw = json.loads(line)
        if not isinstance(raw, dict) or line != canonical_json(raw).encode():
            raise ValueError("model-call audit is not canonical JSONL")
        supplied = raw.get("record_sha256")
        body = {key: value for key, value in raw.items() if key != "record_sha256"}
        turn_root = episode_root / "turns" / f"turn-{sequence}"
        transcript = turn_root / "transcript.jsonl"
        usage = validate_usage_record(raw.get("usage"))
        if (
            raw.get("schema_version") != MODEL_CALL_SCHEMA_VERSION
            or raw.get("sequence") != sequence
            or raw.get("turn_index") != sequence
            or raw.get("previous_sha256") != previous
            or supplied != _digest(body)
            or raw.get("return_code") != 0
            or raw.get("prompt_sha256") != _sha256_file(turn_root / "prompt.txt")
            or raw.get("transcript_sha256") != _sha256_file(transcript)
            or raw.get("stderr_sha256") != _sha256_file(turn_root / "stderr.txt")
            or raw.get("final_message_sha256")
            != _sha256_file(turn_root / "final-message.txt")
            or usage["codex_transcript_sha256"] != raw["transcript_sha256"]
        ):
            raise ValueError("model-call record failed hash-chain authentication")
        transcript_thread_ids.append(_thread_ids(transcript))
        previous = str(supplied)
        records.append(raw)
    thread_ids = {str(item["thread_id"]) for item in records}
    transcript_ids = set().union(*transcript_thread_ids)
    if len(thread_ids) != 1 or transcript_ids != thread_ids:
        raise ValueError("turn two did not resume the authenticated Codex thread")
    first_final = (
        (episode_root / "turns" / "turn-1" / "final-message.txt")
        .read_text(encoding="utf-8")
        .rstrip()
    )
    if not first_final.endswith("LLMSERVINGSIM_TWO_TURN_CHECKPOINT"):
        raise ValueError("first turn lacks its fixed checkpoint sentinel")
    return {
        "model_calls": len(records),
        "same_codex_thread": True,
        "thread_id": next(iter(thread_ids)),
        "audit_sha256": _sha256_file(path),
        "record_sha256": [item["record_sha256"] for item in records],
        "first_turn_checkpoint_receipt": records[0]["checkpoint_after_turn"],
    }


def audit_episode(
    episode_root: Path,
    *,
    condition: CampaignCondition,
    pair_index: int,
) -> dict[str, Any]:
    root = episode_root.resolve()
    if episode_root.is_symlink() or not root.is_dir():
        raise ValueError("episode root must be a real directory")
    if condition not in {"evidencetree", "no_evidencetree"}:
        raise ValueError("invalid fallback condition")
    if pair_index not in {0, 1, 2, 3}:
        raise ValueError("pair_index must be zero through three")
    result = _load_canonical_object(root / "result.json", "result.json")
    if (
        result.get("schema_version") != RESULT_SCHEMA_VERSION
        or result.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or result.get("completed") is not True
        or result.get("condition") != condition
        or result.get("model_calls") != TWO_TURN_MODEL_CALLS
        or result.get("same_codex_thread") is not True
        or result.get("confirmation_seed") != 100 + pair_index
        or result.get("experiment_budget") != TWO_TURN_EXPERIMENTS
        or result.get("policy_evaluation_budget") != TWO_TURN_POLICY_RUNS
    ):
        raise ValueError("result.json has an incompatible two-turn identity")

    _, experiments, artifacts_by_experiment = _validate_trace(root)
    if (
        result.get("unique_experiments") != len(experiments)
        or len(experiments) != TWO_TURN_EXPERIMENTS
    ):
        raise ValueError("result and public trace experiment counts differ")
    actions = list(CampaignAuditLog(root / "campaign-actions.jsonl").records())
    names = [item["action"] for item in actions]
    checkpoints = [item for item in actions if item["action"] == "checkpoint_turn_1"]
    if (
        names[:2] != ["preregister_evaluator", "bind_two_turn_precommit"]
        or names[-1:] != ["finish_run"]
        or len(checkpoints) != 1
        or names.index("checkpoint_turn_1") >= names.index("finish_run")
        or result.get("campaign_actions") != names
        or result.get("checkpoint_record_sha256") != checkpoints[0]["record_sha256"]
        or any(
            item["action"] == "run_experiment"
            for item in actions[actions.index(checkpoints[0]) + 1 :]
        )
    ):
        raise ValueError("campaign action chain does not bind one fixed checkpoint")
    checkpoint = checkpoints[0]["payload"]
    states = checkpoint.get("claim_states_in_order")
    claim_ids = checkpoint.get("claim_ids_in_order")
    if (
        checkpoint.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or checkpoint.get("condition") != condition
        or checkpoint.get("experiment_count") != TWO_TURN_EXPERIMENTS
        or checkpoint.get("policy_run_count") != TWO_TURN_POLICY_RUNS
        or checkpoint.get("final_selection_frozen") is not False
        or not isinstance(claim_ids, list)
        or len(claim_ids) != 2
        or len(set(claim_ids)) != 2
        or not isinstance(checkpoint.get("analysis_artifact_sha256"), str)
        or len(checkpoint["analysis_artifact_sha256"]) != 64
    ):
        raise ValueError("turn-one checkpoint payload is incompatible")
    if condition == "evidencetree":
        if not (
            isinstance(states, list)
            and len(states) == 2
            and states[0] in {"supported", "inconclusive"}
            and states[1] == "active"
        ):
            raise ValueError("EvidenceTree checkpoint is not A-terminal/B-active")
        terminal_a = [
            item
            for item in actions
            if item["action"] == "advance_claim"
            and item["payload"].get("claim_id") == claim_ids[0]
            and item["payload"].get("state") in {"supported", "inconclusive"}
        ]
        claim_b_registration = [
            item
            for item in actions
            if item["action"] == "register_serving_claim"
            and item["payload"].get("claim_id") == claim_ids[1]
        ]
        if (
            len(terminal_a) != 1
            or len(claim_b_registration) != 1
            or any(
                item["action"] == "advance_claim"
                and item["payload"].get("claim_id") == claim_ids[1]
                and item["sequence"] < checkpoints[0]["sequence"]
                for item in actions
            )
            or not any(
                item["action"] == "run_experiment"
                and item["payload"].get("after_protected_feedback") is True
                and terminal_a[0]["sequence"]
                < item["sequence"]
                < claim_b_registration[0]["sequence"]
                for item in actions
            )
        ):
            raise ValueError(
                "checkpoint order is not A-terminal, feedback return, then B-frozen"
            )
    elif states != ["frozen_unvalidated", "frozen_unvalidated"]:
        raise ValueError("control checkpoint did not freeze two unvalidated candidates")

    model_calls = _audit_model_calls(root)
    receipt = model_calls["first_turn_checkpoint_receipt"]
    checkpoint_analysis = root / "turns" / "turn-1" / "analysis-at-checkpoint.json"
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("checkpoint_record_sha256") != checkpoints[0]["record_sha256"]
        or receipt.get("analysis_at_checkpoint_sha256") != _sha256_file(checkpoint_analysis)
        or _sha256_file(checkpoint_analysis) != checkpoint["analysis_artifact_sha256"]
    ):
        raise ValueError("first model-call transcript is not bound to the checkpoint")
    authentication = _load_canonical_object(
        root / "two-turn-authentication.json", "two-turn authentication"
    )
    if (
        authentication.get("schema_version") != AUTHENTICATION_SCHEMA_VERSION
        or authentication.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or authentication.get("condition") != condition
        or authentication.get("status") != "completed"
        or authentication.get("planned_model_calls") != TWO_TURN_MODEL_CALLS
        or authentication.get("completed_model_calls") != TWO_TURN_MODEL_CALLS
        or authentication.get("same_codex_thread") is not True
        or authentication.get("thread_id") != model_calls["thread_id"]
        or authentication.get("model_call_audit_sha256") != model_calls["audit_sha256"]
        or result.get("model_call_audit_sha256") != model_calls["audit_sha256"]
        or result.get("authentication_sha256")
        != _sha256_file(root / "two-turn-authentication.json")
        or authentication.get("checkpoint") != receipt
        or authentication.get("turn_record_sha256") != model_calls["record_sha256"]
    ):
        raise ValueError("two-turn authentication receipt is inconsistent")

    precommit_path = root / "two-turn-precommit.json"
    precommit = load_two_turn_precommit(precommit_path)
    precommit_digest = _digest(precommit)
    launch_path = root / "two-turn-launch-receipt.json"
    launch = _load_canonical_object(launch_path, "two-turn launch receipt")
    scheduler_gate = launch.get("evaluator_scheduler_gate")
    commitment = _load_canonical_object(
        root / "evaluator-commitment.json", "evaluator commitment"
    )
    design = _load_canonical_object(
        root / "sealed-evaluator-design.json", "sealed evaluator design"
    )
    validated_design = validate_evaluator_design(design, commitment)
    binding = actions[1]["payload"]
    if (
        result.get("precommit_sha256") != precommit_digest
        or authentication.get("precommit_sha256") != precommit_digest
        or binding.get("precommit_sha256") != precommit_digest
        or precommit["evaluator"]["design_sha256"] != commitment["design_sha256"]
        or validated_design.get("confirmation_seed") != TWO_TURN_GLOBAL_EVALUATOR_SEED
        or design.get("instantiated_during_scientist_episode") is not False
        or launch.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or launch.get("scheduler_state_when_written") != "array_job_held"
        or launch.get("model_calls_per_episode") != TWO_TURN_MODEL_CALLS
        or launch.get("public_experiments_per_episode") != TWO_TURN_EXPERIMENTS
        or launch.get("public_policy_runs_per_episode") != TWO_TURN_POLICY_RUNS
        or launch.get("precommit_sha256") != precommit_digest
        or launch.get("source_tree_sha256")
        != precommit["source_tree_manifest"]["tree_sha256"]
        or not isinstance(scheduler_gate, Mapping)
        or scheduler_gate.get("job_id")
        != precommit["scheduler_preexecution_receipt"]["downstream_job_ids"][0]
        or scheduler_gate.get("depends_on_primary_array_job_id")
        != precommit["scheduler_preexecution_receipt"]["scientist_array_job_id"]
        or scheduler_gate.get("depends_on_fallback_array_job_id")
        != launch.get("array_job_id")
        or authentication.get("launch_receipt_sha256") != _sha256_file(launch_path)
        or authentication.get("source_tree_sha256")
        != precommit["source_tree_manifest"]["tree_sha256"]
        or authentication.get("array_job_id") != launch.get("array_job_id")
        or result.get("launch_receipt_sha256") != _sha256_file(launch_path)
        or result.get("source_tree_sha256")
        != precommit["source_tree_manifest"]["tree_sha256"]
    ):
        raise ValueError("episode changed or opened its precommitted evaluator")

    state = _load_canonical_object(
        root / "two-turn-facade-state.json", "durable facade state"
    )
    if (
        state.get("schema_version") != TWO_TURN_STATE_SCHEMA_VERSION
        or state.get("condition") != condition
        or state.get("turn_index_served") != 2
        or state.get("checkpoint_record_sha256") != checkpoints[0]["record_sha256"]
        or state.get("audit_head_sha256") != actions[-1]["record_sha256"]
        or state.get("audit_records") != len(actions)
    ):
        raise ValueError("published durable facade state does not match the final ledger")

    if condition == "evidencetree":
        run_dir = root / "evidence-tree" / INTERLEAVED_RUN_ID
        strict = verify_run(run_dir)
        snapshot = load_snapshot(run_dir)
        _, _, confirmation_commitment = _confirmation_design(100 + pair_index)
        expected_metadata = _expected_evidence_metadata(
            condition="evidencetree",
            confirmation_seed=100 + pair_index,
            confirmation_commitment=confirmation_commitment,
            evaluator_commitment=commitment["design_sha256"],
            precommit_sha256=precommit_digest,
        )
        if (
            strict.get("verified") is not True
            or strict.get("finished") is not True
            or len(snapshot.claims) != 2
            or any(
                item.active_verification_id is not None for item in snapshot.claims.values()
            )
            or snapshot.manifest.get("run_id") != INTERLEAVED_RUN_ID
            or snapshot.manifest.get("metadata") != expected_metadata
        ):
            raise ValueError("final EvidenceTree ledger is not a terminal two-claim run")
        _, report = _selected_evidencetree_claim(root)
        condition_checks = {
            "strict_replay_verified": True,
            "claim_families": len(snapshot.claims),
            "all_claims_terminal": True,
            "resumed_metadata_exact": True,
        }
    else:
        if (root / "evidence-tree").exists() or (root / "confirmation-receipts").exists():
            raise ValueError("control bundle contains protected confirmation state")
        _, report = _selected_control_claim(root, result)
        condition_checks = {
            "confirmation_state_absent": True,
            "control_submission_authenticated": True,
        }
    claim_b_id = str(claim_ids[1])
    if condition == "evidencetree":
        claim_b_updates = [
            item["payload"]
            for item in actions
            if item["action"] == "advance_claim"
            and item["payload"].get("claim_id") == claim_b_id
        ]
        if not claim_b_updates:
            raise ValueError("claim B lacks final protected observations")
        claim_b_state = claim_b_updates[-1].get("state")
        claim_b_observations = claim_b_updates[-1].get("observations")
    else:
        claim_b_state = "frozen_unvalidated"
        claim_b_observations = 0
    if (
        not isinstance(claim_b_state, str)
        or claim_b_state not in {"supported", "inconclusive", "frozen_unvalidated"}
        or isinstance(claim_b_observations, bool)
        or not isinstance(claim_b_observations, int)
        or claim_b_observations < 0
    ):
        raise ValueError("claim B final state/count is malformed")
    analysis = _validate_analysis(
        root,
        result_summary=result,
        report=report,
        artifacts_by_experiment=artifacts_by_experiment,
    )
    if report.get("analysis_artifact_sha256") == checkpoint.get("analysis_artifact_sha256"):
        raise ValueError("turn two did not update analysis.json after its checkpoint")
    final_binding = validate_final_analysis_binding(
        analysis_path=root / "analysis.json",
        report_path=root / "REPORT.md",
        condition=condition,
        checkpoint_record_sha256=checkpoints[0]["record_sha256"],
        claim_b_id=claim_b_id,
        claim_b_final_state=claim_b_state,
        claim_b_final_observations=claim_b_observations,
        selected_claim_id=str(report["selected_claim_id"]),
    )
    if result.get("final_analysis_binding") != final_binding:
        raise ValueError("result.json does not bind the final analysis provenance")
    manifest = _bundle_manifest(root)
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "passed": True,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "condition": condition,
        "pair_index": pair_index,
        "confirmation_seed": 100 + pair_index,
        "model_call_checks": model_calls,
        "checkpoint_record_sha256": checkpoints[0]["record_sha256"],
        "evaluator_design_sha256": commitment["design_sha256"],
        "source_tree_sha256": precommit["source_tree_manifest"]["tree_sha256"],
        "condition_checks": condition_checks,
        "analysis_checks": analysis,
        "final_analysis_binding": final_binding,
        "public_experiments": len(experiments),
        "bundle_files": manifest,
        "bundle_manifest_sha256": _digest(manifest),
    }


def audit_campaign(episodes_root: Path, *, staged_source: Path) -> dict[str, Any]:
    """Require all eight separately audited fallback episodes."""

    root = episodes_root.resolve()
    if episodes_root.is_symlink() or not root.is_dir():
        raise ValueError("two-turn episodes root must be a real directory")
    source = source_tree_manifest(staged_source)
    audits: list[dict[str, Any]] = []
    for condition in ("evidencetree", "no_evidencetree"):
        for pair_index in range(4):
            matches = sorted((root / condition).glob(f"episode-{pair_index}-*"))
            if len(matches) != 1:
                raise ValueError(
                    f"expected exactly one {condition} episode for pair {pair_index}"
                )
            audit = audit_episode(matches[0], condition=condition, pair_index=pair_index)
            if audit.get("passed") is not True:
                raise ValueError("an episode audit did not pass")
            if audit.get("source_tree_sha256") != source["tree_sha256"]:
                raise ValueError("episode was not executed by this immutable source tree")
            audits.append(
                {
                    "condition": condition,
                    "pair_index": pair_index,
                    "episode_root": str(matches[0]),
                    "bundle_manifest_sha256": audit["bundle_manifest_sha256"],
                    "episode_audit_sha256": _digest(audit),
                    "passed": True,
                }
            )
    return {
        "schema_version": CAMPAIGN_AUDIT_SCHEMA_VERSION,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "passed": True,
        "required_episode_audits": 8,
        "passed_episode_audits": len(audits),
        "audits": audits,
        "scorer_gate": "all_eight_two_turn_bundle_audits_passed",
        "staged_source_root": source["root"],
        "source_tree_sha256": source["tree_sha256"],
    }


def verify_campaign_audit(path: Path) -> dict[str, Any]:
    """Validate the only audit receipt authorized to gate fallback scoring."""

    value = _load_canonical_object(path, "two-turn campaign audit")
    audits = value.get("audits")
    expected = {
        (condition, pair_index)
        for condition in ("evidencetree", "no_evidencetree")
        for pair_index in range(4)
    }
    observed = (
        {
            (item.get("condition"), item.get("pair_index"))
            for item in audits
            if isinstance(item, Mapping)
        }
        if isinstance(audits, list)
        else set()
    )
    if (
        value.get("schema_version") != CAMPAIGN_AUDIT_SCHEMA_VERSION
        or value.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or value.get("passed") is not True
        or value.get("required_episode_audits") != 8
        or value.get("passed_episode_audits") != 8
        or not isinstance(audits, list)
        or len(audits) != 8
        or observed != expected
        or any(
            not isinstance(item, Mapping)
            or item.get("passed") is not True
            or not isinstance(item.get("episode_audit_sha256"), str)
            for item in audits
        )
        or value.get("scorer_gate") != "all_eight_two_turn_bundle_audits_passed"
        or not isinstance(value.get("staged_source_root"), str)
        or not Path(value["staged_source_root"]).is_absolute()
        or not isinstance(value.get("source_tree_sha256"), str)
        or len(value["source_tree_sha256"]) != 64
        or any(
            character not in "0123456789abcdef" for character in value["source_tree_sha256"]
        )
    ):
        raise ValueError(
            "fallback scoring requires all eight two_turn_bundle_audit passes; "
            "the primary published_bundle_audit receipt is not authorized"
        )
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    roots = parser.add_mutually_exclusive_group(required=True)
    roots.add_argument("--episode-root", type=Path)
    roots.add_argument("--episodes-root", type=Path)
    roots.add_argument("--verify-campaign-audit", type=Path)
    parser.add_argument(
        "--condition",
        choices=("evidencetree", "no_evidencetree"),
    )
    parser.add_argument("--pair-index", choices=(0, 1, 2, 3), type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--staged-source", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.verify_campaign_audit is not None:
        if arguments.condition is not None or arguments.pair_index is not None:
            parser.error("campaign-audit verification accepts no condition/pair-index")
        value = verify_campaign_audit(arguments.verify_campaign_audit)
    elif arguments.episodes_root is not None:
        if arguments.condition is not None or arguments.pair_index is not None:
            parser.error("campaign audit does not accept condition/pair-index")
        if arguments.staged_source is None:
            parser.error("campaign audit requires staged-source")
        value = audit_campaign(
            arguments.episodes_root, staged_source=arguments.staged_source
        )
    else:
        if arguments.staged_source is not None:
            parser.error("single-episode audit does not accept staged-source")
        if arguments.condition is None or arguments.pair_index is None:
            parser.error("episode audit requires condition and pair-index")
        value = audit_episode(
            arguments.episode_root,
            condition=arguments.condition,
            pair_index=arguments.pair_index,
        )
    _write_once(arguments.output.resolve(), value)
    print(canonical_json(value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
