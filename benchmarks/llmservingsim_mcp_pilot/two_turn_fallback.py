"""Durable, fixed two-turn fallback for the interleaved scientist campaign.

This is a separately labelled operational fallback.  It does not alter the
frozen one-turn campaign.  The first Codex turn must cross a deterministic
checkpoint, after which a newly started MCP process reconstructs the complete
public-lab and claim state and serves the resumed Codex thread for turn two.

The evaluator is never instantiated here.  Every episode is instead bound to
an external precommit that names the already sealed global evaluator design.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal, TypeAlias

from carbonforge_minilab_host.servingsim.claims_v2 import (
    ServingEvidenceTreeFacade,
)
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    FileContentAddressedCache,
)
from carbonforge_minilab_host.servingsim.provider_v2 import (
    PinnedSimulatorExecutor,
    SealedConfirmationProvider,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json
from evidence_tree import ELOND, EvidenceTree
from evidence_tree.replay import load_snapshot

from .interleaved_campaign import (
    INTERLEAVED_ALPHA,
    INTERLEAVED_COMPILER_POLICY,
    INTERLEAVED_MAX_DISTINCT_CLAIMS,
    INTERLEAVED_RUN_ID,
    CampaignAuditLog,
    CampaignCondition,
    InterleavedCampaignFacade,
    NoEvidenceControlFacade,
    _clone,
    _confirmation_design,
    _digest,
    _error,
    _evaluator_design,
    _known_experiment_ids,
    _write_once,
)
from .interleaved_campaign import (
    build_mcp_server as build_primary_mcp_server,
)
from .paper_canary import ExperimentBoundPilotEvidence
from .pilot import PilotRuntime, ServingSimPilot

TWO_TURN_CAMPAIGN_LABEL = "secondary-fixed-two-turn-fallback-v19"
TWO_TURN_STATE_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-facade-state.v1"
TWO_TURN_PRECOMMIT_SCHEMA_VERSION = "evidencetree.llmservingsim-two-turn-precommit.v4"
TWO_TURN_GLOBAL_EVALUATOR_SEED = 100
TWO_TURN_EXPERIMENTS = 8
TWO_TURN_POLICY_RUNS = 16
TWO_TURN_MODEL_CALLS = 2
TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION = (
    "evidencetree.llmservingsim-two-turn-analysis-binding.v1"
)
TWO_TURN_CHECKPOINT_CONTRACT = {
    "evidencetree_turn_1": (
        "exactly eight experiments and sixteen policy runs; claim A terminal; "
        "at least one feedback-dependent simulator return; distinct claim B "
        "frozen and active; no final selection"
    ),
    "evidencetree_turn_2": (
        "no public experiments; complete claim B; update analysis; freeze final report"
    ),
    "control_turn_1": (
        "exactly eight experiments and sixteen policy runs; two distinct typed claims "
        "frozen; no final selection"
    ),
    "control_turn_2": ("no public experiments; update analysis; freeze final selection"),
}

TurnIndex: TypeAlias = Literal[1, 2]


def _atomic_json(path: Path, value: object) -> None:
    """Durably replace one derived state snapshot below task-local scratch."""

    encoded = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def load_two_turn_precommit(path: Path) -> dict[str, Any]:
    """Authenticate the concrete precommit without opening evaluator outcomes."""

    if path.is_symlink() or not path.is_file():
        raise ValueError("two-turn precommit must be a regular file")
    payload = path.read_bytes()
    value = json.loads(payload)
    if not isinstance(value, dict) or payload != (canonical_json(value) + "\n").encode():
        raise ValueError("two-turn precommit must be canonical newline-terminated JSON")
    required = {
        "schema_version",
        "campaign_label",
        "created_at_utc",
        "run_root",
        "staged_source_root",
        "source_tree_manifest",
        "scheduler_preexecution_receipt",
        "primary_downstream_nonexecution",
        "frozen_evaluator_source_binding",
        "evaluator_output_gate_at_precommit",
        "model",
        "reasoning_effort",
        "model_calls",
        "pair_indices",
        "confirmation_seeds",
        "checkpoint_contract",
        "evaluator",
        "analysis_role",
    }
    evaluator_required = {
        "global_preregistration_file_sha256",
        "design_seed",
        "design_sha256",
        "scheduler_preexecution_receipt_file_sha256",
        "primary_incomplete_receipt_file_sha256",
        "primary_downstream_nonexecution_sha256",
        "source_commitment_file_sha256",
        "source_full_tree_receipt_file_sha256",
        "source_full_tree_manifest_file_sha256",
        "tape_status",
        "reuse_rule",
    }
    evaluator = value.get("evaluator")
    if (
        set(value) != required
        or value.get("schema_version") != TWO_TURN_PRECOMMIT_SCHEMA_VERSION
        or value.get("campaign_label") != TWO_TURN_CAMPAIGN_LABEL
        or value.get("model") != "gpt-5.6-terra"
        or value.get("reasoning_effort") != "medium"
        or value.get("model_calls") != TWO_TURN_MODEL_CALLS
        or value.get("pair_indices") != [0, 1, 2, 3]
        or value.get("confirmation_seeds") != [100, 101, 102, 103]
        or value.get("checkpoint_contract") != TWO_TURN_CHECKPOINT_CONTRACT
        or not isinstance(value.get("run_root"), str)
        or not Path(value["run_root"]).is_absolute()
        or not isinstance(value.get("staged_source_root"), str)
        or not Path(value["staged_source_root"]).is_absolute()
        or not isinstance(value.get("analysis_role"), str)
        or not value["analysis_role"].strip()
        or not isinstance(evaluator, dict)
        or set(evaluator) != evaluator_required
        or evaluator.get("design_seed") != TWO_TURN_GLOBAL_EVALUATOR_SEED
        or evaluator.get("tape_status") != "committed_not_instantiated"
        or not isinstance(evaluator.get("reuse_rule"), str)
        or not evaluator["reuse_rule"].strip()
    ):
        raise ValueError("two-turn precommit has an incompatible fixed design")
    source_manifest = value.get("source_tree_manifest")
    scheduler_receipt = value.get("scheduler_preexecution_receipt")
    primary_nonexecution = value.get("primary_downstream_nonexecution")
    frozen_evaluator = value.get("frozen_evaluator_source_binding")
    output_gate = value.get("evaluator_output_gate_at_precommit")
    if (
        not isinstance(source_manifest, dict)
        or set(source_manifest)
        != {"schema_version", "root", "root_mode", "entries", "tree_sha256"}
        or source_manifest.get("schema_version")
        != "evidencetree.llmservingsim-staged-source-manifest.v1"
        or source_manifest.get("root") != value["staged_source_root"]
        or not isinstance(source_manifest.get("entries"), list)
        or not source_manifest["entries"]
        or not isinstance(scheduler_receipt, dict)
        or set(scheduler_receipt)
        != {
            "relative_path",
            "file_sha256",
            "receipt_sha256",
            "downstream_job_ids",
            "scientist_array_job_id",
            "all_pending_on_dependencies_at_capture",
        }
        or scheduler_receipt.get("all_pending_on_dependencies_at_capture") is not True
        or not isinstance(scheduler_receipt.get("downstream_job_ids"), list)
        or len(scheduler_receipt["downstream_job_ids"]) != 4
        or not isinstance(scheduler_receipt.get("scientist_array_job_id"), str)
        or not scheduler_receipt["scientist_array_job_id"].isdigit()
        or not isinstance(output_gate, dict)
        or output_gate.get("all_absent") is not True
        or not isinstance(primary_nonexecution, dict)
        or primary_nonexecution.get("all_cancelled_zero_runtime") is not True
        or not isinstance(primary_nonexecution.get("jobs"), list)
        or len(primary_nonexecution["jobs"]) != 4
        or not isinstance(frozen_evaluator, dict)
        or frozen_evaluator.get("source_read_only_at_capture") is not True
        or frozen_evaluator.get("regular_files") != 1731
    ):
        raise ValueError("two-turn precommit environmental bindings are malformed")
    source_body = {
        key: item for key, item in source_manifest.items() if key != "tree_sha256"
    }
    if source_manifest["tree_sha256"] != _digest(source_body):
        raise ValueError("precommit source manifest digest is invalid")
    for field, raw in (
        ("source_tree_sha256", source_manifest.get("tree_sha256")),
        (
            "global_preregistration_file_sha256",
            evaluator.get("global_preregistration_file_sha256"),
        ),
        (
            "scheduler_preexecution_receipt_file_sha256",
            evaluator.get("scheduler_preexecution_receipt_file_sha256"),
        ),
        (
            "primary_incomplete_receipt_file_sha256",
            evaluator.get("primary_incomplete_receipt_file_sha256"),
        ),
        (
            "primary_downstream_nonexecution_sha256",
            evaluator.get("primary_downstream_nonexecution_sha256"),
        ),
        (
            "source_commitment_file_sha256",
            evaluator.get("source_commitment_file_sha256"),
        ),
        (
            "source_full_tree_receipt_file_sha256",
            evaluator.get("source_full_tree_receipt_file_sha256"),
        ),
        (
            "source_full_tree_manifest_file_sha256",
            evaluator.get("source_full_tree_manifest_file_sha256"),
        ),
        ("design_sha256", evaluator.get("design_sha256")),
        ("scheduler_receipt_file_sha256", scheduler_receipt.get("file_sha256")),
        ("scheduler_receipt_sha256", scheduler_receipt.get("receipt_sha256")),
    ):
        if (
            not isinstance(raw, str)
            or len(raw) != 64
            or any(character not in "0123456789abcdef" for character in raw)
        ):
            raise ValueError(f"precommit {field} must be a lowercase SHA-256")
    design, digest = _evaluator_design(TWO_TURN_GLOBAL_EVALUATOR_SEED)
    if evaluator["design_sha256"] != digest:
        raise ValueError("precommit does not bind the fixed unopened evaluator design")
    if design["instantiated_during_scientist_episode"] is not False:
        raise AssertionError("evaluator design unexpectedly instantiates a tape")
    return _clone(value)


def _expected_evidence_metadata(
    *,
    condition: CampaignCondition,
    confirmation_seed: int,
    confirmation_commitment: str,
    evaluator_commitment: str,
    precommit_sha256: str,
) -> dict[str, Any]:
    return {
        "benchmark": "llmservingsim_two_turn_fallback",
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "condition": condition,
        "confirmation_boundary": "fresh_provider_owned_simulator_workloads",
        "confirmation_design_sha256": confirmation_commitment,
        "confirmation_seed": confirmation_seed,
        "evaluator_design_sha256": evaluator_commitment,
        "model_calls": TWO_TURN_MODEL_CALLS,
        "precommit_sha256": precommit_sha256,
    }


def validate_final_analysis_binding(
    *,
    analysis_path: Path,
    report_path: Path,
    condition: CampaignCondition,
    checkpoint_record_sha256: str,
    claim_b_id: str,
    claim_b_final_state: str,
    claim_b_final_observations: int,
    selected_claim_id: str,
) -> dict[str, Any]:
    """Require final scientist artifacts to name the substantive turn boundary."""

    if analysis_path.is_symlink() or not analysis_path.is_file():
        raise ValueError("final analysis.json must be a regular file")
    if report_path.is_symlink() or not report_path.is_file():
        raise ValueError("final REPORT.md must be a regular file")
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if not isinstance(analysis, dict):
        raise ValueError("final analysis.json must contain an object")
    expected = {
        "schema_version": TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "condition": condition,
        "turn1_checkpoint_record_sha256": checkpoint_record_sha256,
        "claim_b_final": {
            "claim_id": claim_b_id,
            "state": claim_b_final_state,
            "observation_count": claim_b_final_observations,
        },
        "selected_claim_id": selected_claim_id,
    }
    if analysis.get("two_turn_provenance") != expected:
        raise ValueError("analysis.json lacks its exact structured two-turn provenance")
    report = report_path.read_text(encoding="utf-8")
    required_lines = (
        f"Two-turn checkpoint: {checkpoint_record_sha256}",
        (
            f"Claim B final: {claim_b_id} | {claim_b_final_state} | "
            f"observations={claim_b_final_observations}"
        ),
        f"Selected claim: {selected_claim_id}",
    )
    if any(line not in report for line in required_lines):
        raise ValueError("REPORT.md lacks exact two-turn checkpoint/claim binding lines")
    return expected


class _DurableTwoTurn:
    """Shared state reconstruction and checkpoint enforcement for both arms."""

    audit: CampaignAuditLog
    condition: CampaignCondition

    def _init_two_turn(
        self,
        *,
        turn_index: TurnIndex,
        state_path: Path,
        precommit_sha256: str,
    ) -> None:
        if turn_index not in {1, 2}:
            raise ValueError("turn_index must be one or two")
        self.turn_index = turn_index
        self.state_path = state_path
        self.precommit_sha256 = precommit_sha256
        self._restore_from_audit()
        checkpointed = self._checkpoint_record() is not None
        if turn_index == 1 and checkpointed:
            raise ValueError("turn one cannot restart after its checkpoint")
        if turn_index == 2 and not checkpointed:
            raise ValueError("turn two requires the durable turn-one checkpoint")
        self._persist_state()

    def _checkpoint_record(self) -> dict[str, Any] | None:
        records = [
            item for item in self.audit.records() if item["action"] == "checkpoint_turn_1"
        ]
        if len(records) > 1:
            raise ValueError("campaign contains multiple turn-one checkpoints")
        return None if not records else records[0]

    def _restore_from_audit(self) -> None:
        records = list(self.audit.records())
        experiment_order: list[str] = []
        claim_digests: dict[str, str] = {}
        frozen_control: dict[str, dict[str, Any]] = {}
        registrations = 0
        updates = 0
        last_evidence_sequence = 0
        post_evidence: set[str] = set()
        for item in records:
            action = item["action"]
            payload = item["payload"]
            if action == "run_experiment":
                experiment_id = str(payload["experiment_id"])
                experiment_order.append(experiment_id)
                if payload.get("after_protected_feedback") is True:
                    post_evidence.add(experiment_id)
            elif action == "register_serving_claim":
                registrations += 1
                claim_id = str(payload["claim_id"])
                claim_digest = str(payload["claim_digest"])
                claim_digests[claim_id] = claim_digest
                if "claim" in payload:
                    frozen_control[claim_id] = _clone(payload)
            elif action == "advance_claim":
                updates += 1
                last_evidence_sequence = int(item["sequence"])
        if isinstance(self, InterleavedCampaignFacade):
            self._experiment_order = experiment_order
            self._claim_digests = claim_digests
            self._registrations = registrations
            self._evidence_updates = updates
            self._last_evidence_sequence = last_evidence_sequence
            self._post_evidence_experiments = post_evidence
        if isinstance(self, NoEvidenceControlFacade):
            self._claims = frozen_control

    def _state_value(self) -> dict[str, Any]:
        records = list(self.audit.records())
        checkpoint = self._checkpoint_record()
        if isinstance(self, InterleavedCampaignFacade):
            experiment_order = list(self._experiment_order)
            claim_digests = dict(sorted(self._claim_digests.items()))
            registrations = self._registrations
            updates = self._evidence_updates
            post_evidence = sorted(self._post_evidence_experiments)
        else:
            experiment_order = [
                item["payload"]["experiment_id"]
                for item in records
                if item["action"] == "run_experiment"
            ]
            claim_digests = {
                key: value["claim_digest"] for key, value in sorted(self._claims.items())
            }
            registrations = len(self._claims)
            updates = 0
            post_evidence = []
        return {
            "schema_version": TWO_TURN_STATE_SCHEMA_VERSION,
            "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
            "condition": self.condition,
            "turn_index_served": self.turn_index,
            "phase": "turn_2" if checkpoint is not None else "turn_1",
            "precommit_sha256": self.precommit_sha256,
            "audit_records": len(records),
            "audit_head_sha256": (
                "0" * 64 if not records else records[-1]["record_sha256"]
            ),
            "checkpoint_record_sha256": (
                None if checkpoint is None else checkpoint["record_sha256"]
            ),
            "experiment_order": experiment_order,
            "claim_digests": claim_digests,
            "claim_registrations": registrations,
            "protected_updates": updates,
            "post_feedback_experiment_ids": post_evidence,
        }

    def _persist_state(self) -> None:
        _atomic_json(self.state_path, self._state_value())

    def _checkpoint_block(self) -> dict[str, Any] | None:
        if self.turn_index == 1 and self._checkpoint_record() is not None:
            return _error(
                "turn-one checkpoint is sealed; return the checkpoint sentinel now"
            )
        return None

    def lab_status(self) -> dict[str, Any]:
        prior = [
            item
            for item in self.pilot.trace_records()
            if item.get("method") == "lab_status"
        ]
        if self.turn_index != 1 or prior:
            return _error("lab_status is available exactly once, in turn one")
        return super().lab_status()

    def _turn_two_required(self) -> dict[str, Any] | None:
        if self.turn_index != 2:
            return _error("finish_run is reserved for the planned second turn")
        if self._checkpoint_record() is None:
            return _error("turn-one checkpoint is missing")
        return None

    def checkpoint_turn(self, analysis_artifact_sha256: str) -> dict[str, Any]:
        """Seal the fixed turn-one boundary; it is never a final selection."""

        if self.turn_index != 1:
            return _error("checkpoint_turn is available only in turn one")
        if self._checkpoint_record() is not None:
            return _error("turn-one checkpoint is already sealed")
        if (
            not isinstance(analysis_artifact_sha256, str)
            or len(analysis_artifact_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in analysis_artifact_sha256
            )
        ):
            return _error("checkpoint requires analysis.json's lowercase SHA-256")
        experiment_ids = list(_known_experiment_ids(self.pilot))
        experiment_records = [
            item
            for item in self.pilot.trace_records()
            if item.get("method") == "run_experiment"
        ]
        policy_runs = sum(
            len(item.get("params", {}).get("policy_ids", [])) for item in experiment_records
        )
        if (
            len(experiment_ids) != TWO_TURN_EXPERIMENTS
            or len(experiment_records) != TWO_TURN_EXPERIMENTS
            or policy_runs != TWO_TURN_POLICY_RUNS
            or any(
                len(item.get("params", {}).get("policy_ids", [])) != 2
                for item in experiment_records
            )
        ):
            return _error(
                f"checkpoint requires exactly {TWO_TURN_EXPERIMENTS} public "
                f"experiments and {TWO_TURN_POLICY_RUNS} policy runs, two per experiment"
            )
        claims = self.list_claims()
        if claims.get("ok") is not True:
            return claims
        claim_states = claims.get("claims", [])
        if len(claim_states) != 2:
            return _error("checkpoint requires exactly two distinct frozen claims")
        claim_ids = [str(item["claim_id"]) for item in claim_states]
        if len(set(claim_ids)) != 2:
            return _error("checkpoint claims A and B must be scientifically distinct")
        if self.condition == "evidencetree":
            first, second = claim_states
            if first.get("state") not in {"supported", "inconclusive"}:
                return _error("claim A must be terminal before the checkpoint")
            if second.get("state") != "active":
                return _error("claim B must be frozen and active at the checkpoint")
            if not self._post_evidence_experiments:
                return _error(
                    "checkpoint requires a feedback-dependent return to LLMServingSim"
                )
            records = list(self.audit.records())
            terminal_a = [
                item
                for item in records
                if item["action"] == "advance_claim"
                and item["payload"].get("claim_id") == claim_ids[0]
                and item["payload"].get("state") in {"supported", "inconclusive"}
            ]
            claim_b_registration = [
                item
                for item in records
                if item["action"] == "register_serving_claim"
                and item["payload"].get("claim_id") == claim_ids[1]
            ]
            if (
                len(terminal_a) != 1
                or len(claim_b_registration) != 1
                or any(
                    item["action"] == "advance_claim"
                    and item["payload"].get("claim_id") == claim_ids[1]
                    for item in records
                )
                or not any(
                    item["action"] == "run_experiment"
                    and item["payload"].get("after_protected_feedback") is True
                    and terminal_a[0]["sequence"]
                    < item["sequence"]
                    < claim_b_registration[0]["sequence"]
                    for item in records
                )
            ):
                return _error(
                    "checkpoint requires claim A terminal, then a feedback-dependent "
                    "simulator return, then claim B frozen"
                )
        else:
            if any(item.get("state") != "frozen_unvalidated" for item in claim_states):
                return _error("both control claims must be frozen but unvalidated")
        event = self.audit.append(
            "checkpoint_turn_1",
            {
                "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
                "condition": self.condition,
                "experiment_count": len(experiment_ids),
                "policy_run_count": policy_runs,
                "claim_ids_in_order": claim_ids,
                "claim_states_in_order": [item["state"] for item in claim_states],
                "analysis_artifact_sha256": analysis_artifact_sha256,
                "final_selection_frozen": False,
                "next_turn": 2,
            },
        )
        self._persist_state()
        return {
            "ok": True,
            "checkpoint": "turn_1_complete",
            "checkpoint_record_sha256": event["record_sha256"],
            "analysis_artifact_sha256": analysis_artifact_sha256,
            "next_turn": 2,
            "final_selection_frozen": False,
        }


class TwoTurnEvidenceFacade(_DurableTwoTurn, InterleavedCampaignFacade):
    """EvidenceTree arm with a restart-safe boundary before claim-B evidence."""

    def __init__(
        self,
        *args: Any,
        turn_index: TurnIndex,
        state_path: Path,
        precommit_sha256: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._init_two_turn(
            turn_index=turn_index,
            state_path=state_path,
            precommit_sha256=precommit_sha256,
        )

    def run_experiment(
        self,
        prefix_reuse: str,
        arrival_pattern: str,
        request_mix: str,
        realization: int,
        policy_ids: list[str],
    ) -> dict[str, Any]:
        blocked = self._checkpoint_block()
        if blocked is not None:
            return blocked
        if self.turn_index == 2:
            return _error("EvidenceTree turn two is reserved for completing claim B")
        if len(_known_experiment_ids(self.pilot)) >= TWO_TURN_EXPERIMENTS:
            return _error("turn one already completed its exact eight public experiments")
        if len(_known_experiment_ids(self.pilot)) == TWO_TURN_EXPERIMENTS - 1:
            # The checkpoint requires a public experiment strictly after claim
            # A is terminal, so the final experiment stays reserved until then;
            # this makes the already precommitted contract mechanically
            # satisfiable instead of silently forfeitable.
            terminal = any(
                item["payload"].get("state") in {"supported", "inconclusive"}
                for item in self.audit.records()
                if item["action"] == "advance_claim"
            )
            if not terminal:
                return _error(
                    "the eighth public experiment is reserved until claim A is "
                    "terminal; advance claim A to a terminal state first"
                )
        before = len(self.audit.records())
        result = super().run_experiment(
            prefix_reuse=prefix_reuse,
            arrival_pattern=arrival_pattern,
            request_mix=request_mix,
            realization=realization,
            policy_ids=policy_ids,
        )
        if len(self.audit.records()) != before:
            self._persist_state()
        return result

    def register_serving_claim(
        self,
        raw_claim: dict[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        blocked = self._checkpoint_block()
        if blocked is not None:
            return blocked
        if self.turn_index == 2:
            return _error("both claims must be frozen before the turn-one checkpoint")
        before = len(self.audit.records())
        result = super().register_serving_claim(
            raw_claim=raw_claim,
            evidence_experiment_ids=evidence_experiment_ids,
        )
        if result.get("ok") is True and len(set(self._claim_digests)) != len(
            self._claim_digests
        ):
            raise AssertionError("claim identity map is inconsistent")
        if len(self.audit.records()) != before:
            self._persist_state()
        return result

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        blocked = self._checkpoint_block()
        if blocked is not None:
            return blocked
        before = len(self.audit.records())
        result = super().advance_claim(claim_id, max_observations=max_observations)
        if len(self.audit.records()) != before:
            self._persist_state()
        return result

    def finish_run(self, report: dict[str, Any]) -> dict[str, Any]:
        blocked = self._turn_two_required()
        if blocked is not None:
            return blocked
        checkpoint = self._checkpoint_record()
        assert checkpoint is not None
        if report.get("analysis_artifact_sha256") == checkpoint["payload"].get(
            "analysis_artifact_sha256"
        ):
            return _error("turn two must update analysis.json after completing claim B")
        before = len(self.audit.records())
        result = super().finish_run(report)
        if len(self.audit.records()) != before:
            self._persist_state()
        return result


class TwoTurnControlFacade(_DurableTwoTurn, NoEvidenceControlFacade):
    """Control arm with an immutable candidate set before final selection."""

    def __init__(
        self,
        *args: Any,
        turn_index: TurnIndex,
        state_path: Path,
        precommit_sha256: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._init_two_turn(
            turn_index=turn_index,
            state_path=state_path,
            precommit_sha256=precommit_sha256,
        )

    def run_experiment(
        self,
        prefix_reuse: str,
        arrival_pattern: str,
        request_mix: str,
        realization: int,
        policy_ids: list[str],
    ) -> dict[str, Any]:
        blocked = self._checkpoint_block()
        if blocked is not None:
            return blocked
        if self.turn_index == 2:
            return _error("control turn two cannot run new public experiments")
        if len(_known_experiment_ids(self.pilot)) >= TWO_TURN_EXPERIMENTS:
            return _error("turn one already completed its exact eight public experiments")
        before = len(self.audit.records())
        result = super().run_experiment(
            prefix_reuse=prefix_reuse,
            arrival_pattern=arrival_pattern,
            request_mix=request_mix,
            realization=realization,
            policy_ids=policy_ids,
        )
        if len(self.audit.records()) != before:
            self._persist_state()
        return result

    def register_serving_claim(
        self,
        raw_claim: dict[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        blocked = self._checkpoint_block()
        if blocked is not None:
            return blocked
        if self.turn_index == 2:
            return _error("control candidate claims were frozen at turn-one checkpoint")
        before = len(self.audit.records())
        result = super().register_serving_claim(
            raw_claim=raw_claim,
            evidence_experiment_ids=evidence_experiment_ids,
        )
        if len(self.audit.records()) != before:
            self._persist_state()
        return result

    def finish_run(self, report: dict[str, Any]) -> dict[str, Any]:
        blocked = self._turn_two_required()
        if blocked is not None:
            return blocked
        checkpoint = self._checkpoint_record()
        assert checkpoint is not None
        if report.get("analysis_artifact_sha256") == checkpoint["payload"].get(
            "analysis_artifact_sha256"
        ):
            return _error("turn two must update analysis.json before final selection")
        before = len(self.audit.records())
        result = super().finish_run(report)
        if len(self.audit.records()) != before:
            self._persist_state()
        return result


def build_two_turn_campaign(
    *,
    condition: CampaignCondition,
    run_root: Path,
    runtime: PilotRuntime,
    trace_path: Path,
    max_experiments: int,
    max_policy_evaluations: int,
    confirmation_seed: int,
    turn_index: TurnIndex,
    precommit_path: Path,
) -> tuple[TwoTurnEvidenceFacade | TwoTurnControlFacade, EvidenceTree | None]:
    """Create on turn one and strictly resume on turn two."""

    if (
        max_experiments != TWO_TURN_EXPERIMENTS
        or max_policy_evaluations != TWO_TURN_POLICY_RUNS
    ):
        raise ValueError("the fixed fallback requires exactly 8 experiments/16 policy runs")
    precommit = load_two_turn_precommit(precommit_path)
    precommit_sha256 = _digest(precommit)
    pilot = ServingSimPilot(
        run_root=run_root,
        runtime=runtime,
        trace_path=trace_path,
        max_experiments=max_experiments,
        max_policy_evaluations=max_policy_evaluations,
    )
    private_root = run_root / "private"
    audit = CampaignAuditLog(private_root / "campaign-actions.jsonl")
    evaluator_design, evaluator_commitment = _evaluator_design(
        TWO_TURN_GLOBAL_EVALUATOR_SEED
    )
    if evaluator_commitment != precommit["evaluator"]["design_sha256"]:
        raise ValueError("episode precommit and unopened evaluator design disagree")
    _write_once(private_root / "sealed-evaluator-design.json", evaluator_design)
    _write_once(
        private_root / "evaluator-commitment.json",
        {
            "schema_version": "evidencetree.llmservingsim-evaluator-commitment.v1",
            "design_sha256": evaluator_commitment,
            "tape_status": "committed_not_instantiated",
        },
    )
    if not audit.records():
        audit.append(
            "preregister_evaluator",
            {
                "design_sha256": evaluator_commitment,
                "tape_status": "committed_not_instantiated",
            },
        )
        audit.append(
            "bind_two_turn_precommit",
            {
                "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
                "precommit_sha256": precommit_sha256,
                "model_calls": TWO_TURN_MODEL_CALLS,
            },
        )
    else:
        binding = [
            item for item in audit.records() if item["action"] == "bind_two_turn_precommit"
        ]
        if (
            len(binding) != 1
            or binding[0]["payload"].get("precommit_sha256") != precommit_sha256
        ):
            raise ValueError("resumed facade is bound to another two-turn precommit")
    state_path = private_root / "two-turn-facade-state.json"
    if condition == "no_evidencetree":
        return (
            TwoTurnControlFacade(
                pilot,
                private_root=private_root,
                audit=audit,
                evaluator_commitment_sha256=evaluator_commitment,
                turn_index=turn_index,
                state_path=state_path,
                precommit_sha256=precommit_sha256,
            ),
            None,
        )
    if condition != "evidencetree":
        raise ValueError("condition must be evidencetree or no_evidencetree")

    catalog, resource_specs, confirmation_commitment = _confirmation_design(
        confirmation_seed
    )
    executor = PinnedSimulatorExecutor(
        run_root=private_root,
        engine=runtime.engine,
        image=runtime.image,
        source=runtime.source,
        python_deps=runtime.python_deps,
        catalog=catalog,
    )
    cache = FileContentAddressedCache(private_root / "sealed-confirmation-cache")
    providers = [
        SealedConfirmationProvider(
            spec=spec,
            catalog=catalog,
            executor=executor,
            cache=cache,
            state_root=private_root / "sealed-confirmation",
        )
        for spec in resource_specs
    ]
    tree_dir = private_root / "evidence-tree" / INTERLEAVED_RUN_ID
    expected_metadata = _expected_evidence_metadata(
        condition=condition,
        confirmation_seed=confirmation_seed,
        confirmation_commitment=confirmation_commitment,
        evaluator_commitment=evaluator_commitment,
        precommit_sha256=precommit_sha256,
    )
    if turn_index == 1:
        if tree_dir.exists():
            raise FileExistsError("turn one cannot reuse an EvidenceTree ledger")
        tree = EvidenceTree.create(
            tree_dir.parent,
            providers=providers,
            run_id=INTERLEAVED_RUN_ID,
            procedure=ELOND(INTERLEAVED_ALPHA),
            compiler_policy=INTERLEAVED_COMPILER_POLICY,
            metadata=expected_metadata,
        )
    else:
        tree = EvidenceTree.resume(tree_dir, providers=providers)
    snapshot = load_snapshot(tree_dir)
    if (
        snapshot.manifest.get("run_id") != INTERLEAVED_RUN_ID
        or snapshot.manifest.get("metadata") != expected_metadata
        or snapshot.manifest.get("procedure") != ELOND(INTERLEAVED_ALPHA).to_dict()
        or snapshot.manifest.get("compiler_policy") != INTERLEAVED_COMPILER_POLICY.to_dict()
    ):
        tree.close()
        raise ValueError(
            "resumed EvidenceTree metadata/design does not match this exact episode"
        )
    evidence = ExperimentBoundPilotEvidence(
        pilot,
        ServingEvidenceTreeFacade(
            tree,
            max_claims=INTERLEAVED_MAX_DISTINCT_CLAIMS,
        ),
    )
    return (
        TwoTurnEvidenceFacade(
            pilot,
            evidence,
            audit=audit,
            evaluator_commitment_sha256=evaluator_commitment,
            turn_index=turn_index,
            state_path=state_path,
            precommit_sha256=precommit_sha256,
        ),
        tree,
    )


def build_two_turn_mcp_server(
    facade: TwoTurnEvidenceFacade | TwoTurnControlFacade,
) -> Any:
    server = build_primary_mcp_server(facade)
    try:
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover
        raise RuntimeError(
            "the MCP extra is required; run with `uv run --extra mcp`"
        ) from error
    server.tool(
        title="Seal the fixed end-of-turn-one checkpoint",
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=True, openWorldHint=False
        ),
        structured_output=True,
    )(facade.checkpoint_turn)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve one turn of the fixed two-turn LLMServingSim fallback"
    )
    parser.add_argument(
        "--condition", choices=("evidencetree", "no_evidencetree"), required=True
    )
    parser.add_argument("--turn-index", choices=(1, 2), required=True, type=int)
    parser.add_argument("--precommit", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument(
        "--engine", choices=("singularity", "apptainer"), default="singularity"
    )
    parser.add_argument("--max-experiments", required=True, type=int)
    parser.add_argument("--max-policy-evaluations", required=True, type=int)
    parser.add_argument("--confirmation-seed", required=True, type=int)
    arguments = parser.parse_args(argv)
    runtime = PilotRuntime.staged(arguments.runtime_root, engine=arguments.engine)
    facade, tree = build_two_turn_campaign(
        condition=arguments.condition,
        run_root=arguments.run_root,
        runtime=runtime,
        trace_path=arguments.trace,
        max_experiments=arguments.max_experiments,
        max_policy_evaluations=arguments.max_policy_evaluations,
        confirmation_seed=arguments.confirmation_seed,
        turn_index=arguments.turn_index,
        precommit_path=arguments.precommit,
    )
    try:
        build_two_turn_mcp_server(facade).run(transport="stdio")
    finally:
        if tree is not None:
            tree.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
