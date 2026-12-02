from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest

from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import (
    CampaignAuditLog,
    InterleavedCampaignFacade,
    NoEvidenceControlFacade,
    _confirmation_design,
    _evaluator_design,
    build_mcp_server,
)
from slurm.llmservingsim_mcp_pilot.run_interleaved_scientist import (
    EXPERIMENT_BUDGET,
    POLICY_EVALUATION_BUDGET,
    _interleaving_is_valid,
    _uses_one_matched_cache_pair,
    build_codex_command,
    scientist_prompt,
)


def _claim(*, factor: str = "prefix_reuse") -> dict[str, str]:
    levels = {
        "prefix_reuse": ("high", "none"),
        "arrival_pattern": ("bursty", "sparse"),
        "request_mix": ("prefill_heavy", "decode_heavy"),
    }
    favored, reference = levels[factor]
    return {
        "claim_type": "factor_interaction",
        "factor": factor,
        "favored_level": favored,
        "reference_level": reference,
        "candidate_policy_id": "cache_on_batch_conservative",
        "baseline_policy_id": "cache_off_batch_conservative",
    }


class _Pilot:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def lab_status(self) -> dict[str, Any]:
        return {"schema_version": "test-lab", "remaining_experiments": 10}

    def run_experiment(self, **kwargs: Any) -> dict[str, Any]:
        digest = hashlib.sha256(str(len(self.records) + 1).encode()).hexdigest()
        result = {"request_digest": digest, "measurements": [], "kwargs": kwargs}
        self.records.append(
            {"method": "run_experiment", "params": kwargs, "result": result}
        )
        return result

    def trace_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.records)


class _Evidence:
    def __init__(self) -> None:
        self.claims: dict[str, dict[str, Any]] = {}
        self.finished: dict[str, Any] | None = None

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return {"ok": True, "templates": {"factor_interaction": {}}}

    def register_serving_claim(
        self, raw_claim: dict[str, Any], evidence_experiment_ids: list[str]
    ) -> dict[str, Any]:
        suffix = "a" if raw_claim["factor"] == "prefix_reuse" else "b"
        claim_id = f"serving-claim-{suffix * 24}"
        prior = self.claims.get(claim_id)
        replication = 0 if prior is None else prior["replication_count"] + 1
        self.claims[claim_id] = {
            "claim_id": claim_id,
            "claim_type": raw_claim["claim_type"],
            "state": "active",
            "log_e_value": 0.0,
            "log_threshold": 3.5,
            "observations": 0,
            "replication_count": replication,
            "supported": False,
            "raw_claim": raw_claim,
            "evidence_experiment_ids": evidence_experiment_ids,
        }
        return {"ok": True, **self.claims[claim_id]}

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        assert max_observations == 1
        claim = self.claims[claim_id]
        claim["observations"] += 1
        claim["log_e_value"] += 0.25
        return {
            "ok": True,
            **claim,
            "raw_confirmation_observation": 1,
            "sealed_workload_key": "must-not-leak",
        }

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        return {"ok": True, **self.claims[claim_id]}

    def list_claims(self) -> dict[str, Any]:
        return {"ok": True, "claims": list(self.claims.values())}

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        self.finished = summary
        return {"ok": True, "finished": True}


def _run(facade: InterleavedCampaignFacade | NoEvidenceControlFacade) -> str:
    result = facade.run_experiment(
        "high",
        "bursty",
        "prefill_heavy",
        len(facade.pilot.trace_records()),
        ["cache_off_batch_conservative", "cache_on_batch_conservative"],
    )
    return result["evidence_experiment_id"]


def test_evidence_condition_enforces_a_real_interleaved_second_claim() -> None:
    pilot = _Pilot()
    evidence = _Evidence()
    facade = InterleavedCampaignFacade(pilot, evidence)
    assert facade.register_serving_claim(_claim(), ["experiment-missing"])["ok"] is False

    first, second = _run(facade), _run(facade)
    raw = _claim()
    registered = facade.register_serving_claim(raw, [first, second])
    assert registered["ok"] is True
    raw["favored_level"] = "none"
    assert facade._frozen_claims[registered["claim_id"]]["favored_level"] == "high"

    first_update = facade.advance_claim(registered["claim_id"])
    second_update = facade.advance_claim(registered["claim_id"])
    blocked = facade.advance_claim(registered["claim_id"])
    assert first_update["ok"] is second_update["ok"] is True
    assert blocked["ok"] is False
    assert "raw_confirmation_observation" not in first_update
    assert "sealed_workload_key" not in first_update
    assert set(first_update) <= {
        "ok",
        "claim_id",
        "claim_type",
        "state",
        "log_e_value",
        "log_threshold",
        "observations",
        "replication_count",
        "supported",
        "campaign",
    }

    followup = _run(facade)
    assert facade.advance_claim(registered["claim_id"])["ok"] is True
    second_claim = facade.register_serving_claim(
        _claim(factor="arrival_pattern"), [second, followup]
    )
    assert second_claim["ok"] is True
    actions = [item["action"] for item in facade.audit.records()]
    assert actions == [
        "run_experiment",
        "run_experiment",
        "register_serving_claim",
        "advance_claim",
        "advance_claim",
        "run_experiment",
        "advance_claim",
        "register_serving_claim",
    ]


def test_evidence_condition_freezes_a_structured_terminal_report() -> None:
    pilot = _Pilot()
    evidence = _Evidence()
    facade = InterleavedCampaignFacade(pilot, evidence)
    first, second = _run(facade), _run(facade)
    claim_a = facade.register_serving_claim(_claim(), [first, second])
    facade.advance_claim(claim_a["claim_id"])
    followup = _run(facade)
    assert (
        facade.register_serving_claim(_claim(factor="arrival_pattern"), [followup])["ok"]
        is True
    )
    for claim in evidence.claims.values():
        claim["state"] = "inconclusive"
    report = {
        "selected_claim_id": claim_a["claim_id"],
        "conclusion": "inconclusive",
        "scientific_summary": "Caching did not survive protected confirmation.",
        "caveats": ["The simulator grid is narrow."],
        "evidence_experiment_ids": [first, second, followup],
        "analysis_artifact_sha256": "c" * 64,
    }
    assert facade.finish_run(report) == {"ok": True, "finished": True}
    assert evidence.finished is not None
    assert evidence.finished["condition"] == "evidencetree"
    assert evidence.finished["selected_claim_digest"]


def test_control_freezes_typed_submission_without_touching_evaluator_tape(
    tmp_path: Path,
) -> None:
    pilot = _Pilot()
    private = tmp_path / "private"
    facade = NoEvidenceControlFacade(
        pilot,
        private_root=private,
        audit=CampaignAuditLog(private / "campaign-actions.jsonl"),
    )
    first, second = _run(facade), _run(facade)
    registered = facade.register_serving_claim(_claim(), [first, second])
    assert registered["ok"] is True
    assert registered["state"] == "frozen_unvalidated"
    report = {
        "selected_claim_id": registered["claim_id"],
        "conclusion": "unvalidated",
        "scientific_summary": "Caching appears useful under high prefix reuse.",
        "caveats": ["No protected evidence was shown during investigation."],
        "evidence_experiment_ids": [first, second],
        "analysis_artifact_sha256": "d" * 64,
    }
    finished = facade.finish_run(report)
    assert finished["ok"] is True
    assert finished["evaluator_tape_status"] == "not_instantiated"
    assert (private / "control-submission.json").is_file()
    assert not (private / "evidence-tree").exists()
    assert not (private / "sealed-confirmation").exists()


def test_interleaved_confirmation_resources_are_disjoint_and_committed() -> None:
    catalog, resources, commitment = _confirmation_design(7)
    assert len(resources) == 4
    assert len(catalog) == 4 * 80
    assert len({item.generator_index for item in catalog.values()}) == len(catalog)
    assert len({item.resource_id for item in resources}) == 4
    assert len(commitment) == 64


def test_preregistered_evaluator_namespace_is_fresh_and_publicly_opaque() -> None:
    confirmation, _, _ = _confirmation_design(7)
    evaluator, commitment = _evaluator_design(7)
    repeated, repeated_commitment = _evaluator_design(7)
    other, other_commitment = _evaluator_design(8)
    evaluator_indices = {
        workload["generator_index"]
        for round_ in evaluator["factorial_rounds"]
        for workload in round_["workloads"]
    }
    confirmation_indices = {workload.generator_index for workload in confirmation.values()}
    assert evaluator_indices.isdisjoint(confirmation_indices)
    assert min(evaluator_indices) > 10_000_000
    assert evaluator == repeated
    assert commitment == repeated_commitment
    assert evaluator != other
    assert commitment != other_commitment

    public = NoEvidenceControlFacade(
        _Pilot(), evaluator_commitment_sha256=commitment
    ).lab_status()
    rendered = str(public)
    assert commitment in rendered
    assert "generator_index" not in rendered
    assert "realization" not in rendered


def test_condition_specific_mcp_surfaces() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    pilot = _Pilot()
    evidence = _Evidence()
    evidence_tools = {
        item.name
        for item in asyncio.run(
            build_mcp_server(InterleavedCampaignFacade(pilot, evidence)).list_tools()
        )
    }
    control_tools = {
        item.name
        for item in asyncio.run(
            build_mcp_server(NoEvidenceControlFacade(pilot)).list_tools()
        )
    }
    assert {"advance_claim", "get_claim_state"} <= evidence_tools
    assert "advance_claim" not in control_tools
    assert "get_claim_state" not in control_tools
    assert evidence_tools - {"advance_claim", "get_claim_state"} == control_tools


def test_matched_runner_changes_condition_not_model_or_simulator_budget(
    tmp_path: Path,
) -> None:
    common = {
        "codex": tmp_path / "codex" / "bin" / "codex",
        "python": tmp_path / "python" / "bin" / "python",
        "project_root": tmp_path / "project",
        "runtime_root": tmp_path / "runtime",
        "confirmation_seed": 4,
    }
    evidence = build_codex_command(
        condition="evidencetree",
        workspace=tmp_path / "et-workspace",
        campaign_root=tmp_path / "et-campaign",
        trace=tmp_path / "et-campaign" / "trace.jsonl",
        final_message=tmp_path / "et-message.txt",
        **common,
    )
    control = build_codex_command(
        condition="no_evidencetree",
        workspace=tmp_path / "control-workspace",
        campaign_root=tmp_path / "control-campaign",
        trace=tmp_path / "control-campaign" / "trace.jsonl",
        final_message=tmp_path / "control-message.txt",
        **common,
    )
    assert EXPERIMENT_BUDGET == 10
    assert POLICY_EVALUATION_BUDGET == 20
    for command in (evidence, control):
        joined = " ".join(command)
        assert '"--max-experiments","10"' in joined
        assert '"--max-policy-evaluations","20"' in joined
        assert "gpt-5.6-terra" in command
    assert "LLMSERVINGSIM_INTERLEAVED_ET_DONE" in scientist_prompt("evidencetree")
    assert "LLMSERVINGSIM_INTERLEAVED_CONTROL_DONE" in scientist_prompt("no_evidencetree")


def test_audit_gate_requires_feedback_then_new_experiment_then_science_action() -> None:
    valid = [
        {"action": "run_experiment"},
        {"action": "register_serving_claim"},
        {"action": "advance_claim"},
        {"action": "advance_claim"},
        {"action": "run_experiment"},
        {"action": "register_serving_claim"},
    ]
    too_early = [
        {"action": "run_experiment"},
        {"action": "register_serving_claim"},
        {"action": "advance_claim"},
        {"action": "run_experiment"},
        {"action": "advance_claim"},
        {"action": "register_serving_claim"},
    ]
    assert _interleaving_is_valid(valid) is True
    assert _interleaving_is_valid(too_early) is False


def test_episode_audit_requires_each_public_run_to_be_a_matched_cache_pair() -> None:
    assert _uses_one_matched_cache_pair(
        {
            "params": {
                "policy_ids": [
                    "cache_off_batch_conservative",
                    "cache_on_batch_conservative",
                ]
            }
        }
    )
    assert not _uses_one_matched_cache_pair(
        {"params": {"policy_ids": ["cache_on_batch_conservative"]}}
    )
    assert not _uses_one_matched_cache_pair(
        {
            "params": {
                "policy_ids": [
                    "cache_off_batch_conservative",
                    "cache_on_batch_aggressive",
                ]
            }
        }
    )
