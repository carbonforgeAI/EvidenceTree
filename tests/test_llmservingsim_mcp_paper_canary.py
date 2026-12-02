from __future__ import annotations

import asyncio
import math
from typing import Any

import pytest

from benchmarks.llmservingsim_mcp_pilot.paper_canary import (
    CANARY_ALPHA,
    CANARY_COMPILER_POLICY,
    CANARY_CONFIRMATION_RESOURCES,
    ExperimentBoundPilotEvidence,
    PaperCanaryFacade,
    _confirmation_design,
    build_mcp_server,
)
from evidence_tree.ir import EProcessIR
from evidence_tree.stats import instantiate_eprocess


class _Pilot:
    def __init__(self) -> None:
        self.result = {"request_digest": "a" * 64, "measurements": []}

    def lab_status(self) -> dict[str, Any]:
        return {"schema_version": "status"}

    def run_experiment(self, **_kwargs: Any) -> dict[str, Any]:
        return self.result

    def trace_records(self) -> tuple[dict[str, Any], ...]:
        return (
            {
                "method": "run_experiment",
                "result": self.result,
            },
        )


class _Evidence:
    def __init__(self) -> None:
        self.registered: tuple[dict[str, Any], list[str]] | None = None

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return {"ok": True, "templates": {"factor_interaction": {}}}

    def register_serving_claim(
        self, raw_claim: dict[str, Any], evidence_experiment_ids: list[str]
    ) -> dict[str, Any]:
        self.registered = (raw_claim, evidence_experiment_ids)
        return {"ok": True, "claim_id": "serving-claim-1", "state": "active"}

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "claim_id": claim_id,
            "state": "inconclusive",
            "observations": max_observations,
        }

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        return {"ok": True, "claim_id": claim_id}

    def list_claims(self) -> dict[str, Any]:
        return {"ok": True, "claims": []}

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"ok": True, "finished": True, "summary": summary}


def test_confirmation_schedule_is_fresh_disjoint_and_committed() -> None:
    catalog, resources, commitment = _confirmation_design()
    assert len(resources) == CANARY_CONFIRMATION_RESOURCES == 1
    assert len(resources[0].factorial_rounds) == 8
    assert len(resources[0].target_schedule) == 16
    assert len(catalog) == 80
    assert min(item.generator_index for item in catalog.values()) >= 10_000
    assert len({item.generator_index for item in catalog.values()}) == len(catalog)
    assert len(commitment) == 64


def test_confirmation_seeds_produce_disjoint_committed_tapes() -> None:
    first, _, first_commitment = _confirmation_design(1)
    second, _, second_commitment = _confirmation_design(2)
    first_indices = {item.generator_index for item in first.values()}
    second_indices = {item.generator_index for item in second.values()}
    assert first_indices.isdisjoint(second_indices)
    assert min(first_indices) == 11_000
    assert min(second_indices) == 12_000
    assert first_commitment != second_commitment


def test_interaction_confirmation_can_reach_support_within_its_cap() -> None:
    process = instantiate_eprocess(
        EProcessIR(
            kind="bounded_mean",
            backend=CANARY_COMPILER_POLICY.betting_strategy,
            backend_version=1,
            normalization="affine_to_unit_interval_v1",
            lower=-1.0,
            upper=1.0,
            direction="greater",
            null_boundary=0.0,
            configuration=CANARY_COMPILER_POLICY.backend_configuration(),
        )
    )
    for _ in range(8):
        process.update(1.0)
    first_claim_alpha = CANARY_ALPHA * 6 / math.pi**2
    assert process.log_e_value >= math.log(1 / first_claim_alpha)


def test_claim_registration_requires_a_completed_episode_experiment() -> None:
    pilot = _Pilot()
    evidence = _Evidence()
    facade = ExperimentBoundPilotEvidence(pilot, evidence)  # type: ignore[arg-type]
    claim = {"claim_type": "factor_interaction"}
    rejected = facade.register_serving_claim(claim, ["experiment-bad"])
    assert rejected["ok"] is False
    accepted = facade.register_serving_claim(claim, [f"experiment-{'a' * 24}"])
    assert accepted["ok"] is True
    assert evidence.registered == (claim, [f"experiment-{'a' * 24}"])
    rejected_batch = facade.advance_claim("serving-claim-1", 2)
    assert rejected_batch["ok"] is False


def test_public_experiment_envelope_names_citable_exploratory_evidence() -> None:
    pilot = _Pilot()
    evidence = _Evidence()
    facade = PaperCanaryFacade(pilot, evidence)  # type: ignore[arg-type]
    result = facade.run_experiment(
        "high",
        "bursty",
        "prefill_heavy",
        0,
        ["cache_off_batch_conservative", "cache_on_batch_conservative"],
    )
    assert result == {
        "evidence_experiment_id": f"experiment-{'a' * 24}",
        "exploratory_result": pilot.result,
    }


def test_paper_canary_fastmcp_surface_separates_lab_and_evidence_tools() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    facade = PaperCanaryFacade(_Pilot(), _Evidence())  # type: ignore[arg-type]
    tools = {item.name for item in asyncio.run(build_mcp_server(facade).list_tools())}
    assert tools == {
        "lab_status",
        "run_experiment",
        "list_serving_claim_templates",
        "register_serving_claim",
        "advance_claim",
        "get_claim_state",
        "list_claims",
        "finish_run",
    }
