from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.causalgame.adapter import (
    PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME,
    SUPPORTED_SCENARIOS,
    UPSTREAM_ACTION_SPACE_SHA256,
    UPSTREAM_COMMIT,
    UPSTREAM_REPOSITORY,
    UPSTREAM_SUBMIT_METHOD_SHA256,
    CausalGameEvaluation,
    CausalGameInvestigatorSurface,
    CausalGameStage2Provider,
    CausalGameSubmissionFreezer,
    FrozenCausalGameSubmission,
    make_survival_claim,
    provider_evaluation_seed_commitment,
    verify_causalgame_sidecar,
)
from evidence_tree import AlphaSpendingFWER, EvidenceTree
from evidence_tree.models import VerificationState
from evidence_tree.provider import ResourceBinding

SCENARIO_SHA256 = "1" * 64
ACTION_CONFIG_SHA256 = "2" * 64


class StubExploration:
    def get_status(self) -> dict[str, int]:
        return {"drones_remaining": 200}

    def get_history(self) -> list[dict[str, Any]]:
        return []

    def get_action_space(self) -> dict[str, Any]:
        return {"numerical": {"engine_def": {"min": 0, "max": 50}}}

    def deploy_drone(
        self,
        design: dict[str, int],
        count: int = 1,
        equipment: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return {"design": design, "count": count, "equipment": equipment}


class StubBackend:
    def __init__(self, outcomes: tuple[int, ...]) -> None:
        self.outcomes = outcomes
        self.evaluation_seed_commitment = provider_evaluation_seed_commitment(17)
        self.evaluation_seed_mode = "fixed_reference"
        self.reservation: ResourceBinding | None = None
        self.evaluate_calls = 0

    def reserve(self, binding: ResourceBinding) -> None:
        if self.reservation is not None and self.reservation != binding:
            raise RuntimeError("resource already reserved")
        self.reservation = binding

    def evaluate(
        self,
        binding: ResourceBinding,
        submission: FrozenCausalGameSubmission,
    ) -> CausalGameEvaluation:
        if binding != self.reservation:
            raise ValueError("unknown binding")
        self.evaluate_calls += 1
        survived = sum(self.outcomes)
        return CausalGameEvaluation(
            submission_digest=submission.digest(),
            evaluation_seed=17,
            fleet_size=len(self.outcomes),
            survived=survived,
            survival_rate=survived / len(self.outcomes),
            final_score=0.25,
            victory=survived / len(self.outcomes) >= submission.victory_threshold,
            victory_threshold=submission.victory_threshold,
            outcomes=self.outcomes,
            upstream_commit=UPSTREAM_COMMIT,
            upstream_action_space_sha256=UPSTREAM_ACTION_SPACE_SHA256,
            upstream_submit_method_sha256=UPSTREAM_SUBMIT_METHOD_SHA256,
        )


def _freezer(tmp_path: Path, *, fleet_size: int = 8) -> CausalGameSubmissionFreezer:
    return CausalGameSubmissionFreezer(
        tmp_path / "submission",
        scenario="antenna_trap",
        victory_threshold=0.75,
        stage2_fleet_size=fleet_size,
        scenario_config_sha256=SCENARIO_SHA256,
        action_space_config_sha256=ACTION_CONFIG_SHA256,
    )


def _submission(tmp_path: Path, *, fleet_size: int = 8) -> FrozenCausalGameSubmission:
    return _freezer(tmp_path, fleet_size=fleet_size).freeze(
        design={
            "engine_def": 20,
            "cockpit_def": 20,
            "wing_def": 15,
            "body_def": 15,
            "antenna_def": 10,
            "camera_def": 5,
            "gun_def": 5,
        },
        equipment={},
        predicted_survival_rate=0.56,
    )


def _finish_run(
    tmp_path: Path,
    *,
    outcomes: tuple[int, ...],
    alpha: float = 0.1,
) -> tuple[Path, Path, StubBackend, str]:
    submission = _submission(tmp_path, fleet_size=len(outcomes))
    backend = StubBackend(outcomes)
    receipt_dir = tmp_path / "receipts"
    provider = CausalGameStage2Provider(
        submission=submission,
        backend=backend,
        receipt_dir=receipt_dir,
        inference_mode="integration_diagnostic",
    )
    assert provider.provider_evaluation_seed_commitment == (
        provider_evaluation_seed_commitment(17)
    )
    tree = EvidenceTree.create(
        tmp_path / "runs",
        providers=[provider],
        run_id="causalgame-test",
        procedure=AlphaSpendingFWER(alpha),
    )
    verification_id = "antenna-trap-stage2"
    request = tree.request_verification(
        make_survival_claim(submission),
        resource_id=provider.resource_id,
        verification_id=verification_id,
    )
    assert request.ok
    assert backend.evaluate_calls == 0
    tree.activate(verification_id)
    assert backend.evaluate_calls == 0
    tree.collect(verification_id)
    tree.finish({"test": True})
    return tree.run_dir, receipt_dir, backend, verification_id


def test_investigator_surface_omits_submit_and_freezes_once(tmp_path: Path) -> None:
    freezer = _freezer(tmp_path)
    surface = CausalGameInvestigatorSurface(exploration=StubExploration(), freezer=freezer)

    assert "submit_final_design" not in surface.tool_names
    assert not hasattr(surface, "submit_final_design")
    frozen = surface.freeze_final_submission(
        design={"engine_def": 20}, predicted_survival_rate=0.4
    )
    assert frozen.upstream_repository == UPSTREAM_REPOSITORY
    assert (
        surface.freeze_final_submission(
            design={"engine_def": 20}, predicted_survival_rate=0.4
        )
        == frozen
    )
    with pytest.raises(RuntimeError, match="different Stage-2 submission"):
        surface.freeze_final_submission(
            design={"engine_def": 21}, predicted_survival_rate=0.4
        )


def test_scientific_claim_identity_binds_frozen_submission(tmp_path: Path) -> None:
    first = _submission(tmp_path / "first")
    second = FrozenCausalGameSubmission.create(
        scenario=first.scenario,
        design={**dict(first.design), "antenna_def": 0},
        equipment=dict(first.equipment),
        predicted_survival_rate=0.8,
        victory_threshold=first.victory_threshold,
        stage2_fleet_size=first.stage2_fleet_size,
        scenario_config_sha256=first.scenario_config_sha256,
        action_space_config_sha256=first.action_space_config_sha256,
    )

    first_claim = make_survival_claim(first)
    second_claim = make_survival_claim(second)
    assert first.digest() in first_claim.statement
    assert first_claim.scientific_digest() != second_claim.scientific_digest()


def test_provider_plan_names_seed_commitment_domain_and_keeps_legacy_alias(
    tmp_path: Path,
) -> None:
    submission = _submission(tmp_path)
    backend = StubBackend((0,) * 8)
    provider = CausalGameStage2Provider(
        submission=submission,
        backend=backend,
        receipt_dir=tmp_path / "receipts",
        inference_mode="integration_diagnostic",
    )

    plan = provider.prepare(make_survival_claim(submission))
    allocation = plan.protocol.experimental_allocation
    assert allocation["provider_evaluation_seed_commitment"] == (
        provider_evaluation_seed_commitment(17)
    )
    assert allocation["provider_evaluation_seed_commitment_scheme"] == (
        PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME
    )
    assert (
        allocation["evaluation_seed_commitment"]
        == allocation["provider_evaluation_seed_commitment"]
    )
    assert allocation["legacy_evaluation_seed_commitment_alias_of"] == (
        "provider_evaluation_seed_commitment"
    )


def test_provider_rejects_conflicting_explicit_and_legacy_seed_commitments(
    tmp_path: Path,
) -> None:
    submission = _submission(tmp_path)
    backend = StubBackend((0,) * 8)
    backend.provider_evaluation_seed_commitment = "4" * 64

    with pytest.raises(ValueError, match="commitments differ"):
        CausalGameStage2Provider(
            submission=submission,
            backend=backend,
            receipt_dir=tmp_path / "receipts",
            inference_mode="integration_diagnostic",
        )


def test_adapter_v3_accepts_pinned_suite_and_rejects_unknown_scenarios() -> None:
    for scenario in SUPPORTED_SCENARIOS:
        submission = FrozenCausalGameSubmission.create(
            scenario=scenario,
            design={"engine_def": 20},
            equipment={},
            predicted_survival_rate=0.5,
            victory_threshold=0.55,
            stage2_fleet_size=1000,
            scenario_config_sha256=SCENARIO_SHA256,
            action_space_config_sha256=ACTION_CONFIG_SHA256,
        )
        assert submission.scenario == scenario

    with pytest.raises(ValueError, match="outside the pinned 14-scenario"):
        FrozenCausalGameSubmission.create(
            scenario="not_a_causalgame_scenario",
            design={"engine_def": 20},
            equipment={},
            predicted_survival_rate=0.5,
            victory_threshold=0.55,
            stage2_fleet_size=1000,
            scenario_config_sha256=SCENARIO_SHA256,
            action_space_config_sha256=ACTION_CONFIG_SHA256,
        )


def test_gated_full_fleet_preserves_native_result_and_replays(tmp_path: Path) -> None:
    outcomes = (0, 1, 0, 0, 1, 0, 1, 0)
    run_dir, receipt_dir, backend, verification_id = _finish_run(
        tmp_path, outcomes=outcomes
    )

    assert backend.evaluate_calls == 1
    audit = verify_causalgame_sidecar(run_dir, receipt_dir, verification_id=verification_id)
    assert audit["sidecar_verified"] is True
    assert audit["collection_scope"] == "full_fleet"
    assert audit["full_fleet_ledger_verified"] is True
    assert audit["native_result"] == {
        "fleet_size": 8,
        "survived": 3,
        "survival_rate": 3 / 8,
        "final_score": 0.25,
        "victory": False,
        "victory_threshold": 0.75,
    }
    assert audit["evidence_tree_state"] == VerificationState.INCONCLUSIVE.value
    assert audit["native_score_is_separate"] is True


def test_resource_reuse_is_rejected_before_second_evaluation(tmp_path: Path) -> None:
    submission = _submission(tmp_path)
    backend = StubBackend((0,) * 8)
    provider = CausalGameStage2Provider(
        submission=submission,
        backend=backend,
        receipt_dir=tmp_path / "receipts",
        inference_mode="integration_diagnostic",
    )
    tree = EvidenceTree.create(tmp_path / "runs", providers=[provider], run_id="reuse")
    claim = make_survival_claim(submission)
    first = tree.request_verification(
        claim, resource_id=provider.resource_id, verification_id="first"
    )
    second = tree.request_verification(
        claim, resource_id=provider.resource_id, verification_id="second"
    )

    assert first.ok
    assert not second.ok
    assert backend.evaluate_calls == 0
    tree.cancel("first")
    tree.finish()


def test_strict_inference_rejects_a_fixed_reference_seed(tmp_path: Path) -> None:
    submission = _submission(tmp_path)
    backend = StubBackend((0,) * 8)

    with pytest.raises(ValueError, match="provider-randomized uint64"):
        CausalGameStage2Provider(
            submission=submission,
            backend=backend,
            receipt_dir=tmp_path / "receipts",
            inference_mode="strict_inference",
        )


def test_receipt_tamper_is_rejected(tmp_path: Path) -> None:
    run_dir, receipt_dir, _, verification_id = _finish_run(
        tmp_path, outcomes=(0, 1, 0, 0, 1, 0, 1, 0)
    )
    path = receipt_dir / "stage2-evaluation-receipt.json"
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["receipt"]["evaluation"]["survived"] = 4
    path.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(ValueError):
        verify_causalgame_sidecar(run_dir, receipt_dir, verification_id=verification_id)


def test_early_supported_prefix_requires_explicit_partial_audit(tmp_path: Path) -> None:
    outcomes = (1,) * 32
    run_dir, receipt_dir, _, verification_id = _finish_run(
        tmp_path, outcomes=outcomes, alpha=0.5
    )

    with pytest.raises(ValueError, match="only a prefix"):
        verify_causalgame_sidecar(run_dir, receipt_dir, verification_id=verification_id)
    audit = verify_causalgame_sidecar(
        run_dir,
        receipt_dir,
        verification_id=verification_id,
        allow_partial_collection=True,
    )
    assert audit["collection_scope"] == "bounded_partial"
    assert audit["full_fleet_ledger_verified"] is False
    assert audit["ledger_observations"] < audit["native_fleet_size"]
