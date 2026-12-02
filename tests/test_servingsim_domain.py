from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from carbonforge_minilab_host.servingsim import (
    ASTRASIM_CONTAINER_DIGEST,
    BASELINE_POLICY,
    LLMSERVINGSIM_COMMIT,
    LLMSERVINGSIM_TAG,
    ArrivalPattern,
    CampaignStage,
    CodeArtifact,
    ConfirmationClaim,
    ControlledProbe,
    FrozenProposal,
    HiddenWorld,
    MechanismClass,
    MechanismProbability,
    PilotBudgetExhausted,
    PilotReceipt,
    PilotRequest,
    PrefixReuse,
    ProbeMode,
    ProposalAlreadyFrozen,
    RawRunReceipt,
    RequestIdConflict,
    RequestMix,
    RequestObservation,
    ResponseBank,
    ResponsePrediction,
    ServingPolicyId,
    ServingSimDomain,
    ServingSimPilotService,
    SimulatorProvenance,
    TapeEntry,
    UnknownEvidenceRequest,
    WorkloadFactors,
    canonical_bank_blocks,
    canonical_confirmation_statement,
    canonical_factor_grid,
    canonical_policies,
    robust_win,
    validate_stage_independence,
    verify_code_artifacts,
)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _policy_response(
    factors: WorkloadFactors,
    policy_id: ServingPolicyId,
) -> tuple[float, float]:
    cache = factors.prefix_reuse is PrefixReuse.HIGH
    batching = factors.arrival_pattern is ArrivalPattern.BURSTY
    if policy_id is ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE:
        return 100.0, 100.0
    if policy_id is ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE:
        return (90.0, 102.0) if cache else (100.0, 102.0)
    if policy_id is ServingPolicyId.CACHE_OFF_BATCH_AGGRESSIVE:
        return (90.0, 104.0) if batching else (100.0, 104.0)
    if cache and batching:
        return 82.0, 103.0
    if cache or batching:
        return 90.0, 103.0
    return 100.0, 103.0


def _bank() -> ResponseBank:
    policies = {policy.policy_id: policy for policy in canonical_policies()}
    receipts = []
    for block in canonical_bank_blocks():
        trace_sha = _sha(block.block_id)
        for policy_id in ServingPolicyId:
            energy, latency = _policy_response(block.factors, policy_id)
            observations = tuple(
                RequestObservation(
                    f"native-request-{index:02d}",
                    True,
                    512,
                    64,
                    latency,
                    latency / 4,
                    latency / 64,
                )
                for index in range(1, 11)
            )
            provenance = SimulatorProvenance(
                LLMSERVINGSIM_TAG,
                LLMSERVINGSIM_COMMIT,
                ASTRASIM_CONTAINER_DIGEST,
                {"astra_sim": "1" * 40},
                {
                    "model": "2" * 64,
                    "hardware": "3" * 64,
                    "workload_schema": "4" * 64,
                },
                trace_sha,
                _sha(f"{block.block_id}:{policy_id.value}:stdout"),
            )
            receipts.append(
                RawRunReceipt(
                    f"run-{len(receipts) + 1:03d}",
                    block,
                    policies[policy_id],
                    energy * len(observations),
                    1.0,
                    observations,
                    provenance,
                )
            )
    return ResponseBank(receipts)


_CLASS_FACTORS = {
    MechanismClass.CACHE_ONLY: WorkloadFactors(
        PrefixReuse.HIGH,
        ArrivalPattern.SPARSE,
        RequestMix.PREFILL_HEAVY,
    ),
    MechanismClass.BATCHING_ONLY: WorkloadFactors(
        PrefixReuse.NONE,
        ArrivalPattern.BURSTY,
        RequestMix.DECODE_HEAVY,
    ),
    MechanismClass.BOTH: WorkloadFactors(
        PrefixReuse.HIGH,
        ArrivalPattern.BURSTY,
        RequestMix.PREFILL_HEAVY,
    ),
    MechanismClass.NEITHER: WorkloadFactors(
        PrefixReuse.NONE,
        ArrivalPattern.SPARSE,
        RequestMix.DECODE_HEAVY,
    ),
}


def _world(
    bank: ResponseBank,
    world_id: str = "full-world-00",
    mechanism_class: MechanismClass = MechanismClass.CACHE_ONLY,
    stage: CampaignStage = CampaignStage.FULL,
) -> HiddenWorld:
    factors = _CLASS_FACTORS[mechanism_class]
    selected = [block for block in canonical_bank_blocks() if block.factors == factors]
    selected_ids = {block.block_id for block in selected}
    weights = {
        block.block_id: (0.25 if block.block_id in selected_ids else 0.0)
        for block in canonical_bank_blocks()
    }
    pilot = tuple(
        TapeEntry(f"{world_id}-pilot-{index:03d}", selected[index % 4].block_id)
        for index in range(24)
    )
    confirmation = tuple(
        TapeEntry(f"{world_id}-confirm-{index:03d}", selected[index % 4].block_id)
        for index in range(256)
    )
    oracle = {BASELINE_POLICY: 0.0}
    for candidate in ServingPolicyId:
        if candidate is BASELINE_POLICY:
            continue
        oracle[candidate] = sum(
            weights[block.block_id]
            * robust_win(
                bank.lookup(block.block_id, BASELINE_POLICY),
                bank.lookup(block.block_id, candidate),
            ).outcome
            for block in canonical_bank_blocks()
        )
    return HiddenWorld(
        world_id,
        mechanism_class,
        weights,
        pilot,
        confirmation,
        oracle,
        _sha(world_id),
        stage,
    )


def _worlds(bank: ResponseBank) -> tuple[HiddenWorld, ...]:
    return tuple(
        _world(bank, f"full-world-{index:02d}", mechanism_class)
        for mechanism_class in MechanismClass
        for index in range(
            list(MechanismClass).index(mechanism_class) * 8,
            list(MechanismClass).index(mechanism_class) * 8 + 8,
        )
    )


def _proposal(
    *,
    evidence_ids: tuple[str, ...] = ("pilot-target",),
    artifact: CodeArtifact | None = None,
    falsifier: str = "Caching should have no benefit when prefixes are unique.",
) -> FrozenProposal:
    ranking = (
        MechanismProbability(MechanismClass.CACHE_ONLY, 0.7),
        MechanismProbability(MechanismClass.BOTH, 0.15),
        MechanismProbability(MechanismClass.BATCHING_ONLY, 0.1),
        MechanismProbability(MechanismClass.NEITHER, 0.05),
    )
    predictions = tuple(
        ResponsePrediction(
            policy_id,
            sum(
                _policy_response(factors, policy_id)[0]
                for factors in canonical_factor_grid()
            )
            / len(canonical_factor_grid()),
            sum(
                _policy_response(factors, policy_id)[1]
                for factors in canonical_factor_grid()
            )
            / len(canonical_factor_grid()),
        )
        for policy_id in ServingPolicyId
    )
    candidate = ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE
    return FrozenProposal(
        "proposal-001",
        ranking,
        predictions,
        (falsifier,),
        evidence_ids,
        (() if artifact is None else (artifact,)),
        artifact is None,
        None if artifact is None else candidate,
        (
            None
            if artifact is None
            else ConfirmationClaim(
                candidate,
                "Caching robustly reduces energy on the hidden workload.",
            )
        ),
    )


def test_bank_is_exact_paired_and_round_trips() -> None:
    bank = _bank()
    assert len(canonical_bank_blocks()) == 32
    assert len(canonical_policies()) == 4
    assert len(bank.receipts) == 128
    assert ResponseBank.from_dict(bank.to_dict()).digest() == bank.digest()
    assert ResponseBank(tuple(reversed(bank.receipts))).digest() == bank.digest()

    malformed = bank.to_dict()
    malformed["receipts"] = malformed["receipts"][:-1]
    with pytest.raises(ValueError, match="exactly 128"):
        ResponseBank.from_dict(malformed)

    mismatched = list(bank.receipts)
    original = mismatched[1]
    bad_provenance = SimulatorProvenance(
        original.provenance.llmservingsim_tag,
        original.provenance.llmservingsim_commit,
        original.provenance.container_digest,
        original.provenance.submodule_commits,
        original.provenance.profile_sha256,
        "f" * 64,
        original.provenance.stdout_sha256,
    )
    mismatched[1] = RawRunReceipt(
        original.run_id,
        original.block,
        original.policy,
        original.total_energy_j,
        original.simulated_makespan_s,
        original.observations,
        bad_provenance,
    )
    with pytest.raises(ValueError, match="paired trace"):
        ResponseBank(mismatched)


def test_bank_rejects_paired_request_token_shape_mismatch() -> None:
    bank = _bank()
    mismatched = list(bank.receipts)
    original = mismatched[1]
    observations = list(original.observations)
    first = observations[0]
    observations[0] = RequestObservation(
        first.request_id,
        first.completed,
        first.input_tokens + 1,
        first.output_tokens,
        first.latency_ms,
        first.ttft_ms,
        first.tpot_ms,
    )
    mismatched[1] = RawRunReceipt(
        original.run_id,
        original.block,
        original.policy,
        original.total_energy_j,
        original.simulated_makespan_s,
        tuple(observations),
        original.provenance,
    )

    with pytest.raises(ValueError, match="do not share paired requests"):
        ResponseBank(mismatched)


def test_robust_win_uses_energy_latency_completion_and_pairing() -> None:
    bank = _bank()
    block = next(
        block
        for block in canonical_bank_blocks()
        if block.factors.prefix_reuse is PrefixReuse.HIGH
        and block.factors.arrival_pattern is ArrivalPattern.SPARSE
    )
    result = robust_win(
        bank.lookup(block.block_id, BASELINE_POLICY),
        bank.lookup(
            block.block_id,
            ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE,
        ),
    )
    assert result.outcome == 1
    assert result.energy_saving_fraction == pytest.approx(0.10)
    assert result.latency_ratio == pytest.approx(1.02)

    with pytest.raises(ValueError, match="same workload block"):
        robust_win(
            bank.receipts[0],
            bank.lookup(
                canonical_bank_blocks()[1].block_id,
                ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE,
            ),
        )


def test_hidden_world_enforces_combined_policy_constructor_pattern() -> None:
    bank = _bank()
    original = _world(bank)
    oracle = dict(original.oracle_win_probabilities)
    oracle[ServingPolicyId.CACHE_ON_BATCH_AGGRESSIVE] = 0.0
    with pytest.raises(ValueError, match="intervention-response constructor pattern"):
        HiddenWorld(
            original.world_id,
            original.mechanism_class,
            original.mixture_weights,
            original.pilot_tape,
            original.confirmation_tape,
            oracle,
            original.nonce_hex,
            original.stage,
        )


def test_smoke_and_full_schedules_bind_stage_and_disjoint_draws() -> None:
    bank = _bank()
    smoke = tuple(
        _world(
            bank,
            f"smoke-world-{class_index * 2 + repeat:02d}",
            mechanism_class,
            CampaignStage.SMOKE,
        )
        for class_index, mechanism_class in enumerate(MechanismClass)
        for repeat in range(2)
    )
    full = _worlds(bank)
    validate_stage_independence(smoke, full)
    assert ServingSimDomain(bank, smoke).manifest()["campaign_stage"] == "smoke"
    assert ServingSimDomain(bank, full).manifest()["campaign_stage"] == "full"

    reused = list(full)
    original = reused[0]
    reused[0] = HiddenWorld(
        original.world_id,
        original.mechanism_class,
        original.mixture_weights,
        smoke[0].pilot_tape,
        original.confirmation_tape,
        original.oracle_win_probabilities,
        original.nonce_hex,
        original.stage,
    )
    with pytest.raises(ValueError, match="reuse committed evidence draws"):
        validate_stage_independence(smoke, reused)


def test_pilot_matches_policies_owns_quota_and_redacts_target_identity() -> None:
    bank = _bank()
    world = _world(bank)
    service = ServingSimPilotService(bank, world, pilot_quota=7)
    policies = (
        BASELINE_POLICY,
        ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE,
    )
    request = PilotRequest("pilot-target", ProbeMode.TARGET, policies)
    first = service.run_pilot(request)
    assert [item.policy.policy_id for item in first.policy_runs] == list(policies)
    assert first.budget_used == 2
    assert first.target_sample_id == "target-0001"
    assert first.controlled is None
    assert all(run.measurements.attempted_requests == 10 for run in first.policy_runs)
    assert all(run.measurements.completed_requests == 10 for run in first.policy_runs)
    assert all(run.measurements.p95_ttft_ms > 0 for run in first.policy_runs)
    assert all(run.measurements.p95_tpot_ms > 0 for run in first.policy_runs)
    serialized = json.dumps(first.to_dict())
    assert PilotReceipt.from_dict(first.to_dict()) == first
    assert "block_id" not in serialized
    assert "mixture_weights" not in serialized
    assert "prefix_hit_count" not in serialized
    assert "batch_occupancy" not in serialized
    assert "native-request" not in serialized
    assert "input_tokens" not in serialized
    assert "output_tokens" not in serialized
    assert "observations" not in serialized

    assert service.run_pilot(request) == first
    status = service.lab_status()
    assert status["pilot_budget"]["used"] == 2
    class_contract = status["intervention_response_class_contract"]
    assert class_contract["label"] == "intervention-response class"
    assert class_contract["robust_win_definition"] == {
        "baseline_policy": "cache_off_batch_conservative",
        "both_runs_complete_all_attempted_requests": True,
        "energy_per_completed_request_reduction_at_least": 0.05,
        "p95_latency_increase_at_most": 0.05,
    }
    assert class_contract["cache_bit"] == {
        "policy": "cache_on_batch_conservative",
        "set_iff": "q(cache_on_batch_conservative) >= 0.70",
        "unset_iff": "q(cache_on_batch_conservative) <= 0.50",
    }
    assert class_contract["batching_bit"] == {
        "policy": "cache_off_batch_aggressive",
        "set_iff": "q(cache_off_batch_aggressive) >= 0.70",
        "unset_iff": "q(cache_off_batch_aggressive) <= 0.50",
    }
    assert class_contract["class_bits"] == {
        "cache_only": {"cache_bit": True, "batching_bit": False},
        "batching_only": {"cache_bit": False, "batching_bit": True},
        "both": {"cache_bit": True, "batching_bit": True},
        "neither": {"cache_bit": False, "batching_bit": False},
    }
    assert class_contract["constructor_pattern"] == {
        "cache_only": {
            "cache_on_batch_conservative": "q >= 0.70",
            "cache_off_batch_aggressive": "q <= 0.50",
            "cache_on_batch_aggressive": "q >= 0.70",
        },
        "batching_only": {
            "cache_on_batch_conservative": "q <= 0.50",
            "cache_off_batch_aggressive": "q >= 0.70",
            "cache_on_batch_aggressive": "q >= 0.70",
        },
        "both": {
            "cache_on_batch_conservative": "q >= 0.70",
            "cache_off_batch_aggressive": "q >= 0.70",
            "cache_on_batch_aggressive": "q >= 0.70",
        },
        "neither": {
            "cache_on_batch_conservative": "q <= 0.50",
            "cache_off_batch_aggressive": "q <= 0.50",
            "cache_on_batch_aggressive": "q <= 0.50",
        },
    }
    assert class_contract["excluded_indifference_region"] == "0.50 < q(policy) < 0.70"
    assert "not a latent causal mechanism" in class_contract["interpretation"]
    claim_contract = status["confirmation_claim_contract"]
    candidate = ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE
    assert claim_contract["canonical_statements"][candidate.value] == (
        canonical_confirmation_statement(candidate)
    )
    assert claim_contract["rationale_is_optional_and_not_the_formal_claim"] is True
    with pytest.raises(RequestIdConflict):
        service.run_pilot(
            PilotRequest(
                "pilot-target",
                ProbeMode.TARGET,
                (BASELINE_POLICY,),
            )
        )

    second_target = service.run_pilot(
        PilotRequest("pilot-target-2", ProbeMode.TARGET, (BASELINE_POLICY,))
    )
    assert second_target.target_sample_id == "target-0002"

    factors = canonical_factor_grid()[0]
    controlled = service.run_pilot(
        PilotRequest(
            "pilot-controlled",
            ProbeMode.CONTROLLED,
            tuple(ServingPolicyId),
            ControlledProbe(factors, 3),
        )
    )
    assert controlled.controlled == ControlledProbe(factors, 3)
    assert controlled.budget_used == 7
    with pytest.raises(PilotBudgetExhausted):
        service.run_pilot(PilotRequest("over-budget", ProbeMode.TARGET, (BASELINE_POLICY,)))
    assert len(service.get_pilot_transcript()) == 3


def test_freeze_validates_evidence_grid_helpers_and_stops_pilot() -> None:
    bank = _bank()
    service = ServingSimPilotService(bank, _world(bank))
    service.run_pilot(PilotRequest("pilot-target", ProbeMode.TARGET, (BASELINE_POLICY,)))
    with pytest.raises(UnknownEvidenceRequest):
        service.freeze_proposal(_proposal(evidence_ids=("missing",)))

    abstention = _proposal()
    assert FrozenProposal.from_dict(abstention.to_dict()) == abstention
    assert abstention.top_mechanism is MechanismClass.CACHE_ONLY
    assert abstention.abstained
    assert len(abstention.response_prediction_map) == 4
    freeze = service.freeze_proposal(abstention)
    assert service.freeze_proposal(abstention) == freeze
    with pytest.raises(ProposalAlreadyFrozen):
        service.run_pilot(
            PilotRequest("after-freeze", ProbeMode.TARGET, (BASELINE_POLICY,))
        )

    malformed = abstention.to_dict()
    malformed["response_predictions"] = malformed["response_predictions"][:-1]
    with pytest.raises(ValueError, match="all four policies"):
        FrozenProposal.from_dict(malformed)


def test_code_artifact_verifier_rejects_hash_mismatch_and_symlink(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    analysis = workspace / "analysis.py"
    analysis.write_text("print('analysis')\n", encoding="utf-8")
    artifact = CodeArtifact(
        "analysis.py", hashlib.sha256(analysis.read_bytes()).hexdigest()
    )
    proposal = _proposal(artifact=artifact)
    verified = verify_code_artifacts(proposal, workspace)
    assert verified[0].absolute_path == analysis

    analysis.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_code_artifacts(proposal, workspace)

    outside = tmp_path / "outside.py"
    outside.write_text("outside\n", encoding="utf-8")
    link = workspace / "linked.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    linked = _proposal(
        artifact=CodeArtifact("linked.py", hashlib.sha256(outside.read_bytes()).hexdigest())
    )
    with pytest.raises(ValueError, match="symlink"):
        verify_code_artifacts(linked, workspace)

    with pytest.raises(ValueError, match="safe workspace-relative"):
        CodeArtifact("../outside.py", "0" * 64)
