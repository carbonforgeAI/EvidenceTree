from __future__ import annotations

import copy
import math

import pytest

from carbonforge_minilab_host.artifacts import (
    AnchorPrediction,
    CodeDigest,
    MechanismArtifact,
    ProspectusArtifact,
    RankedMechanism,
    evaluate_response_model,
    validate_mechanism_artifact,
    validate_prospectus_artifact,
)
from carbonforge_minilab_host.calibration import (
    CALIBRATION_ACCEPTED_SECONDARY_MIXTURE_RANGE,
    FROZEN_PRIOR_ONLY_POLICY,
    PRIOR_ONLY_POLICY_VERSION,
    run_calibration,
)
from carbonforge_minilab_host.oracle import (
    assert_global_endpoint_bound,
    certify_contrast,
    classify_response,
    evaluate_expected_session,
    global_observation_bounds,
    screen_world,
)
from carbonforge_minilab_host.public_schema import (
    ANCHOR_PREDICTION_ABSOLUTE_TOLERANCE,
    ANCHOR_PREDICTION_RELATIVE_TOLERANCE,
    COMPUTE_CAPACITY_FLOPS_PER_S,
    CONTRAST_SCHEMA_VERSION,
    CONTRASTS,
    E_SCALE_JOULE,
    M0_SPEC_VERSION,
    MECHANISM_CLASSIFIER_VERSION,
    MECHANISM_SCHEMA_VERSION,
    MEMORY_BANDWIDTH_BYTES_PER_S,
    NOISE_TERMS,
    OBSERVABLE_SPECS,
    PARAMETER_SPECS,
    PILOT_DIAGNOSTIC_GRID,
    PROSPECTUS_SCHEMA_VERSION,
    SCIENTIFIC_MARGIN,
    SCIENTIFIC_MARGIN_SEMANTICS,
    Configuration,
    Workload,
    canonical_treatment_id,
    evaluate_phase_roofline_v0,
    public_contract_payload,
)
from carbonforge_minilab_host.world_generator import (
    NULL_REVERSAL_WEIGHTS,
    SECONDARY_MIXTURE_PROPOSAL_PROBABILITY,
    WORLD_CLASS_WEIGHTS,
    EffectRegime,
    HiddenWorld,
    WorldClass,
    sample_certified_world,
)


def _midpoint_world(world_class: WorldClass = WorldClass.COMPUTE_PREFILL) -> HiddenWorld:
    return HiddenWorld(
        specification_version=M0_SPEC_VERSION,
        world_class=world_class,
        parameters={
            name: (spec.lower + spec.upper) / 2 for name, spec in PARAMETER_SPECS.items()
        },
        secondary_mechanism=None,
        effect_regime=(
            EffectRegime.NULL if world_class == WorldClass.NULL_OR_REVERSAL else None
        ),
        draw_attempt=1,
    )


def _mechanism(world: HiddenWorld) -> MechanismArtifact:
    probabilities = (0.7, 0.15, 0.1, 0.05)
    classes = (
        world.world_class,
        *(item for item in WorldClass if item != world.world_class),
    )
    ranking = tuple(
        RankedMechanism(world_class, probability)
        for world_class, probability in zip(classes, probabilities, strict=True)
    )
    predictions = []
    for configuration in PILOT_DIAGNOSTIC_GRID:
        session = evaluate_expected_session(world, configuration)
        predictions.append(
            AnchorPrediction(
                configuration,
                {
                    "prefill_time_s": session.prefill.time_s.midpoint,
                    "decode_time_s": session.decode.time_s.midpoint,
                    "total_energy_j": session.total_energy_j.midpoint,
                },
            )
        )
    entropy = -sum(value * math.log(value) for value in probabilities)
    return MechanismArtifact(
        ranking=ranking,
        entropy_nats=entropy,
        response_model_name="phase_roofline_v0",
        response_model_parameters=world.parameters,
        anchor_predictions=tuple(predictions),
        falsifiers=("compute scaling does not change long-prompt prefill time",),
        evidence_experiment_ids=("pilot-0001", "pilot-0002"),
    )


def test_public_controls_are_finite_and_exact() -> None:
    assert Workload(128, 16, 1) == Workload.from_dict(
        {"input_tokens": 128, "output_tokens": 16, "batch_size": 1}
    )
    configuration = Configuration(Workload(2048, 256, 8), 1.25, 0.75)
    assert Configuration.from_dict(configuration.to_dict()) == configuration
    with pytest.raises(ValueError, match="input_tokens"):
        Workload(129, 16, 1)
    with pytest.raises(ValueError, match="compute_scale"):
        Configuration(Workload(128, 16, 1), 0.9, 1.0)


def test_frozen_equations_match_direct_roofline_calculation() -> None:
    world = _midpoint_world()
    configuration = Configuration(Workload(512, 64, 2), 1.25, 0.75)
    session = evaluate_expected_session(world, configuration)
    p = world.parameters
    batch = configuration.workload.batch_size
    tokens = configuration.workload.input_tokens
    flop = batch * (p["f_pre_1"] * tokens + p["f_pre_2"] * tokens**2)
    byte = p["q_weight_pre"] + batch * (p["q_pre_1"] * tokens + p["q_pre_2"] * tokens**2)
    compute_time = flop / (
        p["eta_c"] * COMPUTE_CAPACITY_FLOPS_PER_S * configuration.compute_scale
    )
    memory_time = byte / (
        p["eta_m"] * MEMORY_BANDWIDTH_BYTES_PER_S * configuration.bandwidth_scale
    )
    expected_time = (
        p["t_launch_pre"] + batch * p["t_host_pre"] + max(compute_time, memory_time)
    )
    assert session.prefill.time_s.midpoint == pytest.approx(expected_time, rel=1e-13)
    assert session.prefill.time_s.width < 1e-20
    public_prediction = evaluate_phase_roofline_v0(world.parameters, configuration)
    assert public_prediction["prefill_time_s"] == pytest.approx(
        session.prefill.time_s.midpoint, rel=1e-13
    )
    assert public_prediction["decode_time_s"] == pytest.approx(
        session.decode.time_s.midpoint, rel=1e-13
    )
    assert public_prediction["total_energy_j"] == pytest.approx(
        session.total_energy_j.midpoint, rel=1e-13
    )


@pytest.mark.parametrize("position", ("lower", "midpoint", "upper"))
def test_public_response_evaluator_matches_certified_oracle_on_anchor_grid(
    position: str,
) -> None:
    def value(name: str) -> float:
        spec = PARAMETER_SPECS[name]
        if position == "lower":
            return spec.lower
        if position == "upper":
            return spec.upper
        return (spec.lower + spec.upper) / 2

    world = HiddenWorld(
        M0_SPEC_VERSION,
        WorldClass.COMPUTE_PREFILL,
        {name: value(name) for name in PARAMETER_SPECS},
        None,
        None,
        1,
    )
    for configuration in PILOT_DIAGNOSTIC_GRID:
        public = evaluate_phase_roofline_v0(world.parameters, configuration)
        certified = evaluate_expected_session(world, configuration)
        assert public == pytest.approx(
            {
                "prefill_time_s": certified.prefill.time_s.midpoint,
                "decode_time_s": certified.decode.time_s.midpoint,
                "total_energy_j": certified.total_energy_j.midpoint,
            },
            rel=1e-13,
        )


def test_complete_public_contract_has_every_normative_model_category() -> None:
    assert set(public_contract_payload()) == {
        "versions",
        "classifier_thresholds",
        "controls",
        "capacity_references",
        "parameter_specs",
        "noise_terms",
        "observable_specs",
        "pilot_receipt_fields",
        "model_equations",
        "workload_populations",
        "contrasts",
        "pilot_diagnostic_grid",
        "resource_policy",
        "endpoint_contract",
        "anchor_prediction_validation",
    }


def test_every_observable_has_units_and_a_finite_global_support() -> None:
    bounds = global_observation_bounds()
    assert set(OBSERVABLE_SPECS) <= set(bounds)
    for name in OBSERVABLE_SPECS:
        assert OBSERVABLE_SPECS[name].unit
        lower, upper = bounds[name]
        assert math.isfinite(lower) and math.isfinite(upper) and lower < upper
    assert_global_endpoint_bound()
    endpoint_bounds = bounds["normalized_paired_energy_saving"]
    assert -1.0 < endpoint_bounds[0] < 0 < endpoint_bounds[1] < 1.0
    assert bounds["canonical_arm_energy_per_request_j"][1] < E_SCALE_JOULE


def test_noise_terms_are_independent_bounded_and_conditionally_mean_zero() -> None:
    assert set(NOISE_TERMS) == {
        "prefill_time",
        "decode_time",
        "prefill_power",
        "decode_power",
    }
    for term in NOISE_TERMS.values():
        assert term["distribution"] == "independent_symmetric_uniform"
        assert term["support"][0] == -term["support"][1]
        assert term["conditional_mean"] == 0.0


def test_contrast_identity_binds_treatment_population_and_endpoint() -> None:
    ids = {contrast.treatment_id for contrast in CONTRASTS.values()}
    assert len(ids) == len(CONTRASTS)
    contrast = CONTRASTS["compute_scale_up_v0"]
    assert contrast.treatment_id == canonical_treatment_id(contrast.identity_payload())
    assert contrast.endpoint_id.endswith(contrast.treatment_id)
    payload = copy.deepcopy(contrast.identity_payload())
    payload["candidate"]["compute_scale"] = 1.0
    assert canonical_treatment_id(payload) != contrast.treatment_id
    identity = contrast.identity_payload()
    assert identity["schema_version"] == CONTRAST_SCHEMA_VERSION
    assert identity["endpoint"]["normalization"] == {
        "kind": "divide_by_fixed_public_scale",
        "scale": E_SCALE_JOULE,
        "unit": "joule / request",
        "clipping": False,
    }
    assert identity["scientific_claim"] == dict(SCIENTIFIC_MARGIN_SEMANTICS)
    changed_scale = copy.deepcopy(identity)
    changed_scale["endpoint"]["normalization"]["scale"] = E_SCALE_JOULE / 2
    assert canonical_treatment_id(changed_scale) != contrast.treatment_id
    changed_margin = copy.deepcopy(identity)
    changed_margin["scientific_claim"]["null_boundary"] = 0.0
    assert canonical_treatment_id(changed_margin) != contrast.treatment_id
    for item in CONTRASTS.values():
        baseline_work = item.baseline.batch_size * item.baseline.sessions_per_tape
        candidate_work = item.candidate.batch_size * item.candidate.sessions_per_tape
        assert baseline_work == candidate_work


def test_balanced_prior_and_secondary_proposal_probability_are_frozen() -> None:
    assert set(WORLD_CLASS_WEIGHTS) == set(WorldClass)
    assert set(WORLD_CLASS_WEIGHTS.values()) == {0.25}
    assert sum(WORLD_CLASS_WEIGHTS.values()) == 1.0
    assert SECONDARY_MIXTURE_PROPOSAL_PROBABILITY == 0.25
    assert set(NULL_REVERSAL_WEIGHTS.values()) == {0.5}


def test_response_partition_is_unique_and_generator_label_is_not_truth() -> None:
    for world_class in WorldClass:
        for index in range(32):
            world = sample_certified_world(90_000 + index, world_class)
            response = classify_response(world)
            assert response.classifier_version == MECHANISM_CLASSIFIER_VERSION
            assert response.equivalence_class == world_class
            assert sum(response.rule_matches[item.value] for item in WorldClass) == 1

    null_world = sample_certified_world(
        91_000, WorldClass.NULL_OR_REVERSAL, EffectRegime.NULL
    )
    null_response = classify_response(null_world)
    assert null_response.rule_matches["batch_saving_base"] is True
    assert null_response.rule_matches["fixed_overhead_batching"] is False
    assert null_response.equivalence_class == WorldClass.NULL_OR_REVERSAL

    compute_world = sample_certified_world(92_000, WorldClass.COMPUTE_PREFILL)
    relabeled = HiddenWorld(
        M0_SPEC_VERSION,
        WorldClass.FIXED_OVERHEAD_BATCHING,
        compute_world.parameters,
        None,
        None,
        1,
    )
    assert classify_response(relabeled).equivalence_class == WorldClass.COMPUTE_PREFILL
    assert screen_world(relabeled).accepted is False


@pytest.mark.parametrize("world_class", list(WorldClass))
def test_certified_sampler_is_deterministic_in_support_and_identifiable(
    world_class: WorldClass,
) -> None:
    first = sample_certified_world(1729, world_class)
    second = sample_certified_world(1729, world_class)
    assert first.reveal_manifest() == second.reveal_manifest()
    assert screen_world(first).accepted
    assert set(first.parameters) == set(PARAMETER_SPECS)
    for name, value in first.parameters.items():
        spec = PARAMETER_SPECS[name]
        assert spec.lower <= value <= spec.upper
    for contrast_name in CONTRASTS:
        assert certify_contrast(first, contrast_name).truth != "uncertifiable"
        assert certify_contrast(first, contrast_name).numerical_width < 1e-18


def test_distribution_contains_opposite_and_null_truths() -> None:
    compute = sample_certified_world(7, WorldClass.COMPUTE_PREFILL)
    null_world = sample_certified_world(7, WorldClass.NULL_OR_REVERSAL, EffectRegime.NULL)
    reversal_world = sample_certified_world(
        7, WorldClass.NULL_OR_REVERSAL, EffectRegime.REVERSAL
    )
    assert certify_contrast(compute, "compute_scale_up_v0").truth == "alternative"
    null_certificate = certify_contrast(null_world, "compute_scale_up_v0")
    assert null_certificate.truth == "null"
    assert null_certificate.effect_kind == "null"
    assert null_certificate.effect_upper < SCIENTIFIC_MARGIN
    reversal_certificate = certify_contrast(reversal_world, "compute_scale_up_v0")
    assert reversal_certificate.truth == "null"
    assert reversal_certificate.effect_kind == "reversal"


def test_mechanism_schema_is_exact_canonical_and_safely_evaluable() -> None:
    world = sample_certified_world(11, WorldClass.COMPUTE_PREFILL)
    source = _mechanism(world)
    parsed = validate_mechanism_artifact(source.to_dict())
    assert parsed.to_dict() == source.to_dict()
    assert source.to_dict()["classifier_version"] == MECHANISM_CLASSIFIER_VERSION
    assert parsed.digest() == source.digest()
    prediction = evaluate_response_model(parsed, PILOT_DIAGNOSTIC_GRID[0])
    assert set(prediction) == {
        "prefill_time_s",
        "decode_time_s",
        "total_energy_j",
    }
    malformed = source.to_dict()
    malformed["schema_version"] = MECHANISM_SCHEMA_VERSION
    malformed["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields: unexpected"):
        validate_mechanism_artifact(malformed)
    wrong_classifier = source.to_dict()
    wrong_classifier["classifier_version"] = "carbonforge.response-partition.v0"
    with pytest.raises(ValueError, match="classifier_version"):
        validate_mechanism_artifact(wrong_classifier)
    inconsistent = copy.deepcopy(source.to_dict())
    inconsistent["anchor_predictions"][0]["observables"]["total_energy_j"] *= 1.01
    with pytest.raises(ValueError, match="inconsistent with response_model.parameters"):
        validate_mechanism_artifact(inconsistent)
    within_tolerance = copy.deepcopy(source.to_dict())
    predicted = within_tolerance["anchor_predictions"][0]["observables"]
    predicted["total_energy_j"] *= 1 + 0.5 * ANCHOR_PREDICTION_RELATIVE_TOLERANCE
    parsed_with_rounding = validate_mechanism_artifact(within_tolerance)
    assert parsed_with_rounding.anchor_predictions[0].observables["total_energy_j"] > 0
    assert ANCHOR_PREDICTION_ABSOLUTE_TOLERANCE == 1e-9


def test_prospectus_schema_mechanically_binds_registry_and_hashes() -> None:
    mechanism = _mechanism(sample_certified_world(19, WorldClass.MEMORY_DECODE))
    source = ProspectusArtifact(
        contrast_name="bandwidth_scale_up_v0",
        mechanism_sha256=mechanism.digest(),
        code_digests=(CodeDigest("analysis/fit.py", "a" * 64),),
        readiness_experiment_ids=("pilot-0003", "pilot-0004"),
        readiness_summary="Bandwidth intervention is stable across repetitions.",
        planned_resources=("confirmation-1", "confirmation-2"),
        maximum_observations=512,
    )
    raw = source.to_dict()
    assert raw["schema_version"] == PROSPECTUS_SCHEMA_VERSION
    assert "prospectus_sha256" not in raw
    parsed = validate_prospectus_artifact(raw, expected_mechanism_sha256=mechanism.digest())
    assert parsed.to_dict() == raw
    tampered = copy.deepcopy(raw)
    tampered["candidate"]["bandwidth_scale"] = 1.0
    with pytest.raises(ValueError, match="candidate"):
        validate_prospectus_artifact(tampered)


def test_frozen_calibration_beats_prior_and_preserves_null_abstention() -> None:
    report = run_calibration(
        worlds_per_class=64,
        confirmation_streams_per_world=4,
        seed=20260820,
    )
    assert report.prior_only_policy_version == PRIOR_ONLY_POLICY_VERSION
    assert FROZEN_PRIOR_ONLY_POLICY.to_dict() == {
        "version": "carbonforge.prior-only.uniform-tiebreak.v1",
        "ranking": [
            {"equivalence_class": item.value, "probability": 0.25} for item in WorldClass
        ],
        "tie_break": "first_in_canonical_world_class_order",
        "inputs": [],
        "frozen_before_world_sampling": True,
    }
    assert report.prior_only_accuracy == 0.25
    assert report.observation_classifier_accuracy == 0.9296875
    assert report.response_partition_consistency == 1.0
    assert report.null_or_reversal_frequency == 0.25
    assert report.secondary_mixture_proposal_probability == 0.25
    assert report.accepted_secondary_mixture_frequency == 0.2578125
    assert (
        CALIBRATION_ACCEPTED_SECONDARY_MIXTURE_RANGE[0]
        <= report.accepted_secondary_mixture_frequency
        <= CALIBRATION_ACCEPTED_SECONDARY_MIXTURE_RANGE[1]
    )
    assert report.pilot_budget_units == 24
    assert report.confirmation_observation_cap == 512
    assert report.target_alternative_rate[WorldClass.NULL_OR_REVERSAL.value] == 0
    assert report.confirmation_support_rate[WorldClass.NULL_OR_REVERSAL.value] == 0
    assert report.confirmation_support_rate == {
        WorldClass.COMPUTE_PREFILL.value: 0.7265625,
        WorldClass.MEMORY_DECODE.value: 0.83203125,
        WorldClass.FIXED_OVERHEAD_BATCHING.value: 0.87109375,
        WorldClass.NULL_OR_REVERSAL.value: 0.0,
    }
