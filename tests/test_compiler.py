from __future__ import annotations

import json

import pytest

from evidence_tree.compiler import EXTERNAL_OBLIGATIONS, compile_verification
from evidence_tree.ir import (
    Claim,
    CompiledVerification,
    CompileRequest,
    CompilerPolicy,
    EquivalenceHypothesis,
    MeasurementContract,
    ObservationModel,
    OneSidedHypothesis,
    VerificationProtocol,
)


def _request(
    *,
    observation: ObservationModel | None = None,
    hypothesis: OneSidedHypothesis | EquivalenceHypothesis | None = None,
    estimand: str = "mean",
    claim_endpoint: str = "bounded paired score difference",
    contract_endpoint: str | None = None,
    contract_id: str = "paired-score-v1",
    bound_contract_id: str | None = None,
) -> CompileRequest:
    claim = Claim(
        statement="The candidate improves the declared endpoint.",
        population="fresh paired evaluations",
        endpoint=claim_endpoint,
        estimand=estimand,
        hypothesis=hypothesis or OneSidedHypothesis("greater", 0.0),
        metadata={"source": "test"},
    )
    contract = MeasurementContract(
        contract_id=contract_id,
        endpoint=contract_endpoint or claim_endpoint,
        experimental_unit="one fresh matched pair",
        observation=observation or ObservationModel("bounded_scalar", -1.0, 1.0),
        measurement="candidate score minus baseline score",
        support_justification="both component scores are clipped",
        conditional_null_assumption="conditional mean obeys the declared null",
        metadata={"instrument": "test"},
    )
    protocol = VerificationProtocol(
        design_id="candidate-benchmark-v1",
        method="prospective matched benchmark",
        comparison="candidate versus baseline",
        measurement_contract_id=bound_contract_id or contract_id,
        experimental_allocation={"scheme": "sequential matched pairs"},
        information_boundary="evaluation pairs remain sealed until activation",
        maximum_observations=20,
        metadata={"episode": 1},
    )
    return CompileRequest(claim, contract, protocol)


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_all_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_all_keys(item) for item in value))
    return set()


def test_bounded_scalar_compiles_to_complete_adaptive_program() -> None:
    request = _request()
    result = compile_verification(request)

    assert result.ok
    assert result.artifact is not None
    artifact = result.artifact
    assert artifact.verification.estimand == request.claim.estimand == "mean"
    assert artifact.verification.endpoint == request.claim.endpoint
    assert set(artifact.verification.to_dict()) == {
        "ir_version",
        "design_id",
        "measurement_contract_id",
        "endpoint",
        "estimand",
        "maximum_observations",
        "observation",
    }
    assert artifact.eprocess.kind == "bounded_mean"
    assert artifact.eprocess.backend == "adaptive_betting_v1"
    assert artifact.eprocess.backend_version == 1
    assert artifact.eprocess.normalization == "affine_to_unit_interval_v1"
    assert artifact.eprocess.bounds == (-1.0, 1.0)
    assert artifact.eprocess.direction == "greater"
    assert artifact.eprocess.null_boundary == 0.0
    assert artifact.eprocess.to_dict()["configuration"] == {
        "truncation": 0.5,
        "predictive_mean_prior": 0.5,
        "predictive_variance_prior": 0.25,
        "predictive_denominator_offset": 1.0,
        "variance_floor": 1e-15,
    }
    obligations = next(
        item
        for item in result.diagnostics
        if item.code == "external_scientific_obligations"
    )
    assert obligations.hints == EXTERNAL_OBLIGATIONS
    assert artifact.source_digests == {
        "claim": request.claim.digest(),
        "measurement_contract": request.measurement_contract.digest(),
        "protocol": request.protocol.digest(),
    }
    assert CompiledVerification.from_dict(artifact.to_dict()) == artifact
    assert not _all_keys(artifact.eprocess.to_dict()) & {
        "alpha",
        "allocated_alpha",
        "threshold",
        "log_threshold",
    }


def test_bernoulli_probability_equivalence_compiles_without_estimand_change() -> None:
    request = _request(
        observation=ObservationModel("bernoulli"),
        hypothesis=EquivalenceHypothesis(0.25, 0.75),
        estimand="probability",
    )
    result = compile_verification(request)

    assert result.ok and result.artifact is not None
    artifact = result.artifact
    assert artifact.verification.estimand == "probability"
    assert artifact.verification.observation.kind == "bernoulli"
    assert artifact.eprocess.kind == "equivalence"
    assert artifact.eprocess.bounds == (0.0, 1.0)
    assert artifact.eprocess.combiner == "minimum"
    assert [child.direction for child in artifact.eprocess.children] == [
        "greater",
        "less",
    ]
    assert [child.null_boundary for child in artifact.eprocess.children] == [
        0.25,
        0.75,
    ]


def test_bernoulli_mean_is_not_silently_changed_to_probability() -> None:
    request = _request(
        observation=ObservationModel("bernoulli"),
        hypothesis=OneSidedHypothesis("greater", 0.5),
        estimand="mean",
    )
    result = compile_verification(request)
    assert result.ok and result.artifact is not None
    assert result.artifact.verification.estimand == "mean"


def test_grid_policy_emits_explicit_fractions_and_weights() -> None:
    policy = CompilerPolicy(betting_strategy="grid_mixture_v1")
    result = compile_verification(_request(), policy=policy)

    assert result.ok and result.artifact is not None
    process = result.artifact.eprocess
    assert process.backend == "grid_mixture_v1"
    assert process.to_dict()["configuration"] == {
        "fractions": [0.05, 0.1, 0.2, 0.4, 0.8, 1.0],
        "weights": [pytest.approx(1 / 6)] * 6,
    }


def test_mapping_parser_accumulates_deterministic_source_diagnostics() -> None:
    malformed = _request().to_dict()
    malformed["extra"] = "unknown"
    malformed["claim"]["unexpected"] = True
    malformed["measurement_contract"]["provider"] = ""
    malformed["protocol"]["unexpected"] = True

    first = compile_verification(malformed)
    second = compile_verification(json.loads(json.dumps(malformed)))
    assert not first.ok and first.artifact is None
    assert first.to_dict() == second.to_dict()
    assert {item.code for item in first.diagnostics} == {
        "unknown_field",
        "invalid_claim",
        "invalid_measurement_contract",
        "invalid_protocol",
    }
    assert [item.to_dict() for item in first.diagnostics] == sorted(
        (item.to_dict() for item in first.diagnostics),
        key=lambda item: (item["path"], item["code"], item["message"]),
    )


@pytest.mark.parametrize(
    "kind", ["unbounded_scalar", "count_with_exposure", "time_to_event"]
)
def test_recognized_but_unsupported_observations_are_diagnosed(kind: str) -> None:
    result = compile_verification(_request(observation=ObservationModel(kind)))
    assert not result.ok and result.artifact is None
    assert [item.code for item in result.diagnostics] == ["unsupported_observation_kind"]
    assert result.diagnostics[0].path == "$.measurement_contract.observation.kind"


def test_cross_object_errors_accumulate_without_artifact() -> None:
    request = _request(
        observation=ObservationModel("bounded_scalar", -1.0, 1.0),
        hypothesis=OneSidedHypothesis("greater", 2.0),
        estimand="probability",
        claim_endpoint="claim endpoint",
        contract_endpoint="different endpoint",
        contract_id="actual-contract",
        bound_contract_id="other-contract",
    )
    result = compile_verification(request)

    assert not result.ok and result.artifact is None
    assert {item.code for item in result.diagnostics} == {
        "measurement_contract_id_mismatch",
        "endpoint_mismatch",
        "estimand_observation_mismatch",
        "null_boundary_outside_support",
    }


def test_typed_and_mapping_requests_compile_to_the_same_artifact() -> None:
    request = _request()
    typed = compile_verification(request)
    mapped = compile_verification(request.to_dict())
    assert typed.ok and mapped.ok
    assert typed.artifact == mapped.artifact
    assert typed.artifact is not None
    assert typed.artifact.compilation_digest == mapped.artifact.compilation_digest


def test_numerically_unsafe_finite_bounds_are_rejected_deterministically() -> None:
    request = _request(
        observation=ObservationModel("bounded_scalar", -1e308, 1e308),
    )
    first = compile_verification(request)
    second = compile_verification(request.to_dict())
    assert not first.ok and first.artifact is None
    assert first.to_dict() == second.to_dict()
    assert [item.code for item in first.diagnostics] == ["numerically_unsafe_bounds"]


def test_integer_too_large_for_float_is_a_compiler_diagnostic() -> None:
    request = _request().to_dict()
    request["measurement_contract"]["observation"]["upper"] = 10**1000

    result = compile_verification(request)

    assert not result.ok and result.artifact is None
    assert [item.code for item in result.diagnostics] == ["invalid_measurement_contract"]
    assert "must be a finite number" in result.diagnostics[0].message


def test_numerically_uninstantiable_null_boundary_returns_no_artifact() -> None:
    request = _request(
        observation=ObservationModel("bounded_scalar", 0.0, 1.0),
        hypothesis=OneSidedHypothesis("greater", 5e-324),
    )

    result = compile_verification(request)

    assert not result.ok and result.artifact is None
    assert [item.code for item in result.diagnostics] == ["invalid_compiled_program"]
    assert "too close to the support edge" in result.diagnostics[0].message


def test_invalid_policy_is_diagnosed_and_nonconvex_grid_is_rejected() -> None:
    result = compile_verification(_request(), policy=None)  # type: ignore[arg-type]
    assert not result.ok and result.artifact is None
    assert [item.code for item in result.diagnostics] == ["invalid_compiler_policy"]

    with pytest.raises(ValueError, match="nonnegative"):
        CompilerPolicy(
            betting_strategy="grid_mixture_v1",
            grid_fractions=(0.25, 0.5),
            grid_weights=(1.1, -0.1),
        )
    with pytest.raises(ValueError, match="sum to one"):
        CompilerPolicy(
            betting_strategy="grid_mixture_v1",
            grid_fractions=(0.25, 0.5),
            grid_weights=(0.4, 0.4),
        )
    with pytest.raises(ValueError, match="positive weight"):
        CompilerPolicy(
            betting_strategy="grid_mixture_v1",
            grid_fractions=(0.5, 1.0),
            grid_weights=(0.0, 1.0),
        )
    with pytest.raises(ValueError, match="truncation"):
        CompilerPolicy(adaptive_truncation=1.0)
