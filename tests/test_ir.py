from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError

import pytest

from evidence_tree.ir import (
    IR_VERSION,
    Claim,
    CompilationResult,
    CompilerDiagnostic,
    CompileRequest,
    CompilerPolicy,
    EProcessIR,
    EquivalenceHypothesis,
    MeasurementContract,
    ObservationModel,
    OneSidedHypothesis,
    VerificationProtocol,
)


def _request() -> CompileRequest:
    claim = Claim(
        statement="The candidate has greater mean score than the baseline.",
        population="fresh paired evaluations",
        endpoint="bounded paired score difference",
        estimand="mean",
        hypothesis=OneSidedHypothesis("greater", 0.0),
        metadata={"nested": {"tags": ["prospective"]}},
    )
    contract = MeasurementContract(
        contract_id="paired-score-v1",
        endpoint=claim.endpoint,
        experimental_unit="one fresh matched pair",
        observation=ObservationModel("bounded_scalar", -1.0, 1.0),
        measurement="candidate score minus baseline score",
        support_justification="both scores are clipped before differencing",
        conditional_null_assumption="conditional mean is nonpositive under the null",
        metadata={"instrument": {"version": 1}},
    )
    protocol = VerificationProtocol(
        design_id="candidate-benchmark-v1",
        method="prospective matched benchmark",
        comparison="candidate versus baseline",
        measurement_contract_id=contract.contract_id,
        experimental_allocation={"scheme": "sequential matched pairs"},
        information_boundary="evaluation pairs remain sealed until activation",
        maximum_observations=20,
        metadata={"owner": "test"},
    )
    return CompileRequest(claim, contract, protocol)


def test_source_irs_are_exact_canonical_and_deeply_immutable() -> None:
    source = {"nested": {"tags": ["prospective"]}}
    request = _request()
    claim = Claim(
        statement="Candidate improves.",
        population="fresh pairs",
        endpoint="score",
        estimand="mean",
        hypothesis=OneSidedHypothesis("greater", 0.0),
        metadata=source,
    )
    original_digest = claim.digest()
    source["nested"]["tags"].append("mutated")
    exposed = claim.to_dict()
    exposed["metadata"]["nested"]["tags"].append("mutated-copy")

    assert claim.to_dict()["metadata"] == {"nested": {"tags": ["prospective"]}}
    assert claim.digest() == original_digest
    assert Claim.from_dict(claim.to_dict()) == claim
    assert CompileRequest.from_dict(request.to_dict()) == request
    assert claim.digest() == hashlib.sha256(claim.canonical_json().encode()).hexdigest()
    assert claim.canonical_json() == json.dumps(
        claim.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    with pytest.raises(TypeError):
        claim.metadata["new"] = "value"  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        claim.endpoint = "changed"  # type: ignore[misc]


def test_exact_parsers_reject_unknown_or_missing_fields() -> None:
    request = _request().to_dict()
    request["claim"]["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields: unexpected"):
        Claim.from_dict(request["claim"])

    protocol = _request().protocol.to_dict()
    del protocol["comparison"]
    with pytest.raises(ValueError, match="missing fields: comparison"):
        VerificationProtocol.from_dict(protocol)

    observation = {"kind": "bernoulli", "lower": 0.0}
    with pytest.raises(ValueError, match="unknown fields: lower"):
        ObservationModel.from_dict(observation)


@pytest.mark.parametrize(
    "kind",
    [
        "bounded_scalar",
        "bernoulli",
        "unbounded_scalar",
        "count_with_exposure",
        "time_to_event",
    ],
)
def test_observation_vocabulary_round_trips(kind: str) -> None:
    model = (
        ObservationModel(kind, -2.0, 3.0)
        if kind == "bounded_scalar"
        else ObservationModel(kind)
    )
    assert ObservationModel.from_dict(model.to_dict()) == model
    with pytest.raises(ValueError, match="unrecognized observation kind"):
        ObservationModel("categorical")


def test_eprocess_ir_is_complete_recursive_and_exact() -> None:
    configuration = CompilerPolicy().backend_configuration()
    lower = EProcessIR(
        kind="bounded_mean",
        backend="adaptive_betting_v1",
        backend_version=1,
        normalization="affine_to_unit_interval_v1",
        lower=0.0,
        upper=1.0,
        direction="greater",
        null_boundary=0.25,
        configuration=configuration,
    )
    upper = EProcessIR(
        kind="bounded_mean",
        backend="adaptive_betting_v1",
        backend_version=1,
        normalization="affine_to_unit_interval_v1",
        lower=0.0,
        upper=1.0,
        direction="less",
        null_boundary=0.75,
        configuration=configuration,
    )
    parent = EProcessIR(
        kind="equivalence",
        backend="adaptive_betting_v1",
        backend_version=1,
        normalization="affine_to_unit_interval_v1",
        lower=0.0,
        upper=1.0,
        configuration=configuration,
        combiner="minimum",
        children=(lower, upper),
    )
    payload = parent.to_dict()

    assert EProcessIR.from_dict(payload) == parent
    assert payload["ir_version"] == IR_VERSION
    assert payload["children"][0]["configuration"] == configuration
    assert set(payload).isdisjoint({"alpha", "threshold", "max_samples"})
    payload["alpha"] = 0.05
    with pytest.raises(ValueError, match="unknown fields: alpha"):
        EProcessIR.from_dict(payload)


def test_equivalence_hypothesis_round_trips_without_reparameterization() -> None:
    hypothesis = EquivalenceHypothesis(-0.2, 0.3)
    assert EquivalenceHypothesis.from_dict(hypothesis.to_dict()) == hypothesis
    assert hypothesis.to_dict() == {
        "kind": "equivalence",
        "lower": -0.2,
        "upper": 0.3,
    }


def test_public_policy_and_result_values_have_exact_round_trip_parsers() -> None:
    policy = CompilerPolicy(betting_strategy="grid_mixture_v1")
    assert CompilerPolicy.from_dict(policy.to_dict()) == policy
    malformed_policy = policy.to_dict()
    malformed_policy["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields: unexpected"):
        CompilerPolicy.from_dict(malformed_policy)

    diagnostic = CompilerDiagnostic(
        severity="error",
        code="invalid_plan",
        path="$.claim",
        message="the claim is invalid",
        hints=("Revise the claim.",),
    )
    assert CompilerDiagnostic.from_dict(diagnostic.to_dict()) == diagnostic
    mutable_hints = ["Revise the claim."]
    detached_diagnostic = CompilerDiagnostic(
        severity="error",
        code="invalid_plan",
        path="$.claim",
        message="the claim is invalid",
        hints=mutable_hints,  # type: ignore[arg-type]
    )
    mutable_hints.append("mutated")
    assert detached_diagnostic.hints == ("Revise the claim.",)
    result = CompilationResult(artifact=None, diagnostics=(diagnostic,))
    assert CompilationResult.from_dict(result.to_dict()) == result
    malformed_result = result.to_dict()
    malformed_result["ok"] = True
    with pytest.raises(ValueError, match="ok is inconsistent"):
        CompilationResult.from_dict(malformed_result)
    with pytest.raises(ValueError, match="exactly when no error remains"):
        CompilationResult(artifact=None, diagnostics=())
