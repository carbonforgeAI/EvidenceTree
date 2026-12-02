"""Pure lowering from scientific declarations to executable verification IR.

Compilation checks only the submitted declaration.  It never opens data,
executes a measurement, allocates alpha, or updates an e-value.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from evidence_tree.ir import (
    IR_VERSION,
    Claim,
    CompilationResult,
    CompiledVerification,
    CompilerDiagnostic,
    CompileRequest,
    CompilerPolicy,
    EProcessIR,
    EquivalenceHypothesis,
    MeasurementContract,
    OneSidedHypothesis,
    VerificationIR,
    VerificationProtocol,
)
from evidence_tree.stats import instantiate_eprocess

NORMALIZATION = "affine_to_unit_interval_v1"
EXTERNAL_OBLIGATIONS = (
    "The provider must obtain observations from the declared measurement.",
    "The provider must justify and preserve the declared observation support.",
    "The provider must ensure the conditional-null assumption is scientifically sound.",
    "The deployment must preserve the declared information boundary.",
    "The provider must execute the declared allocation and experimental-unit structure.",
)

_SEVERITY_ORDER = {"error": 0, "warning": 1, "note": 2}


def _diagnostic(
    code: str,
    path: str,
    message: str,
    *,
    severity: str = "error",
    hints: tuple[str, ...] = (),
) -> CompilerDiagnostic:
    return CompilerDiagnostic(
        severity=severity,  # type: ignore[arg-type]
        code=code,
        path=path,
        message=message,
        hints=hints,
    )


def _ordered(
    diagnostics: list[CompilerDiagnostic],
) -> tuple[CompilerDiagnostic, ...]:
    return tuple(
        sorted(
            diagnostics,
            key=lambda item: (
                _SEVERITY_ORDER[item.severity],
                item.path,
                item.code,
                item.message,
                item.hints,
            ),
        )
    )


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def _parse_mapping(
    raw: Mapping[str, Any],
) -> tuple[CompileRequest | None, list[CompilerDiagnostic]]:
    diagnostics: list[CompilerDiagnostic] = []
    data = _plain_json(raw)
    assert isinstance(data, dict)
    expected = {"ir_version", "claim", "measurement_contract", "protocol"}
    for field in sorted(expected - set(data)):
        diagnostics.append(
            _diagnostic(
                "missing_field",
                f"$.{field}",
                f"compile request is missing required field {field!r}",
            )
        )
    for field in sorted(set(data) - expected):
        diagnostics.append(
            _diagnostic(
                "unknown_field",
                f"$.{field}",
                f"compile request contains unknown field {field!r}",
            )
        )
    if "ir_version" in data and (
        isinstance(data["ir_version"], bool)
        or not isinstance(data["ir_version"], int)
        or data["ir_version"] != IR_VERSION
    ):
        diagnostics.append(
            _diagnostic(
                "unsupported_ir_version",
                "$.ir_version",
                f"supported compile-request ir_version is {IR_VERSION}",
            )
        )

    parsed: dict[str, object] = {}
    parsers = (
        ("claim", Claim.from_dict, "invalid_claim"),
        (
            "measurement_contract",
            MeasurementContract.from_dict,
            "invalid_measurement_contract",
        ),
        ("protocol", VerificationProtocol.from_dict, "invalid_protocol"),
    )
    for field, parser, code in parsers:
        if field not in data:
            continue
        try:
            parsed[field] = parser(data[field])
        except (TypeError, ValueError, KeyError) as error:
            diagnostics.append(_diagnostic(code, f"$.{field}", str(error)))

    request: CompileRequest | None = None
    if set(parsed) == {"claim", "measurement_contract", "protocol"}:
        request = CompileRequest(
            claim=parsed["claim"],  # type: ignore[arg-type]
            measurement_contract=parsed["measurement_contract"],  # type: ignore[arg-type]
            protocol=parsed["protocol"],  # type: ignore[arg-type]
        )
    return request, diagnostics


def _parse_request(
    raw: CompileRequest | Mapping[str, Any],
) -> tuple[CompileRequest | None, list[CompilerDiagnostic]]:
    if isinstance(raw, CompileRequest):
        return raw, []
    if isinstance(raw, Mapping):
        return _parse_mapping(raw)
    return None, [
        _diagnostic(
            "invalid_request_type",
            "$",
            "compile request must be CompileRequest or a JSON-object mapping",
        )
    ]


def _bounds_diagnostics(
    request: CompileRequest,
) -> tuple[tuple[float, float] | None, list[CompilerDiagnostic]]:
    diagnostics: list[CompilerDiagnostic] = []
    observation = request.measurement_contract.observation
    if observation.kind not in ("bounded_scalar", "bernoulli"):
        diagnostics.append(
            _diagnostic(
                "unsupported_observation_kind",
                "$.measurement_contract.observation.kind",
                f"observation kind {observation.kind!r} is recognized but not supported",
                hints=("Supported kinds are 'bounded_scalar' and 'bernoulli'.",),
            )
        )
        return None, diagnostics

    bounds = observation.bounds
    assert bounds is not None
    lower, upper = bounds
    width = upper - lower
    if not math.isfinite(width) or width <= 0:
        diagnostics.append(
            _diagnostic(
                "numerically_unsafe_bounds",
                "$.measurement_contract.observation",
                "observation bounds cannot be normalized safely",
            )
        )
        return None, diagnostics
    return bounds, diagnostics


def _cross_diagnostics(
    request: CompileRequest,
    bounds: tuple[float, float] | None,
) -> list[CompilerDiagnostic]:
    claim = request.claim
    contract = request.measurement_contract
    protocol = request.protocol
    diagnostics: list[CompilerDiagnostic] = []

    if protocol.measurement_contract_id != contract.contract_id:
        diagnostics.append(
            _diagnostic(
                "measurement_contract_id_mismatch",
                "$.protocol.measurement_contract_id",
                "protocol does not bind the submitted measurement contract",
                hints=(f"Expected {contract.contract_id!r}.",),
            )
        )
    if claim.endpoint != contract.endpoint:
        diagnostics.append(
            _diagnostic(
                "endpoint_mismatch",
                "$.measurement_contract.endpoint",
                "claim and measurement contract name different endpoints",
                hints=(f"Claim endpoint is {claim.endpoint!r}.",),
            )
        )
    if claim.estimand == "probability" and contract.observation.kind != "bernoulli":
        diagnostics.append(
            _diagnostic(
                "estimand_observation_mismatch",
                "$.claim.estimand",
                "a probability estimand requires Bernoulli observations",
                hints=("The compiler never changes the submitted estimand.",),
            )
        )

    if bounds is None:
        return diagnostics
    lower, upper = bounds
    hypothesis = claim.hypothesis
    if isinstance(hypothesis, OneSidedHypothesis):
        if not lower < hypothesis.null_boundary < upper:
            diagnostics.append(
                _diagnostic(
                    "null_boundary_outside_support",
                    "$.claim.hypothesis.null_boundary",
                    "one-sided null boundary must lie strictly inside observation support",
                    hints=(f"Declared support is [{lower}, {upper}].",),
                )
            )
    elif isinstance(hypothesis, EquivalenceHypothesis) and not (
        lower < hypothesis.lower < hypothesis.upper < upper
    ):
        diagnostics.append(
            _diagnostic(
                "equivalence_interval_outside_support",
                "$.claim.hypothesis",
                "equivalence interval must lie strictly inside observation support",
                hints=(f"Declared support is [{lower}, {upper}].",),
            )
        )
    return diagnostics


def _obligations_note() -> CompilerDiagnostic:
    return _diagnostic(
        "external_scientific_obligations",
        "$",
        "Compilation checks the declaration but does not discharge external obligations.",
        severity="note",
        hints=EXTERNAL_OBLIGATIONS,
    )


def _leaf_eprocess(
    *,
    bounds: tuple[float, float],
    direction: str,
    boundary: float,
    policy: CompilerPolicy,
) -> EProcessIR:
    return EProcessIR(
        kind="bounded_mean",
        backend=policy.betting_strategy,
        backend_version=1,
        normalization=NORMALIZATION,
        lower=bounds[0],
        upper=bounds[1],
        direction=direction,  # type: ignore[arg-type]
        null_boundary=boundary,
        configuration=policy.backend_configuration(),
    )


def _eprocess(
    request: CompileRequest,
    bounds: tuple[float, float],
    policy: CompilerPolicy,
) -> EProcessIR:
    hypothesis = request.claim.hypothesis
    if isinstance(hypothesis, OneSidedHypothesis):
        return _leaf_eprocess(
            bounds=bounds,
            direction=hypothesis.direction,
            boundary=hypothesis.null_boundary,
            policy=policy,
        )

    lower_child = _leaf_eprocess(
        bounds=bounds,
        direction="greater",
        boundary=hypothesis.lower,
        policy=policy,
    )
    upper_child = _leaf_eprocess(
        bounds=bounds,
        direction="less",
        boundary=hypothesis.upper,
        policy=policy,
    )
    return EProcessIR(
        kind="equivalence",
        backend=policy.betting_strategy,
        backend_version=1,
        normalization=NORMALIZATION,
        lower=bounds[0],
        upper=bounds[1],
        configuration=policy.backend_configuration(),
        combiner="minimum",
        children=(lower_child, upper_child),
    )


def _verification(request: CompileRequest) -> VerificationIR:
    claim = request.claim
    contract = request.measurement_contract
    protocol = request.protocol
    return VerificationIR(
        design_id=protocol.design_id,
        measurement_contract_id=contract.contract_id,
        endpoint=claim.endpoint,
        estimand=claim.estimand,
        maximum_observations=protocol.maximum_observations,
        observation=contract.observation,
    )


def compile_verification(
    request: CompileRequest | Mapping[str, Any],
    *,
    policy: CompilerPolicy = CompilerPolicy(),  # noqa: B008
) -> CompilationResult:
    """Compile a typed request or its canonical mapping representation.

    Every detectable input or cross-object error is returned as a deterministic
    diagnostic tuple.  An artifact is emitted only when no error remains.
    """

    parsed, diagnostics = _parse_request(request)
    if not isinstance(policy, CompilerPolicy):
        diagnostics.append(
            _diagnostic(
                "invalid_compiler_policy",
                "$.policy",
                "policy must be CompilerPolicy",
            )
        )

    bounds: tuple[float, float] | None = None
    if parsed is not None:
        bounds, bound_diagnostics = _bounds_diagnostics(parsed)
        diagnostics.extend(bound_diagnostics)
        diagnostics.extend(_cross_diagnostics(parsed, bounds))

    if any(item.severity == "error" for item in diagnostics):
        return CompilationResult(artifact=None, diagnostics=_ordered(diagnostics))
    assert parsed is not None and bounds is not None and isinstance(policy, CompilerPolicy)

    try:
        verification = _verification(parsed)
        eprocess = _eprocess(parsed, bounds, policy)
        # Compilation promises an executable statistical program.  Run the same
        # fail-closed dispatcher used by registration so numerically unusable
        # boundaries and configurations are diagnostics, not successful
        # artifacts that fail only when a run attempts to register them.
        instantiate_eprocess(eprocess)
        artifact = CompiledVerification(
            claim=parsed.claim,
            verification=verification,
            eprocess=eprocess,
            source_digests={
                "claim": parsed.claim.digest(),
                "measurement_contract": parsed.measurement_contract.digest(),
                "protocol": parsed.protocol.digest(),
            },
        )
    except (ArithmeticError, TypeError, ValueError) as error:
        diagnostics.append(
            _diagnostic(
                "invalid_compiled_program",
                "$",
                f"compiler could not construct a safe runtime program: {error}",
            )
        )
        return CompilationResult(artifact=None, diagnostics=_ordered(diagnostics))

    diagnostics.append(_obligations_note())
    return CompilationResult(artifact=artifact, diagnostics=_ordered(diagnostics))
