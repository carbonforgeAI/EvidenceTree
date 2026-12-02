"""Small typed-plan builders shared by runtime tests."""

from __future__ import annotations

from typing import Any

from evidence_tree.compiler import compile_verification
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


def compiled_claim(
    *,
    null_boundary: float = 0.0,
    bounds: tuple[float, float] = (-1.0, 1.0),
    direction: str = "greater",
    equivalence: tuple[float, float] | None = None,
    maximum_observations: int = 20,
    betting_strategy: str = "adaptive_betting_v1",
    design_id: str = "verification-test",
    statement: str = "The candidate improves on the baseline.",
    metadata: dict[str, Any] | None = None,
    endpoint: str = "bounded score difference",
    observation_kind: str = "bounded_scalar",
) -> CompiledVerification:
    hypothesis = (
        EquivalenceHypothesis(*equivalence)
        if equivalence is not None
        else OneSidedHypothesis(direction, null_boundary)  # type: ignore[arg-type]
    )
    observation = (
        ObservationModel("bernoulli")
        if observation_kind == "bernoulli"
        else ObservationModel("bounded_scalar", *bounds)
    )
    request = CompileRequest(
        claim=Claim(
            statement=statement,
            population="test population",
            endpoint=endpoint,
            estimand="probability" if observation_kind == "bernoulli" else "mean",
            hypothesis=hypothesis,
            metadata=metadata or {},
        ),
        measurement_contract=MeasurementContract(
            contract_id=f"{design_id}-measurement",
            endpoint=endpoint,
            experimental_unit="one fresh evaluation",
            observation=observation,
            measurement="return one prespecified scalar endpoint",
            support_justification="the test fixture generates values in the bounds",
            conditional_null_assumption=(
                "under the null, the next value has the declared conditional mean"
            ),
        ),
        protocol=VerificationProtocol(
            design_id=design_id,
            method="prospective paired comparison",
            comparison="candidate versus baseline",
            measurement_contract_id=f"{design_id}-measurement",
            experimental_allocation={"scheme": "sequential paired stream"},
            information_boundary="confirmation is unavailable during selection",
            maximum_observations=maximum_observations,
        ),
    )
    result = compile_verification(
        request,
        policy=CompilerPolicy(betting_strategy=betting_strategy),  # type: ignore[arg-type]
    )
    assert result.ok and result.artifact is not None, result.to_dict()
    return result.artifact
