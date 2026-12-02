"""Minimal EvidenceTree integration.

The provider is created by trusted host code. An investigator receives only
tool wrappers and the advertised resource ID; it never receives ``_held_out``
or an API for submitting values.

This in-process demo uses ``declared_access_mode='attested'``. A production
``declared_access_mode='gated'`` provider must put its data and credentials in
a process or service that the investigator cannot access.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from evidence_tree import ELOND, Claim, EvidenceTree, OneSidedHypothesis
from evidence_tree.ir import MeasurementContract, ObservationModel, VerificationProtocol
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)


class HeldOutProvider:
    provider_id = "demo-benchmark"
    resource_id = "demo/held-out-v1"

    def __init__(self, held_out: tuple[float, ...]) -> None:
        self._held_out = held_out
        self._reservation: ResourceBinding | None = None

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        """Describe the resource without reading its outcomes."""

        contract = MeasurementContract(
            contract_id="demo-energy-difference-v1",
            endpoint="energy difference (J/token)",
            experimental_unit="one prespecified matched benchmark pair",
            observation=ObservationModel("bounded_scalar", -1.0, 1.0),
            measurement="candidate minus baseline energy per token",
            support_justification="the benchmark adapter rejects values outside [-1, 1]",
            conditional_null_assumption=(
                "under the null, each next matched difference has conditional mean at "
                "least -0.10 J/token"
            ),
        )
        protocol = VerificationProtocol(
            design_id="demo-energy-test-v1",
            method="prospective matched benchmark",
            comparison="candidate configuration versus frozen baseline",
            measurement_contract_id=contract.contract_id,
            experimental_allocation={"order": "provider-fixed", "pairing": "workload"},
            information_boundary="held-out pairs are unavailable before activation",
            maximum_observations=len(self._held_out),
        )
        return ConfirmationPlan(
            provider_id=self.provider_id,
            provider_version="1",
            resource_id=self.resource_id,
            declared_access_mode="attested",
            measurement_contract=contract,
            protocol=protocol,
            metadata={"claim_endpoint": claim.endpoint},
        )

    def reserve(self, binding: ResourceBinding) -> None:
        """Atomically bind this one-shot resource.

        A production provider persists this check in its own database.
        """

        if self._reservation is None:
            self._reservation = binding
        elif self._reservation != binding:
            raise RuntimeError("the confirmation resource is already reserved")

    def stream(self, binding: ResourceBinding) -> Iterable[ConfirmationObservation]:
        """Open only through the authenticated EvidenceTree service channel."""

        if binding != self._reservation:
            raise ValueError("unknown resource binding")
        for index, value in enumerate(self._held_out, start=1):
            yield ConfirmationObservation(index, f"pair-{index:03d}", value)


def run_demo(logdir: str | Path) -> dict[str, object]:
    provider = HeldOutProvider((-0.45, -0.35, -0.50, -0.40, -0.30, -0.55))
    tree = EvidenceTree.create(
        logdir,
        providers=[provider],
        procedure=ELOND(0.10),
    )

    claim = Claim(
        statement="The candidate saves more than 0.10 J/token on average.",
        population="the declared serving workload",
        endpoint="energy difference (J/token)",
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="less", null_boundary=-0.10),
        metadata={"external_provenance": ["aide:solution-17"]},
    )

    prepared = tree.request_verification(claim, resource_id=provider.resource_id)
    if not prepared.ok or prepared.verification_id is None:
        return prepared.to_dict()

    tree.activate(prepared.verification_id)
    result = tree.collect(prepared.verification_id)
    tree.finish()
    return result.to_dict()


if __name__ == "__main__":
    print(json.dumps(run_demo("runs"), indent=2, sort_keys=True))
