"""Packaged trusted-host demo for Codex/MCP integration exercises.

The values are deliberately local and visible.  This module demonstrates the
protocol and restart behavior; it is not a protected confirmation provider.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from evidence_tree.ir import (
    Claim,
    MeasurementContract,
    ObservationModel,
    VerificationProtocol,
)
from evidence_tree.mcp_server import MCPHost
from evidence_tree.procedures import ELOND
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)
from evidence_tree.service import EvidenceTree


class DemoHeldOutProvider:
    """A deterministic one-shot provider suitable only for local smoke tests."""

    provider_id = "demo-benchmark"
    resource_id = "demo/held-out-v1"

    def __init__(self) -> None:
        self._values = (-0.45, -0.35, -0.50, -0.40, -0.30, -0.55)
        self._reservation: ResourceBinding | None = None

    def prepare(self, claim: Claim) -> ConfirmationPlan:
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
        return ConfirmationPlan(
            provider_id=self.provider_id,
            provider_version="1",
            resource_id=self.resource_id,
            declared_access_mode="attested",
            measurement_contract=contract,
            protocol=VerificationProtocol(
                design_id="demo-energy-test-v1",
                method="prospective matched benchmark",
                comparison="candidate configuration versus frozen baseline",
                measurement_contract_id=contract.contract_id,
                experimental_allocation={"order": "provider-fixed", "pairing": "workload"},
                information_boundary="held-out pairs are unavailable before activation",
                maximum_observations=len(self._values),
            ),
            metadata={"claim_endpoint": claim.endpoint},
        )

    def reserve(self, binding: ResourceBinding) -> None:
        if self._reservation is None:
            self._reservation = binding
        elif self._reservation != binding:
            raise RuntimeError("the confirmation resource is already reserved")

    def stream(self, binding: ResourceBinding) -> Iterable[ConfirmationObservation]:
        if binding != self._reservation:
            raise ValueError("unknown resource binding")
        for index, value in enumerate(self._values, start=1):
            yield ConfirmationObservation(index, f"pair-{index:03d}", value)


def build_host() -> MCPHost:
    """Create or resume the demo run selected by the launcher environment."""

    provider = DemoHeldOutProvider()
    run_dir_value = os.environ.get("EVIDENCE_TREE_RUN_DIR") or os.environ.get(
        "EVIDENCE_TREE_DEMO_RUN_DIR"
    )
    if run_dir_value:
        run_dir = Path(run_dir_value).expanduser().resolve()
        if (run_dir / "manifest.json").is_file():
            tree = EvidenceTree.resume(run_dir, providers=[provider])
        else:
            tree = EvidenceTree.create(
                run_dir.parent,
                run_id=run_dir.name,
                providers=[provider],
                procedure=ELOND(0.10),
            )
    else:
        logdir = os.environ.get("EVIDENCE_TREE_DEMO_LOGDIR", "runs/mcp-demo")
        tree = EvidenceTree.create(logdir, providers=[provider], procedure=ELOND(0.10))
    return MCPHost(tree=tree)
