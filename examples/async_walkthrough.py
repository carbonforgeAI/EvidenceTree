"""Walk through claim-level multiplicity, replication, and concurrency.

Run it with ``uv run python -m examples.async_walkthrough``.

The script narrates one run in which three claims share an async-e-LOND
family. It shows where the local level comes from, what a replication does to
a claim's accumulated evidence, and which operations the service refuses.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

from evidence_tree import ELOND, Claim, EvidenceTree, OneSidedHypothesis
from evidence_tree.ir import MeasurementContract, ObservationModel, VerificationProtocol
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)
from evidence_tree.replay import verify_run

ALPHA = 0.25


class Shard:
    """One sealed evaluation shard held by a trusted provider."""

    def __init__(self, resource_id: str, values: tuple[float, ...]) -> None:
        self.provider_id = "eval-service"
        self.resource_id = resource_id
        self._values = values
        self._reservation: ResourceBinding | None = None

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        contract = MeasurementContract(
            contract_id="accuracy-delta-v1",
            endpoint="accuracy difference",
            experimental_unit="one held-out example",
            observation=ObservationModel("bounded_scalar", -1.0, 1.0),
            measurement="candidate minus baseline accuracy",
            support_justification="the adapter clips to [-1, 1]",
            conditional_null_assumption=(
                "under the null, each next difference has conditional mean at most 0"
            ),
        )
        return ConfirmationPlan(
            provider_id=self.provider_id,
            provider_version="1",
            resource_id=self.resource_id,
            declared_access_mode="attested",
            measurement_contract=contract,
            protocol=VerificationProtocol(
                design_id=f"design:{self.resource_id}",
                method="prospective held-out evaluation",
                comparison="candidate versus frozen baseline",
                measurement_contract_id=contract.contract_id,
                experimental_allocation={"order": "provider-fixed"},
                information_boundary="the shard is sealed until activation",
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
            yield ConfirmationObservation(index, f"{self.resource_id}:{index}", value)


def claim_for(name: str) -> Claim:
    return Claim(
        statement=f"Candidate {name} beats the baseline on average.",
        population="the held-out evaluation distribution",
        endpoint="accuracy difference",
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="greater", null_boundary=0.0),
    )


def say(text: str = "") -> None:
    print(text)


def main(logdir: str | Path = "runs/async-walkthrough") -> None:
    logdir = Path(logdir)

    providers = [
        Shard("shard/strong-a", (0.9,) * 12),
        Shard("shard/weak-b", (0.6, 0.6)),
        Shard("shard/weak-b-replication", (0.9,) * 12),
        Shard("shard/late-c", (0.9,) * 12),
        Shard("shard/retry-a", (0.9,) * 12),
    ]
    tree = EvidenceTree.create(logdir, providers=providers, procedure=ELOND(ALPHA))
    say(f"Run {tree.run_id}, procedure e-LOND at alpha={ALPHA}")
    say()

    say("1. Two claims register before either finishes.")
    a = tree.request_verification(claim_for("A"), resource_id="shard/strong-a")
    b = tree.request_verification(claim_for("B"), resource_id="shard/weak-b")
    status_a = tree.activate(a.verification_id)
    status_b = tree.activate(b.verification_id)
    for name, status in (("A", status_a), ("B", status_b)):
        say(
            f"   claim {name}: index={status.claim_index} "
            f"K=0 completed discoveries -> alpha={status.allocated_alpha:.4f}"
        )
    say("   Neither credited the other: pending work earns no budget.")
    say()

    say("2. Both collect, interleaved, two observations at a time.")
    while True:
        live = [
            item
            for item in (a.verification_id, b.verification_id)
            if tree.status(item).state.value == "active"
        ]
        if not live:
            break
        for verification_id in live:
            tree.collect(verification_id, max_observations=2)
    final_a = tree.status(a.verification_id)
    final_b = tree.status(b.verification_id)
    say(f"   claim A: {final_a.state.value} after {final_a.observations} observations")
    say(f"   claim B: {final_b.state.value} after {final_b.observations} observations")
    say()

    say("3. Claim B ran out of data short of its threshold, so replicate it.")
    say(f"   accumulated log e-value carried forward: {final_b.log_e_value:.3f}")
    replication = tree.request_verification(
        claim_for("B"), resource_id="shard/weak-b-replication"
    )
    resumed = tree.activate(replication.verification_id)
    say(
        f"   same family entry: index={resumed.claim_index} "
        f"alpha={resumed.allocated_alpha:.4f} "
        f"baseline={resumed.claim_log_e_baseline:.3f}"
    )
    done_b = tree.collect(replication.verification_id)
    total = done_b.claim_log_e_baseline + done_b.log_e_value
    say(
        f"   closes {done_b.state.value}: {done_b.claim_log_e_baseline:.3f} carried "
        f"+ {done_b.log_e_value:.3f} new = {total:.3f} "
        f"vs threshold {done_b.log_threshold:.3f}"
    )
    say("   A fresh account would have discarded the carried evidence.")
    say()

    say("4. A claim registering now sees the completed discoveries.")
    completed = sum(item.supported for item in tree.claims())
    c = tree.request_verification(claim_for("C"), resource_id="shard/late-c")
    status_c = tree.activate(c.verification_id)
    say(
        f"   claim C: index={status_c.claim_index} K={completed} "
        f"-> alpha={status_c.allocated_alpha:.4f}"
    )
    say(f"   without the K+1 boost it would have been {ALPHA * 6 / (math.pi**2 * 9):.4f}")
    tree.collect(c.verification_id)
    say()

    say("5. The service refuses to re-test a claim it already supported.")
    for name, resource in (("A", "shard/retry-a"),):
        retry = tree.request_verification(claim_for(name), resource_id=resource)
        codes = [item.code for item in retry.diagnostics]
        say(f"   re-requesting claim {name}: ok={retry.ok} diagnostics={codes}")
    say()

    say("6. Final family, and an independent replay of the ledger.")
    for item in tree.claims():
        say(
            f"   index={item.claim_index} supported={item.supported} "
            f"log_e={item.log_e_value:.3f} verifications={len(item.verification_ids)}"
        )
    tree.finish()
    report = verify_run(tree.run_dir)
    say(f"   verify_run -> {report}")
    say()
    say(f"Ledger written to {tree.run_dir}")
    say("Audit it yourself with:  uv run evidence-tree verify " + str(tree.run_dir))


if __name__ == "__main__":
    main()
