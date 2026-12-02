"""Trusted campaign adapter over a response bank and balanced hidden worlds."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from carbonforge_minilab_host.servingsim.endpoint import robust_win
from carbonforge_minilab_host.servingsim.schema import (
    ALTERNATIVE_WIN_PROBABILITY,
    BASELINE_POLICY,
    CONFIRMATION_OBSERVATIONS_PER_RESOURCE,
    DOMAIN_VERSION,
    HiddenWorld,
    MechanismClass,
    ResponseBank,
    ServingPolicyId,
    canonical_json,
    validate_world_schedule,
)


@dataclass(frozen=True)
class PolicyTruth:
    robust_win_probability: float
    energy_per_request: float
    p95_latency: float


@dataclass(frozen=True)
class WorldTruth:
    world_id: str
    mechanism_class: MechanismClass
    policy_truth: MappingProxyType[str, PolicyTruth]
    oracle_win_probabilities: MappingProxyType[ServingPolicyId, float]

    def is_beneficial(self, policy: str | ServingPolicyId) -> bool:
        key = policy.value if isinstance(policy, ServingPolicyId) else policy
        return self.policy_truth[key].robust_win_probability >= ALTERNATIVE_WIN_PROBABILITY


@dataclass(frozen=True)
class ConfirmationTape:
    resource_id: str
    world_id: str
    baseline_policy: ServingPolicyId
    candidate_policy: ServingPolicyId
    replication_index: int
    outcomes: tuple[int, ...]
    tape_sha256: str
    metadata: MappingProxyType[str, Any]


class ServingSimDomain:
    """Strict trusted interface consumed by campaign and EvidenceTree adapters."""

    domain_version = DOMAIN_VERSION

    def __init__(self, bank: ResponseBank, worlds: tuple[HiddenWorld, ...]):
        self.bank = bank
        self._worlds = validate_world_schedule(worlds)
        self._world_by_id = {world.world_id: world for world in self._worlds}
        self._validate_oracle_probabilities()

    def world_ids(self) -> tuple[str, ...]:
        return tuple(world.world_id for world in self._worlds)

    def manifest(self) -> MappingProxyType[str, Any]:
        """Return all simulator and bank pins needed by a campaign bundle."""

        first = self.bank.receipts[0]
        provenance = first.provenance
        policy_hashes = {
            policy.policy_id.value: hashlib.sha256(
                canonical_json(policy.to_dict()).encode()
            ).hexdigest()
            for policy in {receipt.policy for receipt in self.bank.receipts}
        }
        trace_hashes = {
            receipt.block.block_id: receipt.provenance.trace_sha256
            for receipt in self.bank.receipts
        }
        return MappingProxyType(
            {
                "domain_version": DOMAIN_VERSION,
                "campaign_stage": self._worlds[0].stage.value,
                "llmservingsim": {
                    "tag": provenance.llmservingsim_tag,
                    "commit": provenance.llmservingsim_commit,
                    "submodule_commits": dict(provenance.submodule_commits),
                },
                "container_digest": provenance.container_digest,
                "profile_sha256": dict(provenance.profile_sha256),
                "workload_trace_sha256": dict(sorted(trace_hashes.items())),
                "policy_config_sha256": dict(sorted(policy_hashes.items())),
                "response_bank_sha256": self.bank.digest(),
                "world_commitments": {
                    world.world_id: world.commitment for world in self._worlds
                },
            }
        )

    def _world(self, world_id: str) -> HiddenWorld:
        try:
            return self._world_by_id[world_id]
        except KeyError:
            raise ValueError(f"unknown hidden world: {world_id}") from None

    def _population_q(self, world: HiddenWorld, candidate: ServingPolicyId) -> float:
        total = 0.0
        for block_id, weight in world.mixture_weights.items():
            baseline_receipt = self.bank.lookup(block_id, BASELINE_POLICY)
            candidate_receipt = self.bank.lookup(block_id, candidate)
            total += weight * robust_win(baseline_receipt, candidate_receipt).outcome
        return total

    def _validate_oracle_probabilities(self) -> None:
        for world in self._worlds:
            for candidate in ServingPolicyId:
                if candidate is BASELINE_POLICY:
                    continue
                actual = self._population_q(world, candidate)
                declared = world.oracle_win_probabilities[candidate]
                if not math.isclose(actual, declared, abs_tol=1e-12):
                    raise ValueError(
                        f"world {world.world_id} oracle q for {candidate.value} "
                        "does not match its mixture and response bank"
                    )

    def world_truth(self, world_id: str) -> WorldTruth:
        world = self._world(world_id)
        policy_truth: dict[str, PolicyTruth] = {}
        for policy_id in ServingPolicyId:
            energy = 0.0
            latency = 0.0
            for block_id, weight in world.mixture_weights.items():
                receipt = self.bank.lookup(block_id, policy_id)
                energy += weight * receipt.energy_per_completed_request_j
                latency += weight * receipt.p95_latency_ms
            policy_truth[policy_id.value] = PolicyTruth(
                world.oracle_win_probabilities[policy_id],
                energy,
                latency,
            )
        return WorldTruth(
            world.world_id,
            world.mechanism_class,
            MappingProxyType(policy_truth),
            MappingProxyType(dict(world.oracle_win_probabilities)),
        )

    def confirmation_tape(
        self,
        world_id: str,
        baseline_policy: ServingPolicyId,
        candidate_policy: ServingPolicyId,
        replication_index: int,
    ) -> ConfirmationTape:
        if baseline_policy is not BASELINE_POLICY:
            raise ValueError(
                "Version 1 confirmation uses the fixed conservative no-cache baseline"
            )
        if candidate_policy is BASELINE_POLICY:
            raise ValueError("candidate policy must differ from the baseline")
        if replication_index not in (1, 2):
            raise ValueError("replication_index must be 1 or 2")
        world = self._world(world_id)
        start = (replication_index - 1) * CONFIRMATION_OBSERVATIONS_PER_RESOURCE
        entries = world.confirmation_tape[
            start : start + CONFIRMATION_OBSERVATIONS_PER_RESOURCE
        ]
        outcomes = tuple(
            robust_win(
                self.bank.lookup(entry.block_id, baseline_policy),
                self.bank.lookup(entry.block_id, candidate_policy),
            ).outcome
            for entry in entries
        )
        resource_id = f"{world_id}-{candidate_policy.value}-rep{replication_index}"
        digest_payload = {"resource_id": resource_id, "outcomes": list(outcomes)}
        tape_sha256 = hashlib.sha256(canonical_json(digest_payload).encode()).hexdigest()
        return ConfirmationTape(
            resource_id,
            world_id,
            baseline_policy,
            candidate_policy,
            replication_index,
            outcomes,
            tape_sha256,
            MappingProxyType(
                {
                    "domain_version": DOMAIN_VERSION,
                    "endpoint_id": "servingsim.robust-energy-latency-win.v1",
                    "observations": CONFIRMATION_OBSERVATIONS_PER_RESOURCE,
                    "draw_id_commitment_sha256": hashlib.sha256(
                        canonical_json([entry.draw_id for entry in entries]).encode()
                    ).hexdigest(),
                }
            ),
        )
