"""Persistent EvidenceTree broker for the official CausalGame campaign.

Each policy arm owns one durable e-LOND run.  Every successful frozen
scenario/trial submission is registered in that online family in the
preregistered order, then evaluated by the pinned upstream 1,000-fleet scorer.
The native result is authoritative benchmark output; the EvidenceTree status
is a separately labelled validation trace and is never treated as a truth
label for the frozen design.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.causalgame.adapter import (
    ADAPTER_SCHEMA_VERSION,
    PROVIDER_ID,
    RNG_POLICY,
    CausalGameStage2Provider,
    FrozenCausalGameSubmission,
    PinnedActionSpaceBackend,
    make_survival_claim,
)
from evidence_tree import ELOND, Claim, EvidenceTree
from evidence_tree.compiler import CompilerPolicy
from evidence_tree.events import write_json_atomic
from evidence_tree.ir import canonical_digest
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)
from evidence_tree.replay import load_snapshot, verify_run

CAMPAIGN_GATE_SCHEMA_VERSION = "evidencetree.causalgame-campaign-gate.v1"
CAMPAIGN_FAMILY_ALPHA = 0.10


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _campaign_claim(
    submission: FrozenCausalGameSubmission, *, task_id: str
) -> Claim:
    """Give each allocated scenario/trial a preregistered scientific identity."""

    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a nonempty string")
    base = make_survival_claim(submission)
    return Claim(
        statement=f"[{task_id}] {base.statement}",
        population=f"{base.population}; preregistered campaign task {task_id}",
        endpoint=base.endpoint,
        estimand=base.estimand,
        hypothesis=base.hypothesis,
        metadata={
            **dict(base.metadata),
            "campaign_task_id": task_id,
            "campaign_gate_schema_version": CAMPAIGN_GATE_SCHEMA_VERSION,
        },
    )


@dataclass(frozen=True)
class CampaignReceipt:
    binding: ResourceBinding
    submission: FrozenCausalGameSubmission
    evaluation: dict[str, Any]
    task_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CAMPAIGN_GATE_SCHEMA_VERSION,
            "provider_id": PROVIDER_ID,
            "task_id": self.task_id,
            "binding": self.binding.to_dict(),
            "submission": self.submission.to_dict(),
            "evaluation": self.evaluation,
        }

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    def observation_id(self, position: int) -> str:
        if isinstance(position, bool) or not isinstance(position, int) or position < 1:
            raise ValueError("observation position must be positive")
        return f"causalgame-campaign-v1:{self.digest()}:{position:04d}"


class CampaignStage2Provider:
    """One task-specific resource with a campaign-unique resource identity."""

    provider_id = PROVIDER_ID
    provider_version = "campaign-1"

    def __init__(
        self,
        *,
        task_id: str,
        submission: FrozenCausalGameSubmission,
        backend: PinnedActionSpaceBackend,
        receipt_dir: str | Path,
    ) -> None:
        self.task_id = task_id
        self.submission = FrozenCausalGameSubmission.from_dict(submission.to_dict())
        self.backend = backend
        self.receipt_dir = Path(receipt_dir).expanduser().resolve()
        self.receipt_dir.mkdir(parents=True, exist_ok=True)
        self.claim = _campaign_claim(self.submission, task_id=task_id)
        identity = canonical_digest(
            {
                "schema": CAMPAIGN_GATE_SCHEMA_VERSION,
                "task_id": task_id,
                "submission_digest": self.submission.digest(),
                "provider_seed_commitment": (
                    backend.provider_evaluation_seed_commitment
                ),
            }
        )
        self.resource_id = f"causalgame/stage2-campaign/{identity[:32]}"
        self._binding: ResourceBinding | None = None

        # Reuse the adapter's pinned measurement/protocol construction.  This
        # helper provider is never reserved or streamed; campaign-specific
        # resource and claim identity are supplied by this wrapper.
        self._plan_builder = CausalGameStage2Provider(
            submission=self.submission,
            backend=backend,
            receipt_dir=self.receipt_dir / "adapter-plan-only",
            inference_mode="integration_diagnostic",
        )

    @property
    def receipt_path(self) -> Path:
        return self.receipt_dir / "campaign-stage2-receipt.json"

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        if Claim.from_dict(claim.to_dict()) != self.claim:
            raise ValueError("campaign provider is bound to another frozen task claim")
        base = self._plan_builder.prepare(self._plan_builder.claim).to_dict()
        base["provider_version"] = self.provider_version
        base["resource_id"] = self.resource_id
        metadata = dict(base["metadata"])
        metadata.update(
            {
                "campaign_task_id": self.task_id,
                "campaign_gate_schema_version": CAMPAIGN_GATE_SCHEMA_VERSION,
                "fixed_seed_truth_or_calibration_claim": False,
            }
        )
        base["metadata"] = metadata
        return ConfirmationPlan.from_dict(base)

    def reserve(self, binding: ResourceBinding) -> None:
        if not isinstance(binding, ResourceBinding):
            raise TypeError("binding must be ResourceBinding")
        if (
            binding.provider_id != self.provider_id
            or binding.resource_id != self.resource_id
        ):
            raise ValueError("binding names another campaign resource")
        if self._binding is not None and self._binding != binding:
            raise RuntimeError("campaign Stage-2 resource is already reserved")
        self.backend.reserve(binding)
        self._binding = binding

    def _record_receipt(self, receipt: CampaignReceipt) -> CampaignReceipt:
        envelope = {"receipt": receipt.to_dict(), "digest": receipt.digest()}
        if self.receipt_path.exists():
            raw = _load_object(self.receipt_path)
            if raw != envelope:
                raise RuntimeError("conflicting campaign Stage-2 receipt")
            return receipt
        write_json_atomic(self.receipt_path, envelope)
        return receipt

    def stream(self, binding: ResourceBinding) -> Iterable[ConfirmationObservation]:
        if self._binding != binding:
            raise ValueError("unknown campaign Stage-2 resource binding")
        evaluation = self.backend.evaluate(binding, self.submission)
        receipt = self._record_receipt(
            CampaignReceipt(
                binding=binding,
                submission=self.submission,
                evaluation=evaluation.to_dict(),
                task_id=self.task_id,
            )
        )
        outcomes = evaluation.outcomes
        for position, outcome in enumerate(outcomes, start=1):
            yield ConfirmationObservation(
                position=position,
                observation_id=receipt.observation_id(position),
                value=float(outcome),
            )

    def load_receipt(self) -> CampaignReceipt:
        raw = _load_object(self.receipt_path)
        receipt_raw = raw.get("receipt")
        if not isinstance(receipt_raw, dict):
            raise ValueError("campaign receipt payload is not an object")
        if receipt_raw.get("schema_version") != CAMPAIGN_GATE_SCHEMA_VERSION:
            raise ValueError("campaign receipt schema mismatch")
        if receipt_raw.get("provider_id") != PROVIDER_ID:
            raise ValueError("campaign receipt provider mismatch")
        receipt = CampaignReceipt(
            binding=ResourceBinding.from_dict(receipt_raw["binding"]),
            submission=FrozenCausalGameSubmission.from_dict(
                receipt_raw["submission"]
            ),
            evaluation=dict(receipt_raw["evaluation"]),
            task_id=str(receipt_raw["task_id"]),
        )
        if raw.get("digest") != receipt.digest():
            raise ValueError("campaign receipt digest mismatch")
        if receipt.binding != self._binding:
            raise ValueError("campaign receipt binding mismatch")
        if receipt.submission != self.submission or receipt.task_id != self.task_id:
            raise ValueError("campaign receipt task or submission mismatch")
        return receipt


def initialize_arm_family(
    root: str | Path,
    *,
    arm: str,
    preregistration_sha256: str,
) -> Path:
    family_root = Path(root).expanduser().resolve()
    run_id = f"causalgame-official-{arm}-e-lond"
    tree = EvidenceTree.create(
        family_root,
        providers=[],
        run_id=run_id,
        procedure=ELOND(CAMPAIGN_FAMILY_ALPHA),
        compiler_policy=CompilerPolicy(betting_strategy="grid_mixture_v1"),
        metadata={
            "benchmark": "CausalGame",
            "arm": arm,
            "campaign": "official-14x3x2",
            "preregistration_sha256": preregistration_sha256,
            "native_score_authoritative": True,
            "evidence_tree_truth_or_calibration_claim": False,
            "rng_policy": RNG_POLICY,
            "adapter_schema_version": ADAPTER_SCHEMA_VERSION,
        },
    )
    tree.close()
    return family_root / run_id


def collect_frozen_submission(
    *,
    family_run_dir: str | Path,
    task_id: str,
    expected_claim_index: int,
    provider: CampaignStage2Provider,
) -> dict[str, Any]:
    """Activate exactly one frozen task in a persistent arm-level family."""

    run_dir = Path(family_run_dir).expanduser().resolve()
    tree = EvidenceTree.resume(run_dir, providers=[provider])
    verification_id = f"v-{expected_claim_index:03d}-{canonical_digest(task_id)[:16]}"
    gate_checks = {
        "evaluation_absent_before_prepare": not provider.backend.evaluation_path.exists(),
        "evaluation_absent_after_prepare": False,
        "evaluation_absent_after_activation": False,
    }
    try:
        existing_claims = tree.claims()
        if len(existing_claims) + 1 != expected_claim_index:
            raise RuntimeError(
                "campaign claim order mismatch: expected index "
                f"{expected_claim_index}, observed next {len(existing_claims) + 1}"
            )
        request = tree.request_verification(
            provider.claim,
            resource_id=provider.resource_id,
            verification_id=verification_id,
        )
        if not request.ok:
            raise RuntimeError(
                "campaign claim did not compile: "
                + repr([item.to_dict() for item in request.diagnostics])
            )
        gate_checks["evaluation_absent_after_prepare"] = (
            not provider.backend.evaluation_path.exists()
        )
        activated = tree.activate(verification_id)
        gate_checks["evaluation_absent_after_activation"] = (
            not provider.backend.evaluation_path.exists()
        )
        if activated.claim_index != expected_claim_index:
            raise RuntimeError("e-LOND claim index differs from campaign order")
        if not all(gate_checks.values()):
            raise RuntimeError(f"campaign gate precondition failed: {gate_checks}")
        status = tree.collect(verification_id)
        claim_status = next(
            item for item in tree.claims() if item.claim_index == expected_claim_index
        )
    finally:
        tree.close()

    receipt = provider.load_receipt()
    evaluation = receipt.evaluation
    outcomes = evaluation.get("outcomes")
    if not isinstance(outcomes, list):
        raise ValueError("campaign receipt outcomes are missing")
    snapshot = load_snapshot(run_dir)
    view = snapshot.verifications[verification_id]
    for observation in view.observations:
        position = int(observation["position"])
        if observation["observation_id"] != receipt.observation_id(position):
            raise ValueError("ledger observation ID differs from campaign receipt")
        if float(observation["value"]) != float(outcomes[position - 1]):
            raise ValueError("ledger observation differs from official outcome sequence")
    replay = verify_run(run_dir)
    native = {
        key: evaluation[key]
        for key in (
            "fleet_size",
            "survived",
            "survival_rate",
            "final_score",
            "victory",
            "victory_threshold",
        )
    }
    if int(native["survived"]) != sum(int(value) for value in outcomes):
        raise ValueError("official native survival count differs from receipt sequence")
    if not math.isclose(
        float(native["survival_rate"]),
        int(native["survived"]) / int(native["fleet_size"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("official native survival rate differs from receipt sequence")
    return {
        "schema_version": CAMPAIGN_GATE_SCHEMA_VERSION,
        "task_id": task_id,
        "verification_id": verification_id,
        "submission_digest": provider.submission.digest(),
        "native": native,
        "evidence_tree": {
            "state": status.state.value,
            "claim_index": status.claim_index,
            "completed_supports_at_activation": claim_status.completed_supports,
            "allocated_alpha": status.allocated_alpha,
            "log_threshold": status.log_threshold,
            "log_e_value": status.log_e_value,
            "observations": status.observations,
            "close_reason": status.close_reason,
            "supported_procedure_status": claim_status.supported,
            "truth_or_calibration_interpretation": False,
        },
        "gate_checks": gate_checks,
        "receipt": {
            "path": str(provider.receipt_path),
            "digest": receipt.digest(),
            "official_sequence_prefix_matches_ledger": True,
            "official_sequence_length": len(outcomes),
            "ledger_prefix_length": len(view.observations),
        },
        "replay": replay,
        "native_score_is_separate_from_evidence_tree_state": True,
        "fixed_seed_fleet_is_not_a_truth_label": True,
    }


def finish_arm_family(
    family_run_dir: str | Path, *, summary: dict[str, Any]
) -> dict[str, Any]:
    run_dir = Path(family_run_dir).expanduser().resolve()
    tree = EvidenceTree.resume(run_dir, providers=[])
    try:
        claims = [item.to_dict() for item in tree.claims()]
        tree.finish(summary)
    except BaseException:
        if not tree.finished:
            tree.close()
        raise
    return {
        "run_dir": str(run_dir),
        "claims": claims,
        "supports": sum(bool(item["supported"]) for item in claims),
        "inconclusives": sum(not bool(item["supported"]) for item in claims),
        "replay": verify_run(run_dir),
    }


__all__ = [
    "CAMPAIGN_FAMILY_ALPHA",
    "CAMPAIGN_GATE_SCHEMA_VERSION",
    "CampaignStage2Provider",
    "collect_frozen_submission",
    "finish_arm_family",
    "initialize_arm_family",
]
