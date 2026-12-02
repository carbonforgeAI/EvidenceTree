"""Thread-safe pilot and proposal-freeze authority for one hidden world."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from types import MappingProxyType

from carbonforge_minilab_host.servingsim.schema import (
    BASELINE_POLICY,
    CANDIDATE_POLICIES,
    DEFAULT_PILOT_QUOTA,
    DOMAIN_VERSION,
    ENERGY_SAVING_MARGIN,
    NULL_WIN_PROBABILITY,
    P95_LATENCY_TOLERANCE,
    PILOT_SCHEMA_VERSION,
    ROBUST_WIN_ENDPOINT_ID,
    FrozenProposal,
    HiddenWorld,
    PilotPolicyRun,
    PilotReceipt,
    PilotRequest,
    ProbeMode,
    PublicRunMeasurements,
    ResponseBank,
    ServingPolicy,
    canonical_confirmation_statement,
    canonical_factor_grid,
    canonical_json,
    canonical_policies,
    intervention_response_class_contract,
)


class ServingSimPilotError(RuntimeError):
    pass


class PilotBudgetExhausted(ServingSimPilotError):
    pass


class RequestIdConflict(ServingSimPilotError):
    pass


class ProposalAlreadyFrozen(ServingSimPilotError):
    pass


class UnknownEvidenceRequest(ServingSimPilotError):
    pass


@dataclass(frozen=True)
class FreezeReceipt:
    proposal_id: str
    proposal_sha256: str
    world_commitment: str
    transcript_sha256: str
    pilot_budget_used: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "schema_version": PILOT_SCHEMA_VERSION,
            "proposal_id": self.proposal_id,
            "proposal_sha256": self.proposal_sha256,
            "world_commitment": self.world_commitment,
            "transcript_sha256": self.transcript_sha256,
            "pilot_budget_used": self.pilot_budget_used,
        }


class ServingSimPilotService:
    """Own pilot ordering, quota, idempotency, transcript, and final freeze.

    The service is provider-agnostic: simulator work is supplied as a complete
    immutable :class:`ResponseBank`.  A controlled request addresses one
    public bank cell.  A target request advances a trusted workload tape but
    exposes only an opaque sample ID and sanitized run measurements.
    """

    def __init__(
        self,
        bank: ResponseBank,
        world: HiddenWorld,
        *,
        pilot_quota: int = DEFAULT_PILOT_QUOTA,
    ):
        if (
            isinstance(pilot_quota, bool)
            or not isinstance(pilot_quota, int)
            or pilot_quota < 1
        ):
            raise ValueError("pilot_quota must be a positive integer")
        if pilot_quota > len(world.pilot_tape):
            raise ValueError("pilot_quota cannot exceed the committed pilot tape length")
        self.bank = bank
        self.world = world
        self.pilot_quota = pilot_quota
        self._lock = threading.RLock()
        self._request_json: dict[str, str] = {}
        self._receipts: list[PilotReceipt] = []
        self._receipt_by_request: dict[str, PilotReceipt] = {}
        self._target_draws_used = 0
        self._budget_used = 0
        self._proposal: FrozenProposal | None = None
        self._freeze_receipt: FreezeReceipt | None = None

    def lab_status(self) -> dict[str, object]:
        """Return only the public vocabulary and current episode state."""

        with self._lock:
            used = self._budget_used
            return {
                "schema_version": PILOT_SCHEMA_VERSION,
                "domain_version": DOMAIN_VERSION,
                "campaign_stage": self.world.stage.value,
                "episode_id": self.world.world_id,
                "world_commitment": self.world.commitment,
                "pilot_budget": {
                    "total": self.pilot_quota,
                    "used": used,
                    "remaining": self.pilot_quota - used,
                },
                "probe_modes": [mode.value for mode in ProbeMode],
                "controlled_factor_grid": [
                    factors.to_dict() for factors in canonical_factor_grid()
                ],
                "controlled_realizations": [0, 1, 2, 3],
                "policies": [policy.to_dict() for policy in canonical_policies()],
                "intervention_response_class_contract": (
                    intervention_response_class_contract()
                ),
                "confirmation_claim_contract": {
                    "endpoint_id": ROBUST_WIN_ENDPOINT_ID,
                    "baseline_policy": BASELINE_POLICY.value,
                    "null": f"q <= {NULL_WIN_PROBABILITY:.2f}",
                    "endpoint_margins": {
                        "energy_reduction_at_least": ENERGY_SAVING_MARGIN,
                        "p95_latency_increase_at_most": P95_LATENCY_TOLERANCE,
                    },
                    "canonical_statements": {
                        policy.value: canonical_confirmation_statement(policy)
                        for policy in CANDIDATE_POLICIES
                    },
                    "rationale_is_optional_and_not_the_formal_claim": True,
                },
                "proposal_frozen": self._proposal is not None,
            }

    status = lab_status

    @staticmethod
    def _public_provenance(
        policy: ServingPolicy, raw_provenance: object
    ) -> dict[str, object]:
        # SimulatorProvenance owns exact validation and can safely expose the
        # pins while withholding trace/stdout hashes that identify a target cell.
        provenance = raw_provenance.to_dict(include_trace=False)  # type: ignore[attr-defined]
        return {**provenance, "policy_id": policy.policy_id.value}

    def run_pilot(self, request: PilotRequest) -> PilotReceipt:
        request_json = canonical_json(request.to_dict())
        with self._lock:
            existing = self._receipt_by_request.get(request.request_id)
            if existing is not None:
                if self._request_json[request.request_id] != request_json:
                    raise RequestIdConflict(
                        "request_id was already used for a different pilot request"
                    )
                return existing
            if self._proposal is not None:
                raise ProposalAlreadyFrozen(
                    "pilot work cannot continue after proposal freeze"
                )
            if self._budget_used + request.budget_units > self.pilot_quota:
                raise PilotBudgetExhausted(
                    f"pilot request needs {request.budget_units} units but only "
                    f"{self.pilot_quota - self._budget_used} remain"
                )

            controlled = request.controlled
            target_sample_id = None
            if request.mode is ProbeMode.CONTROLLED:
                assert controlled is not None
                block_id = controlled.block_id
            else:
                tape_entry = self.world.pilot_tape[self._target_draws_used]
                self._target_draws_used += 1
                block_id = tape_entry.block_id
                target_sample_id = f"target-{self._target_draws_used:04d}"

            sequence = len(self._receipts) + 1
            policy_runs = tuple(
                PilotPolicyRun(
                    raw.policy,
                    PublicRunMeasurements.from_raw(raw),
                    self._public_provenance(raw.policy, raw.provenance),
                )
                for raw in (
                    self.bank.lookup(block_id, policy_id)
                    for policy_id in request.policy_ids
                )
            )
            self._budget_used += request.budget_units
            receipt = PilotReceipt(
                request.request_id,
                f"pilot-{sequence:04d}",
                self.world.commitment,
                sequence,
                self.pilot_quota,
                self._budget_used,
                request.mode,
                controlled,
                target_sample_id,
                policy_runs,
            )
            self._request_json[request.request_id] = request_json
            self._receipts.append(receipt)
            self._receipt_by_request[request.request_id] = receipt
            return receipt

    def get_pilot_transcript(self) -> tuple[PilotReceipt, ...]:
        with self._lock:
            return tuple(self._receipts)

    transcript = get_pilot_transcript

    def transcript_sha256(self) -> str:
        with self._lock:
            payload = [receipt.to_dict() for receipt in self._receipts]
            return hashlib.sha256(canonical_json(payload).encode()).hexdigest()

    def freeze_proposal(self, proposal: FrozenProposal) -> FreezeReceipt:
        proposal_json = canonical_json(proposal.to_dict())
        with self._lock:
            if self._proposal is not None:
                assert self._freeze_receipt is not None
                if canonical_json(self._proposal.to_dict()) != proposal_json:
                    raise ProposalAlreadyFrozen("a different proposal is already frozen")
                return self._freeze_receipt
            known = set(self._receipt_by_request)
            missing = set(proposal.evidence_request_ids) - known
            if missing:
                raise UnknownEvidenceRequest(
                    "proposal cites unknown pilot requests: " + ", ".join(sorted(missing))
                )
            transcript_digest = self.transcript_sha256()
            receipt = FreezeReceipt(
                proposal.proposal_id,
                proposal.digest(),
                self.world.commitment,
                transcript_digest,
                self._budget_used,
            )
            self._proposal = proposal
            self._freeze_receipt = receipt
            return receipt

    @property
    def frozen_proposal(self) -> FrozenProposal | None:
        with self._lock:
            return self._proposal

    def public_state(self) -> MappingProxyType[str, object]:
        """Return a read-only snapshot useful to a thin MCP adapter."""

        return MappingProxyType(
            {
                "status": self.lab_status(),
                "transcript": [
                    receipt.to_dict() for receipt in self.get_pilot_transcript()
                ],
                "freeze": None
                if self._freeze_receipt is None
                else self._freeze_receipt.to_dict(),
            }
        )
