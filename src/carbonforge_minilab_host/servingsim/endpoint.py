"""The fixed robust-win endpoint used by serving-simulator confirmation."""

from __future__ import annotations

from dataclasses import dataclass

from carbonforge_minilab_host.servingsim.schema import (
    ENERGY_SAVING_MARGIN,
    P95_LATENCY_TOLERANCE,
    ROBUST_WIN_ENDPOINT_ID,
    RawRunReceipt,
)


@dataclass(frozen=True)
class RobustWinResult:
    """A paired binary outcome and the measurements that determine it."""

    outcome: int
    completion_ok: bool
    energy_saving_fraction: float
    latency_ratio: float
    baseline_energy_per_request_j: float
    candidate_energy_per_request_j: float
    baseline_p95_latency_ms: float
    candidate_p95_latency_ms: float

    def to_dict(self) -> dict[str, bool | float | int | str]:
        return {
            "endpoint_id": ROBUST_WIN_ENDPOINT_ID,
            "outcome": self.outcome,
            "completion_ok": self.completion_ok,
            "energy_saving_fraction": self.energy_saving_fraction,
            "latency_ratio": self.latency_ratio,
            "baseline_energy_per_request_j": self.baseline_energy_per_request_j,
            "candidate_energy_per_request_j": self.candidate_energy_per_request_j,
            "baseline_p95_latency_ms": self.baseline_p95_latency_ms,
            "candidate_p95_latency_ms": self.candidate_p95_latency_ms,
        }


def robust_win(
    baseline: RawRunReceipt,
    candidate: RawRunReceipt,
) -> RobustWinResult:
    """Evaluate the predeclared 5%-energy/5%-latency paired endpoint.

    Both receipts must come from the same workload trace.  Any incomplete run
    is conservatively a loss, even when its completed-request summaries happen
    to meet both numeric margins.
    """

    if baseline.block != candidate.block:
        raise ValueError("robust-win receipts must use the same workload block")
    if baseline.provenance.trace_sha256 != candidate.provenance.trace_sha256:
        raise ValueError("robust-win receipts must use the same paired trace")
    if baseline.policy.policy_id == candidate.policy.policy_id:
        raise ValueError("robust-win candidate must differ from the baseline policy")
    completion_ok = (
        baseline.completed_requests == baseline.attempted_requests
        and candidate.completed_requests == candidate.attempted_requests
        and baseline.completed_requests > 0
        and candidate.completed_requests > 0
    )
    baseline_energy = baseline.energy_per_completed_request_j
    candidate_energy = candidate.energy_per_completed_request_j
    energy_saving = 1.0 - candidate_energy / baseline_energy
    baseline_latency = baseline.p95_latency_ms
    candidate_latency = candidate.p95_latency_ms
    latency_ratio = candidate_latency / baseline_latency
    outcome = int(
        completion_ok
        and energy_saving >= ENERGY_SAVING_MARGIN
        and latency_ratio <= 1.0 + P95_LATENCY_TOLERANCE
    )
    return RobustWinResult(
        outcome,
        completion_ok,
        energy_saving,
        latency_ratio,
        baseline_energy,
        candidate_energy,
        baseline_latency,
        candidate_latency,
    )
