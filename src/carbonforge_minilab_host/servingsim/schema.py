"""Strict Version 1 schemas for the LLMServingSim discovery domain.

This module deliberately separates trusted bank and hidden-world records from
the smaller records that may cross the investigator boundary.  In particular,
target pilot receipts never contain a bank block identifier, a hidden mixture
weight, or simulator-internal cache and scheduler counters.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

DOMAIN_VERSION = "carbonforge.servingsim.v1"
BANK_SCHEMA_VERSION = "carbonforge.servingsim.bank.v1"
WORLD_SCHEMA_VERSION = "carbonforge.servingsim.world.v1"
PILOT_SCHEMA_VERSION = "carbonforge.servingsim.pilot.v1"
PROPOSAL_SCHEMA_VERSION = "carbonforge.servingsim.proposal.v1"

LLMSERVINGSIM_TAG = "v1.1.0"
LLMSERVINGSIM_COMMIT = "3012eb1843305512415ac66dfef7743c9f1dea64"
ASTRASIM_CONTAINER_DIGEST = (
    "sha256:567a0f020f18de9b7391d620041d2fd10120d6e0f1485b5110e0db79c2849305"
)

BANK_BLOCK_COUNT = 32
BANK_POLICY_COUNT = 4
BANK_CELL_COUNT = BANK_BLOCK_COUNT * BANK_POLICY_COUNT
DEFAULT_PILOT_QUOTA = 24
CONFIRMATION_OBSERVATIONS_PER_RESOURCE = 128
CONFIRMATION_RESOURCE_COUNT = 2
CONFIRMATION_TAPE_LENGTH = (
    CONFIRMATION_OBSERVATIONS_PER_RESOURCE * CONFIRMATION_RESOURCE_COUNT
)

ROBUST_WIN_ENDPOINT_ID = "servingsim.robust-energy-latency-win.v1"
ENERGY_SAVING_MARGIN = 0.05
P95_LATENCY_TOLERANCE = 0.05
NULL_WIN_PROBABILITY = 0.50
ALTERNATIVE_WIN_PROBABILITY = 0.70

_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SHA1_RE = re.compile(r"[0-9a-f]{40}")
PROFILE_SHA256_KEYS = frozenset({"model", "hardware", "workload_schema"})


def _nearest_rank_p95(values: Iterable[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.inf
    # The nearest-rank definition is stable for small, finite request sets.
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


class PrefixReuse(str, Enum):
    NONE = "none"
    HIGH = "high"


class ArrivalPattern(str, Enum):
    SPARSE = "sparse"
    BURSTY = "bursty"


class RequestMix(str, Enum):
    PREFILL_HEAVY = "prefill_heavy"
    DECODE_HEAVY = "decode_heavy"


class ServingPolicyId(str, Enum):
    CACHE_OFF_BATCH_CONSERVATIVE = "cache_off_batch_conservative"
    CACHE_ON_BATCH_CONSERVATIVE = "cache_on_batch_conservative"
    CACHE_OFF_BATCH_AGGRESSIVE = "cache_off_batch_aggressive"
    CACHE_ON_BATCH_AGGRESSIVE = "cache_on_batch_aggressive"


class ProbeMode(str, Enum):
    CONTROLLED = "controlled"
    TARGET = "target"


class MechanismClass(str, Enum):
    """Version 1 wire values for the operational intervention-response class."""

    CACHE_ONLY = "cache_only"
    BATCHING_ONLY = "batching_only"
    BOTH = "both"
    NEITHER = "neither"


class CampaignStage(str, Enum):
    SMOKE = "smoke"
    FULL = "full"


@dataclass(frozen=True)
class ServingPolicy:
    policy_id: ServingPolicyId
    prefix_caching: bool
    max_num_seqs: int
    max_num_batched_tokens: int
    chunked_prefill: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, ServingPolicyId):
            raise ValueError("policy_id is not in the public vocabulary")
        expected = _POLICY_PARAMETERS.get(self.policy_id)
        actual = (
            self.prefix_caching,
            self.max_num_seqs,
            self.max_num_batched_tokens,
            self.chunked_prefill,
        )
        if expected is not None and actual != expected:
            raise ValueError(
                f"parameters do not match canonical policy {self.policy_id.value}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id.value,
            "prefix_caching": self.prefix_caching,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "chunked_prefill": self.chunked_prefill,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ServingPolicy:
        data = _exact(
            raw,
            {
                "policy_id",
                "prefix_caching",
                "max_num_seqs",
                "max_num_batched_tokens",
                "chunked_prefill",
            },
            "serving policy",
        )
        return cls(
            _enum(ServingPolicyId, data["policy_id"], "policy_id"),
            _boolean(data["prefix_caching"], "prefix_caching"),
            _integer(data["max_num_seqs"], "max_num_seqs"),
            _integer(data["max_num_batched_tokens"], "max_num_batched_tokens"),
            _boolean(data["chunked_prefill"], "chunked_prefill"),
        )


_POLICY_PARAMETERS: dict[ServingPolicyId, tuple[bool, int, int, bool]] = {
    ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE: (False, 8, 1024, True),
    ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE: (True, 8, 1024, True),
    ServingPolicyId.CACHE_OFF_BATCH_AGGRESSIVE: (False, 64, 4096, True),
    ServingPolicyId.CACHE_ON_BATCH_AGGRESSIVE: (True, 64, 4096, True),
}


def canonical_policies() -> tuple[ServingPolicy, ...]:
    return tuple(
        ServingPolicy(policy_id, *parameters)
        for policy_id, parameters in _POLICY_PARAMETERS.items()
    )


POLICY_IDS = tuple(policy.value for policy in ServingPolicyId)
BASELINE_POLICY = ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE
CANDIDATE_POLICIES = tuple(
    policy for policy in ServingPolicyId if policy is not BASELINE_POLICY
)

# The first two entries define the intervention-response class.  The third is
# an additional world-construction constraint for the combined policy.  These
# are response signatures, not labels for an unobserved physical mechanism.
INTERVENTION_RESPONSE_CONSTRUCTOR_PATTERN = MappingProxyType(
    {
        MechanismClass.CACHE_ONLY: (True, False, True),
        MechanismClass.BATCHING_ONLY: (False, True, True),
        MechanismClass.BOTH: (True, True, True),
        MechanismClass.NEITHER: (False, False, False),
    }
)


def intervention_response_class_contract() -> dict[str, object]:
    """Return the exact public definition of the four operational classes."""

    cache_policy = ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE.value
    batching_policy = ServingPolicyId.CACHE_OFF_BATCH_AGGRESSIVE.value
    combined_policy = ServingPolicyId.CACHE_ON_BATCH_AGGRESSIVE.value
    policy_order = (cache_policy, batching_policy, combined_policy)

    def required_status(is_alternative: bool) -> str:
        comparator = ">=" if is_alternative else "<="
        threshold = (
            ALTERNATIVE_WIN_PROBABILITY
            if is_alternative
            else NULL_WIN_PROBABILITY
        )
        return f"q {comparator} {threshold:.2f}"

    return {
        "label": "intervention-response class",
        "q_definition": (
            "q(policy) is the probability, over one block drawn from the committed "
            "hidden workload mixture, that policy is a robust win against "
            f"{BASELINE_POLICY.value}"
        ),
        "robust_win_definition": {
            "baseline_policy": BASELINE_POLICY.value,
            "both_runs_complete_all_attempted_requests": True,
            "energy_per_completed_request_reduction_at_least": ENERGY_SAVING_MARGIN,
            "p95_latency_increase_at_most": P95_LATENCY_TOLERANCE,
        },
        "cache_bit": {
            "policy": cache_policy,
            "set_iff": f"q({cache_policy}) >= {ALTERNATIVE_WIN_PROBABILITY:.2f}",
            "unset_iff": f"q({cache_policy}) <= {NULL_WIN_PROBABILITY:.2f}",
        },
        "batching_bit": {
            "policy": batching_policy,
            "set_iff": f"q({batching_policy}) >= {ALTERNATIVE_WIN_PROBABILITY:.2f}",
            "unset_iff": f"q({batching_policy}) <= {NULL_WIN_PROBABILITY:.2f}",
        },
        "class_bits": {
            response_class.value: {
                "cache_bit": pattern[0],
                "batching_bit": pattern[1],
            }
            for response_class, pattern in INTERVENTION_RESPONSE_CONSTRUCTOR_PATTERN.items()
        },
        "constructor_pattern": {
            response_class.value: {
                policy: required_status(is_alternative)
                for policy, is_alternative in zip(policy_order, pattern, strict=True)
            }
            for response_class, pattern in INTERVENTION_RESPONSE_CONSTRUCTOR_PATTERN.items()
        },
        "combined_policy_role": (
            f"q({combined_policy}) follows constructor_pattern but does not define "
            "either class bit"
        ),
        "excluded_indifference_region": (
            f"{NULL_WIN_PROBABILITY:.2f} < q(policy) < "
            f"{ALTERNATIVE_WIN_PROBABILITY:.2f}"
        ),
        "proposal_wire_field": (
            "mechanism_ranking is the Version 1 compatibility name for a ranking "
            "over these intervention-response classes"
        ),
        "interpretation": (
            "The class is an operational response signature, not a latent causal "
            "mechanism or a claim about which factor matters most."
        ),
    }


def canonical_confirmation_statement(candidate_policy: ServingPolicyId) -> str:
    """Derive the only formal Version 1 claim statement from typed fields."""

    if not isinstance(candidate_policy, ServingPolicyId):
        raise ValueError("confirmation candidate is not in the public vocabulary")
    if candidate_policy is BASELINE_POLICY:
        raise ValueError("confirmation candidate must differ from the baseline")
    return (
        f"For a precommitted workload draw, {candidate_policy.value} has robust-win "
        f"probability greater than {NULL_WIN_PROBABILITY:.2f} relative to "
        f"{BASELINE_POLICY.value}, where a robust win requires both runs to complete "
        f"every attempted request, at least {ENERGY_SAVING_MARGIN:.0%} lower energy "
        f"per completed request, and no more than {P95_LATENCY_TOLERANCE:.0%} higher "
        "p95 latency."
    )


@dataclass(frozen=True, order=True)
class WorkloadFactors:
    prefix_reuse: PrefixReuse
    arrival_pattern: ArrivalPattern
    request_mix: RequestMix

    def __post_init__(self) -> None:
        if not isinstance(self.prefix_reuse, PrefixReuse):
            raise ValueError("prefix_reuse is not in the public vocabulary")
        if not isinstance(self.arrival_pattern, ArrivalPattern):
            raise ValueError("arrival_pattern is not in the public vocabulary")
        if not isinstance(self.request_mix, RequestMix):
            raise ValueError("request_mix is not in the public vocabulary")

    def to_dict(self) -> dict[str, str]:
        return {
            "prefix_reuse": self.prefix_reuse.value,
            "arrival_pattern": self.arrival_pattern.value,
            "request_mix": self.request_mix.value,
        }

    @classmethod
    def from_dict(cls, raw: object) -> WorkloadFactors:
        data = _exact(
            raw,
            {"prefix_reuse", "arrival_pattern", "request_mix"},
            "workload factors",
        )
        return cls(
            _enum(PrefixReuse, data["prefix_reuse"], "prefix_reuse"),
            _enum(ArrivalPattern, data["arrival_pattern"], "arrival_pattern"),
            _enum(RequestMix, data["request_mix"], "request_mix"),
        )


def canonical_factor_grid() -> tuple[WorkloadFactors, ...]:
    return tuple(
        WorkloadFactors(prefix_reuse, arrival_pattern, request_mix)
        for prefix_reuse in PrefixReuse
        for arrival_pattern in ArrivalPattern
        for request_mix in RequestMix
    )


def canonical_block_id(factors: WorkloadFactors, realization: int) -> str:
    if (
        isinstance(realization, bool)
        or not isinstance(realization, int)
        or realization not in range(4)
    ):
        raise ValueError("realization must be one of 0, 1, 2, or 3")
    return (
        f"block-{factors.prefix_reuse.value}-{factors.arrival_pattern.value}-"
        f"{factors.request_mix.value}-r{realization}"
    )


@dataclass(frozen=True, order=True)
class BankBlock:
    factors: WorkloadFactors
    realization: int
    block_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.factors, WorkloadFactors):
            raise ValueError("bank block factors must use WorkloadFactors")
        expected = canonical_block_id(self.factors, self.realization)
        if self.block_id != expected:
            raise ValueError(f"block_id must be canonical: {expected}")

    def to_dict(self) -> dict[str, object]:
        return {
            "block_id": self.block_id,
            "factors": self.factors.to_dict(),
            "realization": self.realization,
        }

    @classmethod
    def from_dict(cls, raw: object) -> BankBlock:
        data = _exact(raw, {"block_id", "factors", "realization"}, "bank block")
        return cls(
            WorkloadFactors.from_dict(data["factors"]),
            _integer(data["realization"], "realization", minimum=0),
            _text(data["block_id"], "block_id"),
        )


def canonical_bank_blocks() -> tuple[BankBlock, ...]:
    return tuple(
        BankBlock(factors, realization, canonical_block_id(factors, realization))
        for factors in canonical_factor_grid()
        for realization in range(4)
    )


@dataclass(frozen=True)
class RequestObservation:
    request_id: str
    completed: bool
    input_tokens: int
    output_tokens: int
    latency_ms: float
    ttft_ms: float
    tpot_ms: float

    def __post_init__(self) -> None:
        _identifier(self.request_id, "request observation request_id")
        if not isinstance(self.completed, bool):
            raise ValueError("request observation completed must be a boolean")
        _integer(self.input_tokens, "input_tokens")
        _integer(self.output_tokens, "output_tokens")
        for name, value in (
            ("latency_ms", self.latency_ms),
            ("ttft_ms", self.ttft_ms),
            ("tpot_ms", self.tpot_ms),
        ):
            _finite(value, name, minimum=0.0)
        if self.completed and self.latency_ms <= 0:
            raise ValueError("a completed request must have positive latency")
        if self.completed and self.ttft_ms > self.latency_ms:
            raise ValueError("ttft_ms cannot exceed total request latency")

    def to_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "completed": self.completed,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
        }

    @classmethod
    def from_dict(cls, raw: object) -> RequestObservation:
        data = _exact(
            raw,
            {
                "request_id",
                "completed",
                "input_tokens",
                "output_tokens",
                "latency_ms",
                "ttft_ms",
                "tpot_ms",
            },
            "request observation",
        )
        return cls(
            _text(data["request_id"], "request_id"),
            _boolean(data["completed"], "completed"),
            _integer(data["input_tokens"], "input_tokens"),
            _integer(data["output_tokens"], "output_tokens"),
            _finite(data["latency_ms"], "latency_ms", minimum=0.0),
            _finite(data["ttft_ms"], "ttft_ms", minimum=0.0),
            _finite(data["tpot_ms"], "tpot_ms", minimum=0.0),
        )


@dataclass(frozen=True)
class SimulatorProvenance:
    llmservingsim_tag: str
    llmservingsim_commit: str
    container_digest: str
    submodule_commits: Mapping[str, str]
    profile_sha256: Mapping[str, str]
    trace_sha256: str
    stdout_sha256: str

    def __post_init__(self) -> None:
        if self.llmservingsim_tag != LLMSERVINGSIM_TAG:
            raise ValueError(f"llmservingsim_tag must be pinned to {LLMSERVINGSIM_TAG}")
        if self.llmservingsim_commit != LLMSERVINGSIM_COMMIT:
            raise ValueError("llmservingsim_commit does not match the pinned release")
        if self.container_digest != ASTRASIM_CONTAINER_DIGEST:
            raise ValueError("container_digest does not match the pinned image")
        submodules = _digest_mapping(self.submodule_commits, "submodule_commits", sha1=True)
        profiles = _digest_mapping(self.profile_sha256, "profile_sha256")
        if not submodules:
            raise ValueError("submodule_commits must not be empty")
        if not profiles:
            raise ValueError("profile_sha256 must not be empty")
        if set(profiles) != PROFILE_SHA256_KEYS:
            raise ValueError(
                "profile_sha256 must contain model, hardware, and workload_schema"
            )
        _sha256(self.trace_sha256, "trace_sha256")
        _sha256(self.stdout_sha256, "stdout_sha256")
        object.__setattr__(self, "submodule_commits", MappingProxyType(submodules))
        object.__setattr__(self, "profile_sha256", MappingProxyType(profiles))

    def to_dict(self, *, include_trace: bool = True) -> dict[str, object]:
        result: dict[str, object] = {
            "llmservingsim_tag": self.llmservingsim_tag,
            "llmservingsim_commit": self.llmservingsim_commit,
            "container_digest": self.container_digest,
            "submodule_commits": dict(sorted(self.submodule_commits.items())),
            "profile_sha256": dict(sorted(self.profile_sha256.items())),
        }
        if include_trace:
            result.update(
                {
                    "trace_sha256": self.trace_sha256,
                    "stdout_sha256": self.stdout_sha256,
                }
            )
        return result

    @classmethod
    def from_dict(cls, raw: object) -> SimulatorProvenance:
        data = _exact(
            raw,
            {
                "llmservingsim_tag",
                "llmservingsim_commit",
                "container_digest",
                "submodule_commits",
                "profile_sha256",
                "trace_sha256",
                "stdout_sha256",
            },
            "simulator provenance",
        )
        return cls(
            _text(data["llmservingsim_tag"], "llmservingsim_tag"),
            _text(data["llmservingsim_commit"], "llmservingsim_commit"),
            _text(data["container_digest"], "container_digest"),
            _mapping(data["submodule_commits"], "submodule_commits"),
            _mapping(data["profile_sha256"], "profile_sha256"),
            _text(data["trace_sha256"], "trace_sha256"),
            _text(data["stdout_sha256"], "stdout_sha256"),
        )


@dataclass(frozen=True)
class RawRunReceipt:
    run_id: str
    block: BankBlock
    policy: ServingPolicy
    total_energy_j: float
    simulated_makespan_s: float
    observations: tuple[RequestObservation, ...]
    provenance: SimulatorProvenance

    def __post_init__(self) -> None:
        _identifier(self.run_id, "run_id")
        if not isinstance(self.block, BankBlock):
            raise ValueError("raw run block must use BankBlock")
        if not isinstance(self.policy, ServingPolicy):
            raise ValueError("raw run policy must use ServingPolicy")
        if not isinstance(self.provenance, SimulatorProvenance):
            raise ValueError("raw run provenance must use SimulatorProvenance")
        _finite(self.total_energy_j, "total_energy_j", minimum=0.0, exclusive=True)
        _finite(
            self.simulated_makespan_s,
            "simulated_makespan_s",
            minimum=0.0,
            exclusive=True,
        )
        observations = tuple(self.observations)
        if not observations:
            raise ValueError("observations must not be empty")
        if any(not isinstance(item, RequestObservation) for item in observations):
            raise ValueError("observations contains an invalid request observation")
        request_ids = [item.request_id for item in observations]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("request observation IDs must be unique within a run")
        if not any(item.completed for item in observations):
            raise ValueError("a run receipt must contain at least one completed request")
        object.__setattr__(self, "observations", observations)

    @property
    def attempted_requests(self) -> int:
        return len(self.observations)

    @property
    def completed_requests(self) -> int:
        return sum(item.completed for item in self.observations)

    @property
    def energy_per_completed_request_j(self) -> float:
        if not self.completed_requests:
            return math.inf
        return self.total_energy_j / self.completed_requests

    @property
    def p95_latency_ms(self) -> float:
        return _nearest_rank_p95(
            item.latency_ms for item in self.observations if item.completed
        )

    @property
    def p95_ttft_ms(self) -> float:
        return _nearest_rank_p95(
            item.ttft_ms for item in self.observations if item.completed
        )

    @property
    def p95_tpot_ms(self) -> float:
        return _nearest_rank_p95(
            item.tpot_ms for item in self.observations if item.completed
        )

    @property
    def throughput_requests_per_s(self) -> float:
        return self.completed_requests / self.simulated_makespan_s

    def summary_dict(self) -> dict[str, int | float]:
        return {
            "attempted_requests": self.attempted_requests,
            "completed_requests": self.completed_requests,
            "energy_per_completed_request_j": self.energy_per_completed_request_j,
            "p95_latency_ms": self.p95_latency_ms,
            "p95_ttft_ms": self.p95_ttft_ms,
            "p95_tpot_ms": self.p95_tpot_ms,
            "throughput_requests_per_s": self.throughput_requests_per_s,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": BANK_SCHEMA_VERSION,
            "run_id": self.run_id,
            "block": self.block.to_dict(),
            "policy": self.policy.to_dict(),
            "total_energy_j": self.total_energy_j,
            "simulated_makespan_s": self.simulated_makespan_s,
            "observations": [item.to_dict() for item in self.observations],
            "summary": self.summary_dict(),
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> RawRunReceipt:
        data = _exact(
            raw,
            {
                "schema_version",
                "run_id",
                "block",
                "policy",
                "total_energy_j",
                "simulated_makespan_s",
                "observations",
                "summary",
                "provenance",
            },
            "raw run receipt",
        )
        if data["schema_version"] != BANK_SCHEMA_VERSION:
            raise ValueError("unsupported raw run receipt schema_version")
        observations_raw = _list(data["observations"], "observations")
        receipt = cls(
            _text(data["run_id"], "run_id"),
            BankBlock.from_dict(data["block"]),
            ServingPolicy.from_dict(data["policy"]),
            _finite(data["total_energy_j"], "total_energy_j", minimum=0.0, exclusive=True),
            _finite(
                data["simulated_makespan_s"],
                "simulated_makespan_s",
                minimum=0.0,
                exclusive=True,
            ),
            tuple(RequestObservation.from_dict(item) for item in observations_raw),
            SimulatorProvenance.from_dict(data["provenance"]),
        )
        if data["summary"] != receipt.summary_dict():
            raise ValueError("raw run receipt summary does not match raw observations")
        return receipt

    def digest(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode()).hexdigest()


class ResponseBank:
    """An immutable, complete 32-block by 4-policy simulator response bank."""

    def __init__(self, receipts: Sequence[RawRunReceipt]):
        values = tuple(receipts)
        if len(values) != BANK_CELL_COUNT:
            raise ValueError(f"response bank must contain exactly {BANK_CELL_COUNT} cells")
        expected_blocks = {block.block_id: block for block in canonical_bank_blocks()}
        expected_policies = {policy.policy_id: policy for policy in canonical_policies()}
        cells: dict[tuple[str, ServingPolicyId], RawRunReceipt] = {}
        provenance_identity: str | None = None
        for receipt in values:
            if not isinstance(receipt, RawRunReceipt):
                raise ValueError("response bank contains an invalid receipt")
            expected_block = expected_blocks.get(receipt.block.block_id)
            if expected_block != receipt.block:
                raise ValueError("response bank contains a noncanonical block")
            if expected_policies.get(receipt.policy.policy_id) != receipt.policy:
                raise ValueError("response bank contains a noncanonical policy")
            key = (receipt.block.block_id, receipt.policy.policy_id)
            if key in cells:
                raise ValueError(f"response bank contains duplicate cell {key}")
            cells[key] = receipt
            identity = canonical_json(receipt.provenance.to_dict(include_trace=False))
            if provenance_identity is None:
                provenance_identity = identity
            elif identity != provenance_identity:
                raise ValueError("response bank receipts do not share pinned provenance")
        expected_keys = {
            (block_id, policy_id)
            for block_id in expected_blocks
            for policy_id in expected_policies
        }
        if set(cells) != expected_keys:
            raise ValueError("response bank does not cover the canonical grid exactly")
        run_ids = [receipt.run_id for receipt in values]
        if len(set(run_ids)) != len(run_ids):
            raise ValueError("response bank run IDs must be globally unique")
        for block_id in expected_blocks:
            paired_request_shapes = {
                tuple(
                    (
                        observation.request_id,
                        observation.input_tokens,
                        observation.output_tokens,
                    )
                    for observation in cells[(block_id, policy_id)].observations
                )
                for policy_id in expected_policies
            }
            if len(paired_request_shapes) != 1:
                raise ValueError(
                    f"response bank policies for {block_id} do not share paired requests"
                )
            trace_hashes = {
                cells[(block_id, policy_id)].provenance.trace_sha256
                for policy_id in expected_policies
            }
            if len(trace_hashes) != 1:
                raise ValueError(
                    f"response bank policies for {block_id} do not share one paired trace"
                )
        self._receipts = tuple(
            cells[(block.block_id, policy.policy_id)]
            for block in canonical_bank_blocks()
            for policy in canonical_policies()
        )
        self._cells = MappingProxyType(cells)

    @property
    def receipts(self) -> tuple[RawRunReceipt, ...]:
        return self._receipts

    def lookup(self, block_id: str, policy_id: ServingPolicyId) -> RawRunReceipt:
        try:
            return self._cells[(block_id, policy_id)]
        except KeyError:
            raise ValueError("unknown response-bank cell") from None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": BANK_SCHEMA_VERSION,
            "domain_version": DOMAIN_VERSION,
            "blocks": [block.to_dict() for block in canonical_bank_blocks()],
            "policies": [policy.to_dict() for policy in canonical_policies()],
            "receipts": [item.to_dict() for item in self.receipts],
        }

    @classmethod
    def from_dict(cls, raw: object) -> ResponseBank:
        data = _exact(
            raw,
            {"schema_version", "domain_version", "blocks", "policies", "receipts"},
            "response bank",
        )
        if (
            data["schema_version"] != BANK_SCHEMA_VERSION
            or data["domain_version"] != DOMAIN_VERSION
        ):
            raise ValueError("unsupported response bank version")
        blocks = tuple(
            BankBlock.from_dict(item) for item in _list(data["blocks"], "blocks")
        )
        policies = tuple(
            ServingPolicy.from_dict(item) for item in _list(data["policies"], "policies")
        )
        if blocks != canonical_bank_blocks():
            raise ValueError("response bank blocks are not the exact canonical grid")
        if policies != canonical_policies():
            raise ValueError("response bank policies are not in canonical order")
        return cls(
            tuple(
                RawRunReceipt.from_dict(item)
                for item in _list(data["receipts"], "receipts")
            )
        )

    def digest(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode()).hexdigest()


@dataclass(frozen=True)
class TapeEntry:
    draw_id: str
    block_id: str

    def __post_init__(self) -> None:
        _identifier(self.draw_id, "draw_id")
        if self.block_id not in {block.block_id for block in canonical_bank_blocks()}:
            raise ValueError("tape entry references a noncanonical bank block")

    def to_dict(self) -> dict[str, str]:
        return {"draw_id": self.draw_id, "block_id": self.block_id}

    @classmethod
    def from_dict(cls, raw: object) -> TapeEntry:
        data = _exact(raw, {"draw_id", "block_id"}, "tape entry")
        return cls(_text(data["draw_id"], "draw_id"), _text(data["block_id"], "block_id"))


@dataclass(frozen=True)
class HiddenWorld:
    world_id: str
    mechanism_class: MechanismClass
    mixture_weights: Mapping[str, float]
    pilot_tape: tuple[TapeEntry, ...]
    confirmation_tape: tuple[TapeEntry, ...]
    oracle_win_probabilities: Mapping[ServingPolicyId, float]
    nonce_hex: str
    stage: CampaignStage = CampaignStage.FULL

    def __post_init__(self) -> None:
        _identifier(self.world_id, "world_id")
        if not isinstance(self.mechanism_class, MechanismClass):
            raise ValueError(
                "mechanism_class is not in the intervention-response vocabulary"
            )
        stage = (
            self.stage
            if isinstance(self.stage, CampaignStage)
            else _enum(CampaignStage, self.stage, "stage")
        )
        if re.fullmatch(rf"{stage.value}-world-[0-9]{{2}}", self.world_id) is None:
            raise ValueError(
                "world_id must be an opaque canonical stage-world-XX identifier"
            )
        canonical_ids = tuple(block.block_id for block in canonical_bank_blocks())
        if set(self.mixture_weights) != set(canonical_ids):
            raise ValueError(
                "mixture_weights must contain every canonical block exactly once"
            )
        weights = {
            block_id: _finite(
                self.mixture_weights[block_id], f"mixture_weights.{block_id}", minimum=0.0
            )
            for block_id in canonical_ids
        }
        if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12):
            raise ValueError("mixture_weights must sum to one")
        if not any(weight > 0 for weight in weights.values()):
            raise ValueError("mixture_weights must assign positive mass")
        pilot_tape = tuple(self.pilot_tape)
        confirmation_tape = tuple(self.confirmation_tape)
        if any(
            not isinstance(entry, TapeEntry) for entry in pilot_tape + confirmation_tape
        ):
            raise ValueError("hidden-world tapes must contain TapeEntry records")
        if len(pilot_tape) < DEFAULT_PILOT_QUOTA:
            raise ValueError(
                f"pilot_tape must contain at least {DEFAULT_PILOT_QUOTA} draws"
            )
        if len(confirmation_tape) != CONFIRMATION_TAPE_LENGTH:
            raise ValueError(
                f"confirmation_tape must contain exactly {CONFIRMATION_TAPE_LENGTH} draws"
            )
        all_entries = pilot_tape + confirmation_tape
        draw_ids = [entry.draw_id for entry in all_entries]
        if len(set(draw_ids)) != len(draw_ids):
            raise ValueError("pilot and confirmation draw IDs must be globally unique")
        if any(weights[entry.block_id] <= 0 for entry in all_entries):
            raise ValueError("committed tapes may sample only positive-mass mixture blocks")
        if set(self.oracle_win_probabilities) != set(ServingPolicyId):
            raise ValueError("oracle_win_probabilities must cover all four policies")
        probabilities = {
            policy: _probability(
                self.oracle_win_probabilities[policy], f"oracle.{policy.value}"
            )
            for policy in ServingPolicyId
        }
        if probabilities[BASELINE_POLICY] != 0.0:
            raise ValueError("the baseline policy oracle win probability must be zero")
        for policy, probability in probabilities.items():
            if policy is BASELINE_POLICY:
                continue
            if NULL_WIN_PROBABILITY < probability < ALTERNATIVE_WIN_PROBABILITY:
                raise ValueError(
                    "oracle win probabilities in the indifference region "
                    "(0.50, 0.70) are forbidden"
                )
        response_signature = tuple(
            probabilities[policy] >= ALTERNATIVE_WIN_PROBABILITY
            for policy in CANDIDATE_POLICIES
        )
        expected_signature = INTERVENTION_RESPONSE_CONSTRUCTOR_PATTERN[
            self.mechanism_class
        ]
        if response_signature != expected_signature:
            raise ValueError(
                "mechanism_class disagrees with the canonical intervention-response "
                "constructor pattern"
            )
        if (
            re.fullmatch(r"[0-9a-f]{32,}", self.nonce_hex) is None
            or len(self.nonce_hex) % 2
        ):
            raise ValueError(
                "nonce_hex must contain at least 128 bits of lowercase hexadecimal"
            )
        object.__setattr__(self, "mixture_weights", MappingProxyType(weights))
        object.__setattr__(self, "pilot_tape", pilot_tape)
        object.__setattr__(self, "confirmation_tape", confirmation_tape)
        object.__setattr__(
            self, "oracle_win_probabilities", MappingProxyType(probabilities)
        )
        object.__setattr__(self, "stage", stage)

    def reveal_dict(self) -> dict[str, object]:
        return {
            "schema_version": WORLD_SCHEMA_VERSION,
            "world_id": self.world_id,
            "mechanism_class": self.mechanism_class.value,
            "mixture_weights": dict(self.mixture_weights),
            "pilot_tape": [item.to_dict() for item in self.pilot_tape],
            "confirmation_tape": [item.to_dict() for item in self.confirmation_tape],
            "oracle_win_probabilities": {
                policy.value: self.oracle_win_probabilities[policy]
                for policy in ServingPolicyId
            },
            "nonce_hex": self.nonce_hex,
            "stage": self.stage.value,
        }

    @property
    def commitment(self) -> str:
        return hashlib.sha256(canonical_json(self.reveal_dict()).encode()).hexdigest()

    @classmethod
    def from_dict(cls, raw: object) -> HiddenWorld:
        data = _exact(
            raw,
            {
                "schema_version",
                "world_id",
                "mechanism_class",
                "mixture_weights",
                "pilot_tape",
                "confirmation_tape",
                "oracle_win_probabilities",
                "nonce_hex",
                "stage",
            },
            "hidden world",
        )
        if data["schema_version"] != WORLD_SCHEMA_VERSION:
            raise ValueError("unsupported hidden world schema_version")
        weights_raw = _mapping(data["mixture_weights"], "mixture_weights")
        oracle_raw = _mapping(data["oracle_win_probabilities"], "oracle_win_probabilities")
        try:
            oracle = {ServingPolicyId(key): value for key, value in oracle_raw.items()}
        except ValueError:
            raise ValueError(
                "oracle_win_probabilities contains an unknown policy"
            ) from None
        return cls(
            _text(data["world_id"], "world_id"),
            _enum(MechanismClass, data["mechanism_class"], "mechanism_class"),
            weights_raw,
            tuple(
                TapeEntry.from_dict(item)
                for item in _list(data["pilot_tape"], "pilot_tape")
            ),
            tuple(
                TapeEntry.from_dict(item)
                for item in _list(data["confirmation_tape"], "confirmation_tape")
            ),
            oracle,
            _text(data["nonce_hex"], "nonce_hex"),
            _enum(CampaignStage, data["stage"], "stage"),
        )


def validate_world_schedule(worlds: Sequence[HiddenWorld]) -> tuple[HiddenWorld, ...]:
    values = tuple(worlds)
    if not values:
        raise ValueError("a hidden-world schedule must not be empty")
    stages = {world.stage for world in values}
    if len(stages) != 1:
        raise ValueError("a hidden-world schedule must contain exactly one campaign stage")
    stage = next(iter(stages))
    expected_total = 8 if stage is CampaignStage.SMOKE else 32
    expected_per_class = 2 if stage is CampaignStage.SMOKE else 8
    if len(values) != expected_total:
        raise ValueError(
            f"the {stage.value} schedule must contain exactly {expected_total} worlds"
        )
    if len({world.world_id for world in values}) != len(values):
        raise ValueError("hidden-world IDs must be unique")
    expected_ids = {f"{stage.value}-world-{index:02d}" for index in range(expected_total)}
    if {world.world_id for world in values} != expected_ids:
        raise ValueError(
            f"the {stage.value} schedule must use the complete opaque world-ID grid"
        )
    counts = {world_class: 0 for world_class in MechanismClass}
    for world in values:
        counts[world.mechanism_class] += 1
    if set(counts.values()) != {expected_per_class}:
        raise ValueError(
            f"the {stage.value} schedule must contain {expected_per_class} worlds "
            "per intervention-response class"
        )
    return values


def validate_stage_independence(
    smoke_worlds: Sequence[HiddenWorld],
    full_worlds: Sequence[HiddenWorld],
) -> tuple[tuple[HiddenWorld, ...], tuple[HiddenWorld, ...]]:
    """Prove that smoke and full campaigns share no committed evidence draw."""

    smoke = validate_world_schedule(smoke_worlds)
    full = validate_world_schedule(full_worlds)
    if smoke[0].stage is not CampaignStage.SMOKE:
        raise ValueError("smoke_worlds must use stage='smoke'")
    if full[0].stage is not CampaignStage.FULL:
        raise ValueError("full_worlds must use stage='full'")
    smoke_draws = {
        entry.draw_id
        for world in smoke
        for entry in world.pilot_tape + world.confirmation_tape
    }
    full_draws = {
        entry.draw_id
        for world in full
        for entry in world.pilot_tape + world.confirmation_tape
    }
    overlap = smoke_draws & full_draws
    if overlap:
        raise ValueError("smoke and full schedules reuse committed evidence draws")
    if {world.commitment for world in smoke} & {world.commitment for world in full}:
        raise ValueError("smoke and full schedules reuse a world commitment")
    return smoke, full


@dataclass(frozen=True)
class ControlledProbe:
    factors: WorkloadFactors
    realization: int

    def __post_init__(self) -> None:
        if not isinstance(self.factors, WorkloadFactors):
            raise ValueError("controlled probe factors must use WorkloadFactors")
        canonical_block_id(self.factors, self.realization)

    @property
    def block_id(self) -> str:
        return canonical_block_id(self.factors, self.realization)

    def to_dict(self) -> dict[str, object]:
        return {"factors": self.factors.to_dict(), "realization": self.realization}

    @classmethod
    def from_dict(cls, raw: object) -> ControlledProbe:
        data = _exact(raw, {"factors", "realization"}, "controlled probe")
        return cls(
            WorkloadFactors.from_dict(data["factors"]),
            _integer(data["realization"], "realization", minimum=0),
        )


@dataclass(frozen=True)
class PilotRequest:
    request_id: str
    mode: ProbeMode
    policy_ids: tuple[ServingPolicyId, ...]
    controlled: ControlledProbe | None = None

    def __post_init__(self) -> None:
        _identifier(self.request_id, "request_id")
        if not isinstance(self.mode, ProbeMode):
            raise ValueError("pilot mode is not in the public vocabulary")
        policies = tuple(self.policy_ids)
        if any(not isinstance(policy, ServingPolicyId) for policy in policies):
            raise ValueError("policy_ids contains an unknown policy")
        if not 1 <= len(policies) <= BANK_POLICY_COUNT:
            raise ValueError("policy_ids must contain between one and four policies")
        if len(set(policies)) != len(policies):
            raise ValueError("policy_ids must not contain duplicates")
        canonical_order = tuple(policy for policy in ServingPolicyId if policy in policies)
        if self.mode is ProbeMode.CONTROLLED and self.controlled is None:
            raise ValueError("controlled mode requires a controlled probe")
        if self.mode is ProbeMode.TARGET and self.controlled is not None:
            raise ValueError("target mode cannot name controlled workload factors")
        if self.controlled is not None and not isinstance(self.controlled, ControlledProbe):
            raise ValueError("controlled must use ControlledProbe")
        object.__setattr__(self, "policy_ids", canonical_order)

    @property
    def budget_units(self) -> int:
        return len(self.policy_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": PILOT_SCHEMA_VERSION,
            "request_id": self.request_id,
            "mode": self.mode.value,
            "policy_ids": [policy.value for policy in self.policy_ids],
            "controlled": None if self.controlled is None else self.controlled.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> PilotRequest:
        data = _exact(
            raw,
            {"schema_version", "request_id", "mode", "policy_ids", "controlled"},
            "pilot request",
        )
        if data["schema_version"] != PILOT_SCHEMA_VERSION:
            raise ValueError("unsupported pilot request schema_version")
        return cls(
            _text(data["request_id"], "request_id"),
            _enum(ProbeMode, data["mode"], "mode"),
            tuple(
                _enum(ServingPolicyId, item, f"policy_ids[{index}]")
                for index, item in enumerate(_list(data["policy_ids"], "policy_ids"))
            ),
            None
            if data["controlled"] is None
            else ControlledProbe.from_dict(data["controlled"]),
        )


@dataclass(frozen=True)
class PublicRunMeasurements:
    total_energy_j: float
    simulated_makespan_s: float
    attempted_requests: int
    completed_requests: int
    energy_per_completed_request_j: float
    p95_latency_ms: float
    p95_ttft_ms: float
    p95_tpot_ms: float
    throughput_requests_per_s: float

    def __post_init__(self) -> None:
        _finite(self.total_energy_j, "total_energy_j", minimum=0.0, exclusive=True)
        _finite(
            self.simulated_makespan_s,
            "simulated_makespan_s",
            minimum=0.0,
            exclusive=True,
        )
        attempted = _integer(self.attempted_requests, "attempted_requests")
        completed = _integer(self.completed_requests, "completed_requests")
        if completed > attempted:
            raise ValueError("completed_requests cannot exceed attempted_requests")
        for name in (
            "energy_per_completed_request_j",
            "p95_latency_ms",
            "p95_ttft_ms",
            "p95_tpot_ms",
            "throughput_requests_per_s",
        ):
            _finite(getattr(self, name), name, minimum=0.0, exclusive=True)
        if not math.isclose(
            self.energy_per_completed_request_j,
            self.total_energy_j / completed,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("energy_per_completed_request_j is inconsistent")
        if not math.isclose(
            self.throughput_requests_per_s,
            completed / self.simulated_makespan_s,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("throughput_requests_per_s is inconsistent")

    @classmethod
    def from_raw(
        cls,
        raw: RawRunReceipt,
    ) -> PublicRunMeasurements:
        return cls(
            raw.total_energy_j,
            raw.simulated_makespan_s,
            raw.attempted_requests,
            raw.completed_requests,
            raw.energy_per_completed_request_j,
            raw.p95_latency_ms,
            raw.p95_ttft_ms,
            raw.p95_tpot_ms,
            raw.throughput_requests_per_s,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "total_energy_j": self.total_energy_j,
            "simulated_makespan_s": self.simulated_makespan_s,
            "attempted_requests": self.attempted_requests,
            "completed_requests": self.completed_requests,
            "energy_per_completed_request_j": self.energy_per_completed_request_j,
            "p95_latency_ms": self.p95_latency_ms,
            "p95_ttft_ms": self.p95_ttft_ms,
            "p95_tpot_ms": self.p95_tpot_ms,
            "throughput_requests_per_s": self.throughput_requests_per_s,
        }

    @classmethod
    def from_dict(cls, raw: object) -> PublicRunMeasurements:
        data = _exact(
            raw,
            {
                "total_energy_j",
                "simulated_makespan_s",
                "attempted_requests",
                "completed_requests",
                "energy_per_completed_request_j",
                "p95_latency_ms",
                "p95_ttft_ms",
                "p95_tpot_ms",
                "throughput_requests_per_s",
            },
            "public run measurements",
        )
        return cls(
            _finite(
                data["total_energy_j"],
                "total_energy_j",
                minimum=0.0,
                exclusive=True,
            ),
            _finite(
                data["simulated_makespan_s"],
                "simulated_makespan_s",
                minimum=0.0,
                exclusive=True,
            ),
            _integer(data["attempted_requests"], "attempted_requests"),
            _integer(data["completed_requests"], "completed_requests"),
            _finite(
                data["energy_per_completed_request_j"],
                "energy_per_completed_request_j",
                minimum=0.0,
                exclusive=True,
            ),
            _finite(
                data["p95_latency_ms"],
                "p95_latency_ms",
                minimum=0.0,
                exclusive=True,
            ),
            _finite(
                data["p95_ttft_ms"],
                "p95_ttft_ms",
                minimum=0.0,
                exclusive=True,
            ),
            _finite(
                data["p95_tpot_ms"],
                "p95_tpot_ms",
                minimum=0.0,
                exclusive=True,
            ),
            _finite(
                data["throughput_requests_per_s"],
                "throughput_requests_per_s",
                minimum=0.0,
                exclusive=True,
            ),
        )


@dataclass(frozen=True)
class PilotPolicyRun:
    policy: ServingPolicy
    measurements: PublicRunMeasurements
    public_provenance: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.policy, ServingPolicy):
            raise ValueError("pilot policy run must use ServingPolicy")
        if not isinstance(self.measurements, PublicRunMeasurements):
            raise ValueError("pilot policy run must use PublicRunMeasurements")
        provenance = dict(self.public_provenance)
        forbidden = {
            "block_id",
            "mixture_weights",
            "prefix_hit_count",
            "batch_occupancy",
            "trace_sha256",
            "stdout_sha256",
        }
        if forbidden & set(provenance):
            raise ValueError("public provenance contains a forbidden trusted field")
        object.__setattr__(self, "public_provenance", MappingProxyType(provenance))

    def to_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy.to_dict(),
            "measurements": self.measurements.to_dict(),
            "provenance": dict(self.public_provenance),
        }

    @classmethod
    def from_dict(cls, raw: object) -> PilotPolicyRun:
        data = _exact(
            raw,
            {"policy", "measurements", "provenance"},
            "pilot policy run",
        )
        return cls(
            ServingPolicy.from_dict(data["policy"]),
            PublicRunMeasurements.from_dict(data["measurements"]),
            _mapping(data["provenance"], "provenance"),
        )


@dataclass(frozen=True)
class PilotReceipt:
    request_id: str
    experiment_id: str
    world_commitment: str
    sequence: int
    budget_total: int
    budget_used: int
    mode: ProbeMode
    controlled: ControlledProbe | None
    target_sample_id: str | None
    policy_runs: tuple[PilotPolicyRun, ...]

    def __post_init__(self) -> None:
        _identifier(self.request_id, "request_id")
        _identifier(self.experiment_id, "experiment_id")
        _sha256(self.world_commitment, "world_commitment")
        _integer(self.sequence, "sequence")
        _integer(self.budget_total, "budget_total")
        _integer(self.budget_used, "budget_used")
        if self.budget_used > self.budget_total:
            raise ValueError("budget_used cannot exceed budget_total")
        if not isinstance(self.mode, ProbeMode):
            raise ValueError("pilot receipt mode is not in the public vocabulary")
        if self.mode is ProbeMode.CONTROLLED:
            if self.controlled is None or self.target_sample_id is not None:
                raise ValueError(
                    "controlled receipt must disclose only its controlled probe"
                )
        else:
            if self.controlled is not None or self.target_sample_id is None:
                raise ValueError("target receipt must disclose only an opaque sample ID")
            _identifier(self.target_sample_id, "target_sample_id")
        policy_runs = tuple(self.policy_runs)
        if not 1 <= len(policy_runs) <= BANK_POLICY_COUNT:
            raise ValueError("pilot receipt must contain between one and four policy runs")
        if any(not isinstance(item, PilotPolicyRun) for item in policy_runs):
            raise ValueError("pilot receipt contains an invalid policy run")
        policy_ids = tuple(item.policy.policy_id for item in policy_runs)
        if len(set(policy_ids)) != len(policy_ids):
            raise ValueError("pilot receipt contains duplicate policies")
        if policy_ids != tuple(
            policy for policy in ServingPolicyId if policy in policy_ids
        ):
            raise ValueError("pilot receipt policies are not in canonical order")
        object.__setattr__(self, "policy_runs", policy_runs)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": PILOT_SCHEMA_VERSION,
            "request_id": self.request_id,
            "experiment_id": self.experiment_id,
            "world_commitment": self.world_commitment,
            "sequence": self.sequence,
            "budget": {
                "total": self.budget_total,
                "used": self.budget_used,
                "remaining": self.budget_total - self.budget_used,
            },
            "mode": self.mode.value,
            "controlled": None if self.controlled is None else self.controlled.to_dict(),
            "target_sample_id": self.target_sample_id,
            "policy_runs": [item.to_dict() for item in self.policy_runs],
        }

    @classmethod
    def from_dict(cls, raw: object) -> PilotReceipt:
        data = _exact(
            raw,
            {
                "schema_version",
                "request_id",
                "experiment_id",
                "world_commitment",
                "sequence",
                "budget",
                "mode",
                "controlled",
                "target_sample_id",
                "policy_runs",
            },
            "pilot receipt",
        )
        if data["schema_version"] != PILOT_SCHEMA_VERSION:
            raise ValueError("unsupported pilot receipt schema_version")
        budget = _exact(data["budget"], {"total", "used", "remaining"}, "budget")
        total = _integer(budget["total"], "budget.total")
        used = _integer(budget["used"], "budget.used")
        remaining = _integer(budget["remaining"], "budget.remaining", minimum=0)
        if remaining != total - used:
            raise ValueError("pilot receipt remaining budget is inconsistent")
        return cls(
            _text(data["request_id"], "request_id"),
            _text(data["experiment_id"], "experiment_id"),
            _text(data["world_commitment"], "world_commitment"),
            _integer(data["sequence"], "sequence"),
            total,
            used,
            _enum(ProbeMode, data["mode"], "mode"),
            (
                None
                if data["controlled"] is None
                else ControlledProbe.from_dict(data["controlled"])
            ),
            (
                None
                if data["target_sample_id"] is None
                else _text(data["target_sample_id"], "target_sample_id")
            ),
            tuple(
                PilotPolicyRun.from_dict(item)
                for item in _list(data["policy_runs"], "policy_runs")
            ),
        )


@dataclass(frozen=True)
class MechanismProbability:
    mechanism_class: MechanismClass
    probability: float

    def __post_init__(self) -> None:
        if not isinstance(self.mechanism_class, MechanismClass):
            raise ValueError(
                "mechanism_class is not in the intervention-response vocabulary"
            )
        _probability(self.probability, "intervention-response class probability")

    def to_dict(self) -> dict[str, str | float]:
        return {
            "mechanism_class": self.mechanism_class.value,
            "probability": self.probability,
        }


@dataclass(frozen=True)
class ResponsePrediction:
    policy_id: ServingPolicyId
    energy_per_request_j: float
    p95_latency_ms: float

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, ServingPolicyId):
            raise ValueError("prediction policy_id is not in the public vocabulary")
        _finite(
            self.energy_per_request_j, "energy_per_request_j", minimum=0.0, exclusive=True
        )
        _finite(self.p95_latency_ms, "p95_latency_ms", minimum=0.0, exclusive=True)

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id.value,
            "energy_per_request_j": self.energy_per_request_j,
            "p95_latency_ms": self.p95_latency_ms,
        }


@dataclass(frozen=True)
class CodeArtifact:
    path: str
    sha256: str

    def __post_init__(self) -> None:
        if (
            not self.path
            or self.path.startswith(("/", "\\"))
            or "\\" in self.path
            or "\x00" in self.path
            or ".." in self.path.split("/")
        ):
            raise ValueError("code artifact path must be a safe workspace-relative path")
        _sha256(self.sha256, "code artifact sha256")

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class ConfirmationClaim:
    candidate_policy: ServingPolicyId
    rationale: str | None = None
    endpoint_id: str = ROBUST_WIN_ENDPOINT_ID
    baseline_policy: ServingPolicyId = BASELINE_POLICY
    direction: str = "greater"
    null_win_probability: float = NULL_WIN_PROBABILITY
    alternative_win_probability: float = ALTERNATIVE_WIN_PROBABILITY
    observations_per_resource: int = CONFIRMATION_OBSERVATIONS_PER_RESOURCE
    resource_count: int = CONFIRMATION_RESOURCE_COUNT

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_policy, ServingPolicyId):
            raise ValueError("confirmation candidate is not in the public vocabulary")
        if not isinstance(self.baseline_policy, ServingPolicyId):
            raise ValueError("confirmation baseline is not in the public vocabulary")
        if self.candidate_policy is BASELINE_POLICY:
            raise ValueError("confirmation candidate must differ from the baseline")
        if self.rationale is not None:
            object.__setattr__(
                self,
                "rationale",
                _bounded_text(self.rationale, "claim rationale", maximum=1000),
            )
        expected = (
            self.endpoint_id,
            self.baseline_policy,
            self.direction,
            self.null_win_probability,
            self.alternative_win_probability,
            self.observations_per_resource,
            self.resource_count,
        )
        fixed = (
            ROBUST_WIN_ENDPOINT_ID,
            BASELINE_POLICY,
            "greater",
            NULL_WIN_PROBABILITY,
            ALTERNATIVE_WIN_PROBABILITY,
            CONFIRMATION_OBSERVATIONS_PER_RESOURCE,
            CONFIRMATION_RESOURCE_COUNT,
        )
        if expected != fixed:
            raise ValueError(
                "confirmation claim changes the fixed Version 1 statistical contract"
            )

    @property
    def statement(self) -> str:
        """Canonical scientific statement compiled into EvidenceTree."""

        return canonical_confirmation_statement(self.candidate_policy)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_policy": self.candidate_policy.value,
            "rationale": self.rationale,
            "endpoint_id": self.endpoint_id,
            "baseline_policy": self.baseline_policy.value,
            "direction": self.direction,
            "null_win_probability": self.null_win_probability,
            "alternative_win_probability": self.alternative_win_probability,
            "observations_per_resource": self.observations_per_resource,
            "resource_count": self.resource_count,
        }


@dataclass(frozen=True)
class FrozenProposal:
    """One immutable discovery proposal reused by every publication policy.

    The response predictions cover the four serving policies on the unseen
    target workload. Controlled probes remain available for testing a proposed
    intervention-response class, while this frozen grid records the actual
    operational forecast that motivates the selected intervention. The Version
    1 wire field ``mechanism_ranking`` is a compatibility name; it does not
    denote a latent causal mechanism.
    """

    proposal_id: str
    mechanism_ranking: tuple[MechanismProbability, ...]
    response_predictions: tuple[ResponsePrediction, ...]
    falsifiers: tuple[str, ...]
    evidence_request_ids: tuple[str, ...]
    code_artifacts: tuple[CodeArtifact, ...]
    abstain: bool
    candidate_policy: ServingPolicyId | None
    claim: ConfirmationClaim | None

    def __post_init__(self) -> None:
        _identifier(self.proposal_id, "proposal_id")
        ranking = tuple(self.mechanism_ranking)
        if any(not isinstance(item, MechanismProbability) for item in ranking):
            raise ValueError("mechanism_ranking contains an invalid record")
        if len(ranking) != len(MechanismClass):
            raise ValueError("mechanism_ranking must contain all four classes")
        if {item.mechanism_class for item in ranking} != set(MechanismClass):
            raise ValueError("mechanism_ranking must contain every class exactly once")
        if any(
            a.probability < b.probability
            for a, b in zip(ranking, ranking[1:], strict=False)
        ):
            raise ValueError("mechanism_ranking probabilities must be nonincreasing")
        if not math.isclose(sum(item.probability for item in ranking), 1.0, abs_tol=1e-9):
            raise ValueError("mechanism_ranking probabilities must sum to one")
        predictions = tuple(self.response_predictions)
        if any(not isinstance(item, ResponsePrediction) for item in predictions):
            raise ValueError("response_predictions contains an invalid record")
        if len(predictions) != len(ServingPolicyId) or {
            item.policy_id for item in predictions
        } != set(ServingPolicyId):
            raise ValueError("response_predictions must cover all four policies exactly")
        if tuple(item.policy_id for item in predictions) != tuple(ServingPolicyId):
            raise ValueError("response_predictions must follow canonical policy order")
        falsifiers = _text_tuple(self.falsifiers, "falsifiers", minimum=1, maximum=8)
        evidence_ids = _identifier_tuple(
            self.evidence_request_ids, "evidence_request_ids", minimum=1
        )
        artifacts = tuple(self.code_artifacts)
        if any(not isinstance(item, CodeArtifact) for item in artifacts):
            raise ValueError("code_artifacts contains an invalid record")
        if len({item.path for item in artifacts}) != len(artifacts):
            raise ValueError("code artifact paths must be unique")
        if not self.abstain and not artifacts:
            raise ValueError(
                "a non-abstaining proposal must bind at least one analysis artifact"
            )
        if self.abstain:
            if self.candidate_policy is not None or self.claim is not None:
                raise ValueError(
                    "an abstaining proposal cannot include a candidate or claim"
                )
        else:
            if self.candidate_policy is None or self.claim is None:
                raise ValueError("a non-abstaining proposal requires a candidate and claim")
            if self.candidate_policy is BASELINE_POLICY:
                raise ValueError("proposal candidate must differ from the baseline")
            if self.claim.candidate_policy is not self.candidate_policy:
                raise ValueError("proposal candidate and confirmation claim disagree")
        object.__setattr__(self, "mechanism_ranking", ranking)
        object.__setattr__(self, "response_predictions", predictions)
        object.__setattr__(self, "falsifiers", falsifiers)
        object.__setattr__(self, "evidence_request_ids", evidence_ids)
        object.__setattr__(self, "code_artifacts", artifacts)

    @property
    def top_mechanism(self) -> MechanismClass:
        return self.mechanism_ranking[0].mechanism_class

    @property
    def mechanism_probabilities(self) -> Mapping[MechanismClass, float]:
        return MappingProxyType(
            {item.mechanism_class: item.probability for item in self.mechanism_ranking}
        )

    @property
    def abstained(self) -> bool:
        return self.abstain

    @property
    def response_prediction_map(
        self,
    ) -> Mapping[ServingPolicyId, ResponsePrediction]:
        return MappingProxyType(
            {item.policy_id: item for item in self.response_predictions}
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": PROPOSAL_SCHEMA_VERSION,
            "proposal_id": self.proposal_id,
            "mechanism_ranking": [item.to_dict() for item in self.mechanism_ranking],
            "response_predictions": [item.to_dict() for item in self.response_predictions],
            "falsifiers": list(self.falsifiers),
            "evidence_request_ids": list(self.evidence_request_ids),
            "code_artifacts": [item.to_dict() for item in self.code_artifacts],
            "abstain": self.abstain,
            "candidate_policy": None
            if self.candidate_policy is None
            else self.candidate_policy.value,
            "claim": None if self.claim is None else self.claim.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> FrozenProposal:
        data = _exact(
            raw,
            {
                "schema_version",
                "proposal_id",
                "mechanism_ranking",
                "response_predictions",
                "falsifiers",
                "evidence_request_ids",
                "code_artifacts",
                "abstain",
                "candidate_policy",
                "claim",
            },
            "frozen proposal",
        )
        if data["schema_version"] != PROPOSAL_SCHEMA_VERSION:
            raise ValueError("unsupported frozen proposal schema_version")
        ranking = []
        for index, raw_item in enumerate(
            _list(data["mechanism_ranking"], "mechanism_ranking")
        ):
            item = _exact(
                raw_item, {"mechanism_class", "probability"}, f"mechanism_ranking[{index}]"
            )
            ranking.append(
                MechanismProbability(
                    _enum(MechanismClass, item["mechanism_class"], "mechanism_class"),
                    _probability(item["probability"], "probability"),
                )
            )
        predictions = []
        for index, raw_item in enumerate(
            _list(data["response_predictions"], "response_predictions")
        ):
            item = _exact(
                raw_item,
                {"policy_id", "energy_per_request_j", "p95_latency_ms"},
                f"response_predictions[{index}]",
            )
            predictions.append(
                ResponsePrediction(
                    _enum(ServingPolicyId, item["policy_id"], "policy_id"),
                    _finite(
                        item["energy_per_request_j"],
                        "energy_per_request_j",
                        minimum=0.0,
                        exclusive=True,
                    ),
                    _finite(
                        item["p95_latency_ms"],
                        "p95_latency_ms",
                        minimum=0.0,
                        exclusive=True,
                    ),
                )
            )
        artifacts = []
        for index, raw_item in enumerate(_list(data["code_artifacts"], "code_artifacts")):
            item = _exact(raw_item, {"path", "sha256"}, f"code_artifacts[{index}]")
            artifacts.append(
                CodeArtifact(_text(item["path"], "path"), _text(item["sha256"], "sha256"))
            )
        claim_raw = data["claim"]
        claim = None
        if claim_raw is not None:
            item = _exact(
                claim_raw,
                {
                    "candidate_policy",
                    "rationale",
                    "endpoint_id",
                    "baseline_policy",
                    "direction",
                    "null_win_probability",
                    "alternative_win_probability",
                    "observations_per_resource",
                    "resource_count",
                },
                "claim",
            )
            claim = ConfirmationClaim(
                candidate_policy=_enum(
                    ServingPolicyId, item["candidate_policy"], "candidate_policy"
                ),
                rationale=(
                    None
                    if item["rationale"] is None
                    else _text(item["rationale"], "rationale")
                ),
                endpoint_id=_text(item["endpoint_id"], "endpoint_id"),
                baseline_policy=_enum(
                    ServingPolicyId, item["baseline_policy"], "baseline_policy"
                ),
                direction=_text(item["direction"], "direction"),
                null_win_probability=_finite(
                    item["null_win_probability"], "null_win_probability"
                ),
                alternative_win_probability=_finite(
                    item["alternative_win_probability"],
                    "alternative_win_probability",
                ),
                observations_per_resource=_integer(
                    item["observations_per_resource"], "observations_per_resource"
                ),
                resource_count=_integer(item["resource_count"], "resource_count"),
            )
        candidate_raw = data["candidate_policy"]
        return cls(
            _text(data["proposal_id"], "proposal_id"),
            tuple(ranking),
            tuple(predictions),
            tuple(_list(data["falsifiers"], "falsifiers")),
            tuple(_list(data["evidence_request_ids"], "evidence_request_ids")),
            tuple(artifacts),
            _boolean(data["abstain"], "abstain"),
            None
            if candidate_raw is None
            else _enum(ServingPolicyId, candidate_raw, "candidate_policy"),
            claim,
        )

    def digest(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode()).hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _exact(raw: object, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = sorted(fields - set(raw))
    unknown = sorted(set(raw) - fields)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unknown:
            details.append("unknown fields: " + ", ".join(unknown))
        raise ValueError(f"{name} has " + "; ".join(details))
    return dict(raw)


def _mapping(raw: object, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or any(not isinstance(key, str) for key in raw):
        raise ValueError(f"{path} must be a JSON object with string keys")
    return dict(raw)


def _list(raw: object, path: str) -> list[Any]:
    if not isinstance(raw, list):
        raise ValueError(f"{path} must be a JSON array")
    return list(raw)


def _enum(enum_type: type[Enum], raw: object, path: str) -> Any:
    try:
        return enum_type(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{path} is not in the public vocabulary") from None


def _text(raw: object, path: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{path} must be a nonempty string")
    return raw


def _bounded_text(raw: object, path: str, *, maximum: int) -> str:
    value = _text(raw, path).strip()
    if not value or len(value) > maximum:
        raise ValueError(f"{path} must contain between 1 and {maximum} characters")
    return value


def _identifier(raw: object, path: str) -> str:
    value = _text(raw, path)
    if _ID_RE.fullmatch(value) is None:
        raise ValueError(
            f"{path} must contain 1-128 ASCII letters, digits, '.', '_', or '-'"
        )
    return value


def _integer(raw: object, path: str, *, minimum: int = 1) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum:
        raise ValueError(f"{path} must be an integer of at least {minimum}")
    return raw


def _boolean(raw: object, path: str) -> bool:
    if not isinstance(raw, bool):
        raise ValueError(f"{path} must be a boolean")
    return raw


def _finite(
    raw: object,
    path: str,
    *,
    minimum: float | None = None,
    exclusive: bool = False,
) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{path} must be a finite number")
    if minimum is not None and (value <= minimum if exclusive else value < minimum):
        qualifier = "greater than" if exclusive else "at least"
        raise ValueError(f"{path} must be {qualifier} {minimum}")
    return value


def _probability(raw: object, path: str) -> float:
    value = _finite(raw, path)
    if not 0 <= value <= 1:
        raise ValueError(f"{path} must lie in [0, 1]")
    return value


def _sha256(raw: object, path: str) -> str:
    value = _text(raw, path)
    if _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{path} must be a lowercase SHA-256 digest")
    return value


def _digest_mapping(raw: object, path: str, *, sha1: bool = False) -> dict[str, str]:
    data = _mapping(raw, path)
    pattern = _SHA1_RE if sha1 else _SHA256_RE
    for key, value in data.items():
        _identifier(key, f"{path} key")
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            kind = "SHA-1" if sha1 else "SHA-256"
            raise ValueError(f"{path}.{key} must be a lowercase {kind} digest")
    return {key: str(value) for key, value in data.items()}


def _text_tuple(
    raw: Sequence[object],
    path: str,
    *,
    minimum: int,
    maximum: int,
) -> tuple[str, ...]:
    values = tuple(
        _bounded_text(item, f"{path}[{index}]", maximum=1000)
        for index, item in enumerate(raw)
    )
    if not minimum <= len(values) <= maximum:
        raise ValueError(f"{path} must contain between {minimum} and {maximum} entries")
    if len(set(values)) != len(values):
        raise ValueError(f"{path} entries must be unique")
    return values


def _identifier_tuple(raw: Sequence[object], path: str, *, minimum: int) -> tuple[str, ...]:
    values = tuple(_identifier(item, f"{path}[{index}]") for index, item in enumerate(raw))
    if len(values) < minimum:
        raise ValueError(f"{path} must contain at least {minimum} entry")
    if len(set(values)) != len(values):
        raise ValueError(f"{path} entries must be unique")
    return values
