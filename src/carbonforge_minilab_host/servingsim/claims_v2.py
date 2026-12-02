"""Typed serving claims and a narrow EvidenceTree facade for Version 2.

This module is deliberately separate from the Version 1 proposal protocol.  It
translates the two public serving-domain claim templates into EvidenceTree's
generic IR while leaving confirmation observations behind the provider
boundary.  The facade exposes only claim-level statistical aggregates.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal, TypeAlias

from carbonforge_minilab_host.servingsim.schema import (
    BASELINE_POLICY,
    ENERGY_SAVING_MARGIN,
    NULL_WIN_PROBABILITY,
    P95_LATENCY_TOLERANCE,
    ArrivalPattern,
    PrefixReuse,
    RequestMix,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
)
from evidence_tree.ir import (
    Claim,
    CompileRequest,
    MeasurementContract,
    ObservationModel,
    OneSidedHypothesis,
    VerificationProtocol,
    canonical_digest,
)
from evidence_tree.provider import ConfirmationPlan
from evidence_tree.replay import load_snapshot
from evidence_tree.service import ClaimStatus, EvidenceTree

CLAIM_SCHEMA_VERSION = "carbonforge.servingsim.claim.v2"
FACTOR_INTERACTION_ENDPOINT = "servingsim.factor-interaction.robust-win-difference.v2"
CONDITIONAL_RULE_ENDPOINT = "servingsim.conditional-rule.robust-win.v2"
DEFAULT_MAX_CLAIMS = 4
INTERACTION_OBSERVATIONS_PER_RESOURCE = 8
RULE_OBSERVATIONS_PER_RESOURCE = 16
_EXPERIMENT_ID_RE = re.compile(r"experiment-[A-Za-z0-9._-]{1,117}")

FactorName = Literal["prefix_reuse", "arrival_pattern", "request_mix"]

__all__ = [
    "CLAIM_SCHEMA_VERSION",
    "CONDITIONAL_RULE_ENDPOINT",
    "DEFAULT_MAX_CLAIMS",
    "FACTOR_INTERACTION_ENDPOINT",
    "INTERACTION_OBSERVATIONS_PER_RESOURCE",
    "RULE_OBSERVATIONS_PER_RESOURCE",
    "ConditionalPolicyRuleClaim",
    "FactorInteractionClaim",
    "PolicyRuleEntry",
    "ServingClaim",
    "ServingEvidenceTreeFacade",
    "build_serving_evidence_mcp_server",
    "compile_serving_claim",
    "compile_serving_confirmation_plan",
    "compile_serving_request",
    "serving_claim_from_dict",
    "serving_claim_from_ir",
]


def _exact(raw: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    missing = sorted(fields - set(raw))
    unknown = sorted(set(raw) - fields)
    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unknown:
            details.append("unknown fields: " + ", ".join(unknown))
        raise ValueError(f"{label} has " + "; ".join(details))
    return dict(raw)


def _enum(enum_type: type[Any], raw: object, path: str) -> Any:
    if not isinstance(raw, str):
        raise ValueError(f"{path} must be a string")
    try:
        return enum_type(raw)
    except ValueError:
        allowed = ", ".join(item.value for item in enum_type)
        raise ValueError(f"{path} must be one of: {allowed}") from None


def _policy_axes(policy: ServingPolicyId) -> tuple[bool, bool]:
    return ("cache_on" in policy.value, "batch_aggressive" in policy.value)


@dataclass(frozen=True)
class PolicyRuleEntry:
    context: WorkloadFactors
    policy_id: ServingPolicyId

    def __post_init__(self) -> None:
        if not isinstance(self.context, WorkloadFactors):
            raise ValueError("rule entry context must be WorkloadFactors")
        if not isinstance(self.policy_id, ServingPolicyId):
            raise ValueError("rule entry policy_id is not in the public vocabulary")

    def to_dict(self) -> dict[str, Any]:
        return {"context": self.context.to_dict(), "policy_id": self.policy_id.value}

    @classmethod
    def from_dict(cls, raw: object) -> PolicyRuleEntry:
        data = _exact(raw, {"context", "policy_id"}, "policy rule entry")
        return cls(
            context=WorkloadFactors.from_dict(data["context"]),
            policy_id=_enum(ServingPolicyId, data["policy_id"], "policy_id"),
        )


@dataclass(frozen=True)
class FactorInteractionClaim:
    factor: FactorName
    favored_level: str
    reference_level: str
    candidate_policy_id: ServingPolicyId
    baseline_policy_id: ServingPolicyId
    claim_type: Literal["factor_interaction"] = "factor_interaction"

    def __post_init__(self) -> None:
        vocabularies = {
            "prefix_reuse": PrefixReuse,
            "arrival_pattern": ArrivalPattern,
            "request_mix": RequestMix,
        }
        enum_type = vocabularies.get(self.factor)
        if enum_type is None:
            raise ValueError(
                "factor must be one of: prefix_reuse, arrival_pattern, request_mix"
            )
        favored = _enum(enum_type, self.favored_level, "favored_level")
        reference = _enum(enum_type, self.reference_level, "reference_level")
        if favored is reference:
            raise ValueError("favored_level and reference_level must differ")
        if not isinstance(self.candidate_policy_id, ServingPolicyId) or not isinstance(
            self.baseline_policy_id, ServingPolicyId
        ):
            raise ValueError("interaction policies are not in the public vocabulary")
        if self.candidate_policy_id is self.baseline_policy_id:
            raise ValueError("candidate and baseline policies must differ")
        candidate_axes = _policy_axes(self.candidate_policy_id)
        baseline_axes = _policy_axes(self.baseline_policy_id)
        changed = tuple(a != b for a, b in zip(candidate_axes, baseline_axes, strict=True))
        if sum(changed) != 1:
            raise ValueError(
                "interaction policy contrast must change exactly one intervention"
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "claim_type": self.claim_type,
            "factor": self.factor,
            "favored_level": self.favored_level,
            "reference_level": self.reference_level,
            "candidate_policy_id": self.candidate_policy_id.value,
            "baseline_policy_id": self.baseline_policy_id.value,
        }

    @classmethod
    def from_dict(cls, raw: object) -> FactorInteractionClaim:
        data = _exact(
            raw,
            {
                "claim_type",
                "factor",
                "favored_level",
                "reference_level",
                "candidate_policy_id",
                "baseline_policy_id",
            },
            "factor interaction claim",
        )
        if data["claim_type"] != "factor_interaction":
            raise ValueError("claim_type must be 'factor_interaction'")
        return cls(
            factor=data["factor"],
            favored_level=data["favored_level"],
            reference_level=data["reference_level"],
            candidate_policy_id=_enum(
                ServingPolicyId, data["candidate_policy_id"], "candidate_policy_id"
            ),
            baseline_policy_id=_enum(
                ServingPolicyId, data["baseline_policy_id"], "baseline_policy_id"
            ),
        )


@dataclass(frozen=True)
class ConditionalPolicyRuleClaim:
    rule: tuple[PolicyRuleEntry, ...]
    claim_type: Literal["conditional_policy_rule"] = "conditional_policy_rule"

    def __post_init__(self) -> None:
        if not isinstance(self.rule, tuple) or any(
            not isinstance(entry, PolicyRuleEntry) for entry in self.rule
        ):
            raise ValueError("rule must be a tuple of PolicyRuleEntry values")
        expected = set(canonical_factor_grid())
        observed = [entry.context for entry in self.rule]
        if len(observed) != len(expected) or set(observed) != expected:
            raise ValueError("rule must contain each of the eight contexts exactly once")
        if len(set(observed)) != len(observed):
            raise ValueError("rule contains a duplicate context")
        order = {context: index for index, context in enumerate(canonical_factor_grid())}
        canonical = tuple(sorted(self.rule, key=lambda entry: order[entry.context]))
        object.__setattr__(self, "rule", canonical)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_type": self.claim_type,
            "rule": [entry.to_dict() for entry in self.rule],
        }

    @classmethod
    def from_dict(cls, raw: object) -> ConditionalPolicyRuleClaim:
        data = _exact(raw, {"claim_type", "rule"}, "conditional policy rule claim")
        if data["claim_type"] != "conditional_policy_rule":
            raise ValueError("claim_type must be 'conditional_policy_rule'")
        values = data["rule"]
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError("rule must be a JSON array")
        return cls(tuple(PolicyRuleEntry.from_dict(item) for item in values))


ServingClaim: TypeAlias = FactorInteractionClaim | ConditionalPolicyRuleClaim


def serving_claim_from_dict(raw: object) -> ServingClaim:
    if not isinstance(raw, Mapping):
        raise ValueError("serving claim must be a JSON object")
    claim_type = raw.get("claim_type")
    if claim_type == "factor_interaction":
        return FactorInteractionClaim.from_dict(raw)
    if claim_type == "conditional_policy_rule":
        return ConditionalPolicyRuleClaim.from_dict(raw)
    raise ValueError("claim_type must be 'factor_interaction' or 'conditional_policy_rule'")


def _rule_text(spec: ConditionalPolicyRuleClaim) -> str:
    return "; ".join(
        f"{entry.context.prefix_reuse.value}/{entry.context.arrival_pattern.value}/"
        f"{entry.context.request_mix.value}={entry.policy_id.value}"
        for entry in spec.rule
    )


def compile_serving_claim(spec: ServingClaim) -> Claim:
    """Compile a strict domain claim into canonical generic Claim IR."""

    if isinstance(spec, FactorInteractionClaim):
        statement = (
            f"The robust-win advantage of {spec.candidate_policy_id.value} over "
            f"{spec.baseline_policy_id.value} is greater under {spec.factor}="
            f"{spec.favored_level} than under {spec.factor}={spec.reference_level}."
        )
        return Claim(
            statement=statement,
            population=(
                "balanced fresh LLMServingSim workload pairs in the declared "
                "factor strata"
            ),
            endpoint=FACTOR_INTERACTION_ENDPOINT,
            estimand="mean",
            hypothesis=OneSidedHypothesis(direction="greater", null_boundary=0.0),
            metadata={
                "servingsim_claim_schema": CLAIM_SCHEMA_VERSION,
                "servingsim_claim": spec.to_dict(),
            },
        )
    if isinstance(spec, ConditionalPolicyRuleClaim):
        statement = (
            "The precommitted eight-context policy rule has robust-win probability "
            f"greater than {NULL_WIN_PROBABILITY:.2f} against "
            f"{BASELINE_POLICY.value}: {_rule_text(spec)}."
        )
        return Claim(
            statement=statement,
            population="fresh draws from the precommitted hidden target workload mixture",
            endpoint=CONDITIONAL_RULE_ENDPOINT,
            estimand="probability",
            hypothesis=OneSidedHypothesis(
                direction="greater", null_boundary=NULL_WIN_PROBABILITY
            ),
            metadata={
                "servingsim_claim_schema": CLAIM_SCHEMA_VERSION,
                "servingsim_claim": spec.to_dict(),
            },
        )
    raise TypeError("spec must be a Version 2 serving claim")


def _validate_evidence_experiment_ids(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise ValueError("evidence_experiment_ids must be a JSON array")
    if not raw:
        raise ValueError("evidence_experiment_ids must not be empty")
    if any(
        not isinstance(item, str) or _EXPERIMENT_ID_RE.fullmatch(item) is None
        for item in raw
    ):
        raise ValueError(
            "every evidence_experiment_id must match experiment-[A-Za-z0-9._-]+"
        )
    if len(set(raw)) != len(raw):
        raise ValueError("evidence_experiment_ids must be unique")
    return tuple(raw)


def _bind_evidence_experiments(claim: Claim, experiment_ids: tuple[str, ...]) -> Claim:
    raw = claim.to_dict()
    metadata = raw["metadata"]
    metadata["evidence_experiment_ids"] = list(experiment_ids)
    raw["metadata"] = metadata
    bound = Claim.from_dict(raw)
    assert bound.scientific_digest() == claim.scientific_digest()
    return bound


def serving_claim_from_ir(claim: Claim) -> ServingClaim:
    """Recover and authenticate the domain schema frozen into generic Claim IR."""

    metadata = claim.to_dict()["metadata"]
    if metadata.get("servingsim_claim_schema") != CLAIM_SCHEMA_VERSION:
        raise ValueError("claim is not a Version 2 serving-domain claim")
    spec = serving_claim_from_dict(metadata.get("servingsim_claim"))
    canonical = compile_serving_claim(spec)
    if canonical.scientific_digest() != claim.scientific_digest():
        raise ValueError("generic claim content does not match its serving-domain claim")
    return spec


def _contract(spec: ServingClaim) -> tuple[str, MeasurementContract, int]:
    spec_digest = canonical_digest(spec.to_dict())
    if isinstance(spec, FactorInteractionClaim):
        contract_id = f"servingsim-factor-interaction-v2:{spec_digest[:24]}"
        contract = MeasurementContract(
            contract_id=contract_id,
            endpoint=FACTOR_INTERACTION_ENDPOINT,
            experimental_unit=(
                "one provider-randomized matched pair in each named factor stratum"
            ),
            observation=ObservationModel("bounded_scalar", -1.0, 1.0),
            measurement=(
                "robust-win(candidate, baseline) in the favored stratum minus the "
                "same paired robust-win indicator in the reference stratum"
            ),
            support_justification=(
                "A difference of two Bernoulli robust-win indicators is in [-1, 1]."
            ),
            conditional_null_assumption=(
                "Fresh provider-selected matched workloads are independent of investigator "
                "state; under the registered interaction null, the predictable next "
                "conditional mean is at most zero."
            ),
            metadata={"servingsim_claim_schema": CLAIM_SCHEMA_VERSION},
        )
        return contract_id, contract, INTERACTION_OBSERVATIONS_PER_RESOURCE
    contract_id = f"servingsim-conditional-rule-v2:{spec_digest[:24]}"
    contract = MeasurementContract(
        contract_id=contract_id,
        endpoint=CONDITIONAL_RULE_ENDPOINT,
        experimental_unit="one fresh provider-selected target workload draw",
        observation=ObservationModel("bernoulli"),
        measurement=(
            "one iff both policies complete and the rule-selected policy has at least "
            f"{ENERGY_SAVING_MARGIN:.0%} lower energy/request with no more than "
            f"{P95_LATENCY_TOLERANCE:.0%} higher p95 latency than "
            f"{BASELINE_POLICY.value}; otherwise zero"
        ),
        support_justification=(
            "The preregistered robust-win endpoint is a Bernoulli indicator."
        ),
        conditional_null_assumption=(
            "Fresh target draws and simulator realizations are provider-selected and "
            "hidden; "
            f"under the registered null, the predictable next robust-win probability is at "
            f"most {NULL_WIN_PROBABILITY:.2f}."
        ),
        metadata={"servingsim_claim_schema": CLAIM_SCHEMA_VERSION},
    )
    return contract_id, contract, RULE_OBSERVATIONS_PER_RESOURCE


def compile_serving_confirmation_plan(
    claim: Claim,
    *,
    provider_id: str,
    provider_version: str,
    resource_id: str,
    declared_access_mode: Literal["attested", "gated"] = "gated",
) -> ConfirmationPlan:
    """Build the provider declaration required by EvidenceTree for one resource."""

    spec = serving_claim_from_ir(claim)
    contract_id, contract, maximum = _contract(spec)
    return ConfirmationPlan(
        provider_id=provider_id,
        provider_version=provider_version,
        resource_id=resource_id,
        declared_access_mode=declared_access_mode,
        measurement_contract=contract,
        protocol=VerificationProtocol(
            design_id=f"servingsim-v2:{resource_id}",
            method="provider-hidden fresh matched LLMServingSim confirmation",
            comparison=(
                "factor-stratified policy contrast"
                if isinstance(spec, FactorInteractionClaim)
                else "conditional policy rule versus the canonical fixed baseline"
            ),
            measurement_contract_id=contract_id,
            experimental_allocation={
                "resource_id": resource_id,
                "realization_selection": "provider_hidden",
                "cache_namespace": "sealed_confirmation",
            },
            information_boundary=(
                "The investigator receives only EvidenceTree state and never receives "
                "confirmation rows, seeds, cache keys, or simulator-internal paths."
            ),
            maximum_observations=maximum,
            metadata={"servingsim_claim_schema": CLAIM_SCHEMA_VERSION},
        ),
        metadata={
            "servingsim_claim_schema": CLAIM_SCHEMA_VERSION,
            "servingsim_claim_digest": canonical_digest(spec.to_dict()),
        },
    )


def compile_serving_request(
    spec: ServingClaim,
    *,
    provider_id: str,
    provider_version: str,
    resource_id: str,
    declared_access_mode: Literal["attested", "gated"] = "gated",
) -> CompileRequest:
    claim = compile_serving_claim(spec)
    plan = compile_serving_confirmation_plan(
        claim,
        provider_id=provider_id,
        provider_version=provider_version,
        resource_id=resource_id,
        declared_access_mode=declared_access_mode,
    )
    return CompileRequest(claim, plan.measurement_contract, plan.protocol)


ResourceSelector: TypeAlias = Callable[[ServingClaim, tuple[str, ...], int], str]


class ServingEvidenceTreeFacade:
    """Domain lifecycle with capped claims and aggregate-only feedback."""

    def __init__(
        self,
        tree: EvidenceTree,
        *,
        max_claims: int = DEFAULT_MAX_CLAIMS,
        resource_selector: ResourceSelector | None = None,
    ) -> None:
        if not isinstance(tree, EvidenceTree):
            raise TypeError("tree must be an EvidenceTree service")
        if (
            isinstance(max_claims, bool)
            or not isinstance(max_claims, int)
            or max_claims < 1
        ):
            raise ValueError("max_claims must be a positive integer")
        self.tree = tree
        self.max_claims = max_claims
        self._resource_selector = resource_selector or self._first_resource
        self._lock = RLock()

    @staticmethod
    def _first_resource(
        spec: ServingClaim, available: tuple[str, ...], replication_count: int
    ) -> str:
        del spec, replication_count
        if not available:
            raise RuntimeError("no confirmation resource remains")
        return available[0]

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return {
            "ok": True,
            "schema_version": CLAIM_SCHEMA_VERSION,
            "max_distinct_claims": self.max_claims,
            "templates": {
                "factor_interaction": {
                    "required_fields": [
                        "claim_type",
                        "factor",
                        "favored_level",
                        "reference_level",
                        "candidate_policy_id",
                        "baseline_policy_id",
                    ],
                    "factors": ["prefix_reuse", "arrival_pattern", "request_mix"],
                    "levels": {
                        "prefix_reuse": [item.value for item in PrefixReuse],
                        "arrival_pattern": [item.value for item in ArrivalPattern],
                        "request_mix": [item.value for item in RequestMix],
                    },
                    "policies": [item.value for item in ServingPolicyId],
                    "endpoint": FACTOR_INTERACTION_ENDPOINT,
                    "observation_support": [-1.0, 1.0],
                    "null": "conditional mean <= 0",
                },
                "conditional_policy_rule": {
                    "required_fields": ["claim_type", "rule"],
                    "rule_entry_fields": ["context", "policy_id"],
                    "contexts": [item.to_dict() for item in canonical_factor_grid()],
                    "policies": [item.value for item in ServingPolicyId],
                    "baseline_policy_id": BASELINE_POLICY.value,
                    "endpoint": CONDITIONAL_RULE_ENDPOINT,
                    "null": f"robust-win probability <= {NULL_WIN_PROBABILITY:.2f}",
                },
            },
        }

    def _snapshot(self) -> Any:
        return load_snapshot(self.tree.run_dir)

    def _available_resources(self) -> tuple[str, ...]:
        snapshot = self._snapshot()
        bound = {item.plan["resource_id"] for item in snapshot.verifications.values()}
        return tuple(
            resource for resource in self.tree.resources() if resource not in bound
        )

    def _domain_claims(self) -> dict[str, tuple[ServingClaim, ClaimStatus]]:
        result: dict[str, tuple[ServingClaim, ClaimStatus]] = {}
        for status in self.tree.claims():
            if not status.verification_ids:
                continue
            claim = self.tree.verification_claim(status.verification_ids[0])
            try:
                spec = serving_claim_from_ir(claim)
            except ValueError:
                continue
            result[status.claim_digest] = (spec, status)
        return result

    @staticmethod
    def _claim_id(digest: str) -> str:
        return f"serving-claim-{digest[:24]}"

    def _aggregate(
        self, spec: ServingClaim, status: ClaimStatus, *, observations: int | None = None
    ) -> dict[str, Any]:
        if observations is None:
            observations = sum(
                self.tree.status(item).observations for item in status.verification_ids
            )
        if status.supported:
            state = "supported"
        elif status.active_verification_id is not None:
            state = "active"
        else:
            state = "inconclusive"
        evidence_experiment_ids: list[str] = []
        for verification_id in status.verification_ids:
            claim = self.tree.verification_claim(verification_id).to_dict()
            raw_ids = claim["metadata"].get("evidence_experiment_ids")
            ids = _validate_evidence_experiment_ids(raw_ids)
            evidence_experiment_ids.extend(
                item for item in ids if item not in evidence_experiment_ids
            )
        return {
            "claim_id": self._claim_id(status.claim_digest),
            "claim_type": spec.claim_type,
            "state": state,
            "claim_index": status.claim_index,
            "allocated_alpha": status.allocated_alpha,
            "log_e_value": status.log_e_value,
            "log_threshold": status.log_threshold,
            "observations": observations,
            "replication_count": max(0, len(status.verification_ids) - 1),
            "evidence_experiment_ids": evidence_experiment_ids,
            "supported": status.supported,
            "remaining_resources": len(self._available_resources()),
        }

    def register_serving_claim(
        self,
        raw_claim: Mapping[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        """Register a new claim or exact replication and activate it atomically."""

        try:
            spec = serving_claim_from_dict(raw_claim)
            evidence_ids = _validate_evidence_experiment_ids(evidence_experiment_ids)
            claim = _bind_evidence_experiments(compile_serving_claim(spec), evidence_ids)
            digest = claim.scientific_digest()
            with self._lock:
                existing = self._domain_claims()
                prior = existing.get(digest)
                if prior is None and len(existing) >= self.max_claims:
                    raise RuntimeError(
                        f"distinct serving-claim cap exhausted ({self.max_claims})"
                    )
                replication_count = 0
                if prior is not None:
                    _, prior_status = prior
                    if prior_status.supported:
                        raise ValueError("claim is already supported")
                    if prior_status.active_verification_id is not None:
                        raise RuntimeError("claim already has an active confirmation")
                    replication_count = len(prior_status.verification_ids)
                available = self._available_resources()
                resource_id = self._resource_selector(spec, available, replication_count)
                if resource_id not in available:
                    raise ValueError("resource selector returned an unavailable resource")
                verification_id = (
                    f"{self._claim_id(digest)}-replication-{replication_count + 1}"
                )
                prepared = self.tree.request_verification(
                    claim, resource_id=resource_id, verification_id=verification_id
                )
                if not prepared.ok or prepared.verification_id is None:
                    messages = "; ".join(item.message for item in prepared.diagnostics)
                    raise ValueError(messages or "serving claim compilation failed")
                status = self.tree.activate(prepared.verification_id)
                family = next(
                    item for item in self.tree.claims() if item.claim_digest == digest
                )
                return {
                    "ok": True,
                    **self._aggregate(spec, family, observations=status.observations),
                }
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return {
                "ok": False,
                "error": {"type": type(error).__name__, "message": str(error)},
            }

    def _lookup(self, claim_id: str) -> tuple[ServingClaim, ClaimStatus]:
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("claim_id must be a nonempty string")
        for digest, value in self._domain_claims().items():
            if self._claim_id(digest) == claim_id:
                return value
        raise KeyError(f"unknown serving claim: {claim_id}")

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        try:
            with self._lock:
                spec, family = self._lookup(claim_id)
                verification_id = family.active_verification_id
                if verification_id is None:
                    raise ValueError("claim has no active confirmation")
                self.tree.collect(verification_id, max_observations=max_observations)
                spec, family = self._lookup(claim_id)
                return {"ok": True, **self._aggregate(spec, family)}
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return {
                "ok": False,
                "error": {"type": type(error).__name__, "message": str(error)},
            }

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        try:
            with self._lock:
                spec, family = self._lookup(claim_id)
                return {"ok": True, **self._aggregate(spec, family)}
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return {
                "ok": False,
                "error": {"type": type(error).__name__, "message": str(error)},
            }

    def list_claims(self) -> dict[str, Any]:
        try:
            with self._lock:
                claims = [
                    self._aggregate(spec, status)
                    for spec, status in self._domain_claims().values()
                ]
                claims.sort(key=lambda item: item["claim_index"])
                return {
                    "ok": True,
                    "claims": claims,
                    "registered_claims": len(claims),
                    "remaining_claim_slots": self.max_claims - len(claims),
                    "remaining_resources": len(self._available_resources()),
                }
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return {
                "ok": False,
                "error": {"type": type(error).__name__, "message": str(error)},
            }

    def finish_run(self, summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
        try:
            payload = dict(summary or {})
            self.tree.finish(payload)
            claims = self._domain_claims()
            return {
                "ok": True,
                "finished": True,
                "registered_claims": len(claims),
                "supported_claims": sum(status.supported for _, status in claims.values()),
            }
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return {
                "ok": False,
                "error": {"type": type(error).__name__, "message": str(error)},
            }


def build_serving_evidence_mcp_server(facade: ServingEvidenceTreeFacade) -> Any:
    """Create the optional FastMCP transport for the domain facade."""

    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "the MCP extra is required to build the serving evidence server"
        ) from error
    server = FastMCP(
        "servingsim-evidence-tree-v2",
        instructions=(
            "Register only the two advertised serving claim templates. Confirmation "
            "values remain host-owned; use advance_claim to receive aggregate state."
        ),
        log_level="WARNING",
    )
    read_only = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
    server.tool(annotations=read_only, structured_output=True)(
        facade.list_serving_claim_templates
    )
    server.tool(annotations=write, structured_output=True)(facade.register_serving_claim)
    server.tool(annotations=write, structured_output=True)(facade.advance_claim)
    server.tool(annotations=read_only, structured_output=True)(facade.get_claim_state)
    server.tool(annotations=read_only, structured_output=True)(facade.list_claims)
    server.tool(annotations=write, structured_output=True)(facade.finish_run)
    return server
