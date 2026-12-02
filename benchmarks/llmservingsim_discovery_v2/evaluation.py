"""Matched publication-policy and oracle evaluation for the v2 campaign."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from carbonforge_minilab_host.servingsim.claims_v2 import (
    ConditionalPolicyRuleClaim,
    FactorInteractionClaim,
    serving_claim_from_dict,
)
from carbonforge_minilab_host.servingsim.instrument_v2 import PolicyRunOutput
from carbonforge_minilab_host.servingsim.schema import (
    PublicRunMeasurements,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
)

from .design import validate_private_design
from .oracle import validate_oracle_bank
from .protocol import CLAIM_LIMIT, digest_json

METRICS_SCHEMA_VERSION = "evidencetree.llmservingsim-continuous-metrics.v1"
OracleLabel = Literal["true", "false", "indeterminate"]


def _robust_win(
    candidate: PublicRunMeasurements, baseline: PublicRunMeasurements
) -> bool:
    if candidate.attempted_requests != baseline.attempted_requests:
        raise ValueError("oracle matched runs attempted different request counts")
    return (
        candidate.completed_requests == candidate.attempted_requests
        and baseline.completed_requests == baseline.attempted_requests
        and candidate.energy_per_completed_request_j
        <= 0.95 * baseline.energy_per_completed_request_j
        and candidate.p95_latency_ms <= 1.05 * baseline.p95_latency_ms
    )


def _cell_runs(cell: Mapping[str, Any]) -> dict[ServingPolicyId, PublicRunMeasurements]:
    runs = [PolicyRunOutput.from_dict(item) for item in cell["policy_runs"]]
    return {run.policy_id: run.measurements for run in runs}


def _context_key(context: WorkloadFactors | Mapping[str, object]) -> str:
    value = (
        context
        if isinstance(context, WorkloadFactors)
        else WorkloadFactors.from_dict(dict(context))
    )
    return canonical_json(value.to_dict())


def _matched_context_pairs(
    claim: FactorInteractionClaim,
) -> tuple[tuple[WorkloadFactors, WorkloadFactors], ...]:
    pairs: list[tuple[WorkloadFactors, WorkloadFactors]] = []
    for context in canonical_factor_grid():
        if getattr(context, claim.factor).value != claim.favored_level:
            continue
        reference = context.to_dict()
        reference[claim.factor] = claim.reference_level
        pairs.append((context, WorkloadFactors.from_dict(reference)))
    if len(pairs) != 4:
        raise ValueError("interaction claim does not induce four matched oracle pairs")
    return tuple(pairs)


def _oracle_policy_metrics(
    factorial_cells: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[ServingPolicyId, float]]:
    """Return the feasible minimum-energy policy and its normalized energy.

    Feasibility requires complete execution in every oracle factorial round and
    mean p95 latency no more than 5% above the fixed baseline.  The baseline is
    the deterministic fallback; fixed enum order breaks exact score ties.
    """

    grouped: dict[str, list[dict[ServingPolicyId, PublicRunMeasurements]]] = {}
    for cell in factorial_cells:
        key = _context_key(cell["cell"]["workload"]["context"])
        grouped.setdefault(key, []).append(_cell_runs(cell))
    expected = {_context_key(context) for context in canonical_factor_grid()}
    if set(grouped) != expected or any(len(rows) != 8 for rows in grouped.values()):
        raise ValueError("oracle factorial bank must contain eight rounds per context")
    baseline_id = ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE
    result: dict[str, tuple[ServingPolicyId, float]] = {}
    for key, rounds in grouped.items():
        baseline_energy = sum(
            row[baseline_id].energy_per_completed_request_j for row in rounds
        ) / len(rounds)
        baseline_latency = sum(row[baseline_id].p95_latency_ms for row in rounds) / len(
            rounds
        )
        candidates: list[tuple[float, int, ServingPolicyId]] = []
        for order, policy in enumerate(ServingPolicyId):
            values = [row[policy] for row in rounds]
            complete = all(
                item.completed_requests == item.attempted_requests for item in values
            )
            mean_latency = sum(item.p95_latency_ms for item in values) / len(values)
            if not complete or mean_latency > 1.05 * baseline_latency:
                continue
            normalized = (
                sum(item.energy_per_completed_request_j for item in values)
                / len(values)
                / baseline_energy
            )
            candidates.append((normalized, order, policy))
        if not candidates:
            raise ValueError("oracle baseline is not feasible in every factorial round")
        normalized, _, policy = min(candidates)
        result[key] = (policy, normalized)
    return result


def adjudicate_claim_against_oracle(
    raw_claim: Mapping[str, Any],
    *,
    oracle_bank: Mapping[str, Any],
    private_design: Mapping[str, Any],
) -> dict[str, Any]:
    """Adjudicate one immutable serving claim on the committed oracle bank."""

    design = validate_private_design(dict(private_design))
    bank = validate_oracle_bank(dict(oracle_bank), design)
    claim = serving_claim_from_dict(raw_claim)
    target = [cell for cell in bank["cells"] if cell["cell"]["mode"] == "target"]
    factorial = [
        cell for cell in bank["cells"] if cell["cell"]["mode"] == "factorial"
    ]
    if len(target) != 32 or len(factorial) != 64:
        raise ValueError("oracle bank has an invalid target/factorial partition")
    baseline_id = ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE
    if isinstance(claim, ConditionalPolicyRuleClaim):
        selected = {entry.context: entry.policy_id for entry in claim.rule}
        wins = []
        for cell in target:
            context = WorkloadFactors.from_dict(cell["cell"]["workload"]["context"])
            runs = _cell_runs(cell)
            wins.append(_robust_win(runs[selected[context]], runs[baseline_id]))
        probability = sum(wins) / len(wins)
        label: OracleLabel = (
            "true"
            if probability >= 0.70
            else "false"
            if probability <= 0.50
            else "indeterminate"
        )
        oracle_policies = _oracle_policy_metrics(factorial)
        grouped: dict[str, list[dict[ServingPolicyId, PublicRunMeasurements]]] = {}
        for cell in factorial:
            key = _context_key(cell["cell"]["workload"]["context"])
            grouped.setdefault(key, []).append(_cell_runs(cell))
        agreements: list[float] = []
        regrets: list[float] = []
        for context in canonical_factor_grid():
            key = _context_key(context)
            oracle_policy, oracle_energy = oracle_policies[key]
            policy = selected[context]
            agreements.append(float(policy is oracle_policy))
            rounds = grouped[key]
            baseline_energy = sum(
                row[baseline_id].energy_per_completed_request_j for row in rounds
            ) / len(rounds)
            baseline_latency = sum(
                row[baseline_id].p95_latency_ms for row in rounds
            ) / len(rounds)
            values = [row[policy] for row in rounds]
            feasible = all(
                item.completed_requests == item.attempted_requests for item in values
            ) and (
                sum(item.p95_latency_ms for item in values) / len(values)
                <= 1.05 * baseline_latency
            )
            if feasible:
                selected_energy = (
                    sum(item.energy_per_completed_request_j for item in values)
                    / len(values)
                    / baseline_energy
                )
                regrets.append(max(0.0, selected_energy - oracle_energy))
            else:
                regrets.append(1.0)
        return {
            "oracle_label": label,
            "oracle_target_successes": sum(wins),
            "oracle_target_observations": len(wins),
            "oracle_target_probability": probability,
            "rule_agreement": sum(agreements) / len(agreements),
            "rule_regret": sum(regrets) / len(regrets),
            "interaction_direction_correct": None,
        }

    assert isinstance(claim, FactorInteractionClaim)
    by_round_context: dict[
        tuple[int, str], dict[ServingPolicyId, PublicRunMeasurements]
    ] = {}
    for cell in factorial:
        round_index = cell["cell"]["factorial_round"]
        context_key = _context_key(cell["cell"]["workload"]["context"])
        by_round_context[(round_index, context_key)] = _cell_runs(cell)
    differences: list[float] = []
    for round_index in range(8):
        for favored, reference in _matched_context_pairs(claim):
            favored_runs = by_round_context[(round_index, _context_key(favored))]
            reference_runs = by_round_context[(round_index, _context_key(reference))]
            differences.append(
                float(
                    _robust_win(
                        favored_runs[claim.candidate_policy_id],
                        favored_runs[claim.baseline_policy_id],
                    )
                )
                - float(
                    _robust_win(
                        reference_runs[claim.candidate_policy_id],
                        reference_runs[claim.baseline_policy_id],
                    )
                )
            )
    effect = sum(differences) / len(differences)
    return {
        "oracle_label": "true" if effect > 0 else "false",
        "oracle_interaction_effect": effect,
        "oracle_interaction_observations": len(differences),
        "rule_agreement": None,
        "rule_regret": None,
        "interaction_direction_correct": effect > 0,
    }


def exact_binomial_greater(successes: int, observations: int) -> float:
    """One-sided fixed-horizon p-value under the preregistered q=0.5 null."""

    if observations < 0 or not 0 <= successes <= observations:
        raise ValueError("successes must lie in [0, observations]")
    if observations == 0:
        # The preregistered sign test discards exact zero differences.  An
        # all-tie interaction tape contains no evidence against the null.
        return 1.0
    numerator = sum(
        math.comb(observations, value) for value in range(successes, observations + 1)
    )
    return math.ldexp(float(numerator), -observations)


@dataclass(frozen=True)
class ClaimEvaluation:
    episode_id: str
    claim_id: str
    claim_sequence: int
    claim_type: Literal["factor_interaction", "conditional_policy_rule"]
    oracle_label: OracleLabel
    fixed_tape_successes: int
    fixed_tape_observations: int
    evidence_tree_state: Literal["supported", "inconclusive", "rejected"]
    evidence_tree_observations: int
    fixed_tape_total: int | None = None
    fixed_tape_ties: int = 0
    rule_agreement: float | None = None
    rule_regret: float | None = None
    interaction_direction_correct: bool | None = None

    def __post_init__(self) -> None:
        if not self.episode_id or not self.claim_id:
            raise ValueError("claim evaluation identifiers must be nonempty")
        if not 1 <= self.claim_sequence <= CLAIM_LIMIT:
            raise ValueError("claim sequence exceeds the four-slot episode family")
        if self.oracle_label not in {"true", "false", "indeterminate"}:
            raise ValueError("invalid oracle label")
        if self.fixed_tape_observations < 0 or not (
            0 <= self.fixed_tape_successes <= self.fixed_tape_observations
        ):
            raise ValueError("invalid fixed confirmation tape counts")
        total = (
            self.fixed_tape_observations
            if self.fixed_tape_total is None
            else self.fixed_tape_total
        )
        if (
            isinstance(total, bool)
            or not isinstance(total, int)
            or total < self.fixed_tape_observations
            or isinstance(self.fixed_tape_ties, bool)
            or not isinstance(self.fixed_tape_ties, int)
            or self.fixed_tape_ties < 0
            or self.fixed_tape_observations + self.fixed_tape_ties != total
        ):
            raise ValueError("fixed tape total/tie accounting is inconsistent")
        object.__setattr__(self, "fixed_tape_total", total)
        if self.evidence_tree_observations < 0:
            raise ValueError("EvidenceTree observation count cannot be negative")
        if self.claim_type == "conditional_policy_rule":
            if self.fixed_tape_ties != 0:
                raise ValueError("Bernoulli rule tapes cannot contain ties")
            if self.rule_agreement is None or self.rule_regret is None:
                raise ValueError("rule claims require oracle agreement and regret")
            if not 0 <= self.rule_agreement <= 1 or self.rule_regret < 0:
                raise ValueError("invalid oracle rule metrics")
            if self.interaction_direction_correct is not None:
                raise ValueError("rule claims cannot carry interaction accuracy")
        else:
            if self.interaction_direction_correct is None:
                raise ValueError("interaction claims require a direction-accuracy label")
            if self.rule_agreement is not None or self.rule_regret is not None:
                raise ValueError("interaction claims cannot carry rule metrics")


def _mean(values: Sequence[float]) -> float | None:
    return None if not values else sum(values) / len(values)


def _policy_metrics(
    claims: Sequence[ClaimEvaluation], published: set[tuple[str, str]]
) -> dict[str, Any]:
    selected = [
        claim
        for claim in claims
        if (claim.episode_id, claim.claim_id) in published
    ]
    true_count = sum(claim.oracle_label == "true" for claim in selected)
    false_count = sum(claim.oracle_label == "false" for claim in selected)
    indeterminate_count = sum(claim.oracle_label == "indeterminate" for claim in selected)
    adjudicated = true_count + false_count
    return {
        "published": len(selected),
        "true_publications": true_count,
        "false_publications": false_count,
        "indeterminate_publications": indeterminate_count,
        "publications_without_oracle_support": false_count + indeterminate_count,
        "precision_among_adjudicated": (
            None if not adjudicated else true_count / adjudicated
        ),
        "false_publication_rate_among_adjudicated": (
            None if not adjudicated else false_count / adjudicated
        ),
    }


def evaluate_publication_policies(claims: Sequence[ClaimEvaluation]) -> dict[str, Any]:
    """Apply three publication policies to one shared registered-claim stream."""

    identifiers = [(claim.episode_id, claim.claim_id) for claim in claims]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("claim identifiers must be unique within their episode")
    sequences: dict[str, set[int]] = {}
    for claim in claims:
        occupied = sequences.setdefault(claim.episode_id, set())
        if claim.claim_sequence in occupied:
            raise ValueError("each episode claim sequence may be used only once")
        occupied.add(claim.claim_sequence)
    naive = set(identifiers)
    fixed = {
        identifier
        for identifier, claim in zip(identifiers, claims, strict=True)
        if exact_binomial_greater(
            claim.fixed_tape_successes, claim.fixed_tape_observations
        )
        <= 0.05 / CLAIM_LIMIT
    }
    evidence_tree = {
        identifier
        for identifier, claim in zip(identifiers, claims, strict=True)
        if claim.evidence_tree_state == "supported"
    }
    rules = [claim for claim in claims if claim.claim_type == "conditional_policy_rule"]
    interactions = [claim for claim in claims if claim.claim_type == "factor_interaction"]
    counts = {
        label: sum(claim.oracle_label == label for claim in claims)
        for label in ("true", "false", "indeterminate")
    }
    record: dict[str, Any] = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "design": {
            "shared_registered_claim_stream": True,
            "agent_receives_only_evidence_tree_feedback": True,
            "fixed_holdout_alpha_per_episode_claim_slot": 0.05 / CLAIM_LIMIT,
            "fixed_holdout_uses_complete_tape": True,
            "interaction_fixed_test": (
                "one-sided exact sign test after discarding zero differences"
            ),
        },
        "registered_claims": {"total": len(claims), **counts},
        "publication_policies": {
            "naive": _policy_metrics(claims, naive),
            "fixed_holdout_bonferroni": _policy_metrics(claims, fixed),
            "evidence_tree": {
                **_policy_metrics(claims, evidence_tree),
                "confirmation_observations": sum(
                    claim.evidence_tree_observations for claim in claims
                ),
            },
        },
        "fixed_holdout_accounting": {
            "tape_observations": sum(
                int(claim.fixed_tape_total or 0) for claim in claims
            ),
            "effective_non_tie_trials": sum(
                claim.fixed_tape_observations for claim in claims
            ),
            "interaction_ties": sum(claim.fixed_tape_ties for claim in interactions),
        },
        "oracle_scientific_metrics": {
            "interaction_claims": len(interactions),
            "interaction_direction_accuracy": _mean(
                [float(claim.interaction_direction_correct) for claim in interactions]
            ),
            "conditional_rule_claims": len(rules),
            "mean_eight_context_rule_agreement": _mean(
                [float(claim.rule_agreement) for claim in rules]
            ),
            "mean_rule_regret": _mean([float(claim.rule_regret) for claim in rules]),
        },
    }
    record["metrics_sha256"] = digest_json(record)
    return record
