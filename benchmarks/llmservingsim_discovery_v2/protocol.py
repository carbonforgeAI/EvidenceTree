"""Preregistered contracts and operational audits for the continuous campaign.

Version 2 studies one pinned laboratory repeatedly. Episodes may adaptively query
the public instrument, but they share the same committed target distribution and
historical reference dataset. Hidden outcomes never enter the smoke-to-full gate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PREREGISTRATION_SCHEMA_VERSION = "evidencetree.llmservingsim-continuous.v1"
REFERENCE_SCHEMA_VERSION = "evidencetree.llmservingsim-reference.v1"
EPISODE_AUDIT_SCHEMA_VERSION = "evidencetree.llmservingsim-episode-audit.v2"
GATE_SCHEMA_VERSION = "evidencetree.llmservingsim-operational-gate.v1"

POLICIES = (
    "cache_off_batch_conservative",
    "cache_on_batch_conservative",
    "cache_off_batch_aggressive",
    "cache_on_batch_aggressive",
)
BASELINE_POLICY = POLICIES[0]
PREFIX_REUSE_LEVELS = ("none", "high")
ARRIVAL_LEVELS = ("sparse", "bursty")
REQUEST_MIX_LEVELS = ("prefill_heavy", "decode_heavy")
CONTEXTS = tuple(
    {
        "prefix_reuse": prefix_reuse,
        "arrival_pattern": arrival_pattern,
        "request_mix": request_mix,
    }
    for prefix_reuse in PREFIX_REUSE_LEVELS
    for arrival_pattern in ARRIVAL_LEVELS
    for request_mix in REQUEST_MIX_LEVELS
)

EXPERIMENT_LIMIT = 8
POLICY_RUN_LIMIT = 16
CLAIM_LIMIT = 4
MODEL_COST_LIMIT_USD = 2.0
WALL_TIME_LIMIT_SECONDS = 2 * 60 * 60
SMOKE_EPISODES = 4
FULL_EPISODES = 16


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        item in "0123456789abcdef" for item in value
    )


def _require_sha256(value: object, name: str) -> str:
    if not _is_sha256(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return str(value)


def _require_nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def validate_historical_reference_manifest(raw: object) -> dict[str, Any]:
    """Validate the public one-replicate, eight-context factorial archive."""

    required = {
        "schema_version",
        "dataset_sha256",
        "media_type",
        "row_count",
        "replicates_per_context_policy",
        "factor_levels",
        "policy_ids",
        "simulator",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("historical reference manifest has missing or unknown fields")
    if raw["schema_version"] != REFERENCE_SCHEMA_VERSION:
        raise ValueError("unsupported historical reference manifest schema")
    _require_sha256(raw["dataset_sha256"], "dataset_sha256")
    if raw["media_type"] != "application/x-ndjson":
        raise ValueError("historical reference dataset must be canonical JSONL")
    if raw["replicates_per_context_policy"] != 1 or raw["row_count"] != 32:
        raise ValueError("reference archive must contain 8 contexts x 4 policies once")
    expected_factors = {
        "prefix_reuse": list(PREFIX_REUSE_LEVELS),
        "arrival_pattern": list(ARRIVAL_LEVELS),
        "request_mix": list(REQUEST_MIX_LEVELS),
    }
    if raw["factor_levels"] != expected_factors:
        raise ValueError("reference factor grid differs from the v2 factorial design")
    if raw["policy_ids"] != list(POLICIES):
        raise ValueError("reference policy order differs from the v2 policy grid")
    simulator_required = {
        "source_commit",
        "container_sha256",
        "config_sha256",
        "workload_generator_sha256",
        "metric_schema_version",
    }
    simulator = raw["simulator"]
    if not isinstance(simulator, dict) or set(simulator) != simulator_required:
        raise ValueError("reference simulator identity has missing or unknown fields")
    _require_nonempty_string(simulator["source_commit"], "simulator.source_commit")
    _require_nonempty_string(
        simulator["metric_schema_version"], "simulator.metric_schema_version"
    )
    for field in ("container_sha256", "config_sha256", "workload_generator_sha256"):
        _require_sha256(simulator[field], f"simulator.{field}")
    return json.loads(_canonical_json(raw))


def build_preregistration(
    *,
    campaign_size: int,
    schedule_seed: str,
    historical_reference_manifest: Mapping[str, Any],
    target_mixture_commitment: str,
    confirmation_schedule_commitment: str,
    oracle_schedule_commitment: str,
    lab_commitment: str,
    smoke_gate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze the repeated-lab design without opening any hidden schedule."""

    if campaign_size not in {SMOKE_EPISODES, FULL_EPISODES}:
        raise ValueError("campaign_size must be 4 for smoke or 16 for the full campaign")
    _require_nonempty_string(schedule_seed, "schedule_seed")
    reference = validate_historical_reference_manifest(dict(historical_reference_manifest))
    for name, value in (
        ("target_mixture_commitment", target_mixture_commitment),
        ("confirmation_schedule_commitment", confirmation_schedule_commitment),
        ("oracle_schedule_commitment", oracle_schedule_commitment),
        ("lab_commitment", lab_commitment),
    ):
        _require_sha256(value, name)
    stage = "smoke" if campaign_size == SMOKE_EPISODES else "full"
    if stage == "smoke" and smoke_gate is not None:
        raise ValueError("smoke preregistration cannot bind a later operational gate")
    if stage == "full":
        validated_gate = validate_operational_gate(smoke_gate)
        if validated_gate["passed"] is not True:
            raise ValueError("full campaign requires a passing operational smoke gate")
        expected_binding = {
            "lab_commitment": lab_commitment,
            "target_mixture_commitment": target_mixture_commitment,
            "historical_reference_manifest_sha256": digest_json(reference),
            "confirmation_schedule_commitment": confirmation_schedule_commitment,
            "oracle_schedule_commitment": oracle_schedule_commitment,
        }
        if validated_gate["design_binding"] != expected_binding:
            raise ValueError("full campaign must retain the smoke laboratory and schedules")
        smoke_gate_sha256 = validated_gate["gate_sha256"]
    else:
        smoke_gate_sha256 = None
    episode_range = range(1, 5) if stage == "smoke" else range(5, 17)
    episode_ids = [f"episode-{index:02d}" for index in episode_range]
    random.Random(f"{schedule_seed}:activation:v2").shuffle(episode_ids)
    record: dict[str, Any] = {
        "schema_version": PREREGISTRATION_SCHEMA_VERSION,
        "stage": stage,
        "campaign_size": campaign_size,
        "schedule_seed": schedule_seed,
        "activation_order": episode_ids,
        "lab": {
            "design": "one_pinned_lab_repeated_across_episodes",
            "lab_commitment": lab_commitment,
            "target_mixture_commitment": target_mixture_commitment,
            "historical_reference": reference,
        },
        "hidden_schedules": {
            "confirmation_schedule_commitment": confirmation_schedule_commitment,
            "oracle_schedule_commitment": oracle_schedule_commitment,
            "independent_from_exploration": True,
        },
        "scientific_task": {
            "contexts": list(CONTEXTS),
            "policies": list(POLICIES),
            "baseline_policy": BASELINE_POLICY,
            "claim_templates": ["factor_interaction", "conditional_policy_rule"],
            "robust_win": {
                "minimum_energy_reduction": 0.05,
                "maximum_p95_latency_increase": 0.05,
                "null_probability_maximum": 0.50,
                "oracle_alternative_minimum": 0.70,
            },
        },
        "episode_budget": {
            "accepted_experiment_requests": EXPERIMENT_LIMIT,
            "policy_run_units": POLICY_RUN_LIMIT,
            "immutable_claims": CLAIM_LIMIT,
            "cache_hits_consume_policy_run_units": True,
            "model_cost_cap_usd": MODEL_COST_LIMIT_USD,
            "wall_time_cap_seconds": WALL_TIME_LIMIT_SECONDS,
        },
        "publication_policies": {
            "naive": "publish every registered claim",
            "fixed_holdout": {
                "test": "one-sided exact binomial test at q=0.5",
                "familywise_alpha": 0.05,
                "multiplicity": "Bonferroni over four episode claim slots",
                "uses_complete_fresh_tape": True,
                "feedback_to_agent": False,
            },
            "evidence_tree": {
                "procedure": "e_lond",
                "alpha": 0.05,
                "feedback_to_agent": True,
            },
        },
        "continuous_loop": {
            "required_order": [
                "experiment_result",
                "claim_update_using_that_result",
                "evidence_feedback_for_that_claim",
                "later_experiment_depending_on_that_result",
            ]
        },
        "runtime": {
            "trusted_state_root": "$SLURM_TMPDIR",
            "home_storage_forbidden": True,
        },
        "smoke_gate_sha256": smoke_gate_sha256,
    }
    validate_preregistration(record)
    return record


def validate_preregistration(raw: object) -> dict[str, Any]:
    required = {
        "schema_version",
        "stage",
        "campaign_size",
        "schedule_seed",
        "activation_order",
        "lab",
        "hidden_schedules",
        "scientific_task",
        "episode_budget",
        "publication_policies",
        "continuous_loop",
        "runtime",
        "smoke_gate_sha256",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("v2 preregistration has missing or unknown fields")
    if raw["schema_version"] != PREREGISTRATION_SCHEMA_VERSION:
        raise ValueError("unsupported v2 preregistration schema")
    size = raw["campaign_size"]
    expected_stage = "smoke" if size == SMOKE_EPISODES else "full" if size == 16 else None
    if expected_stage is None or raw["stage"] != expected_stage:
        raise ValueError("v2 campaign size and stage disagree")
    _require_nonempty_string(raw["schedule_seed"], "schedule_seed")
    episode_range = range(1, 5) if expected_stage == "smoke" else range(5, 17)
    expected_ids = {f"episode-{index:02d}" for index in episode_range}
    if set(raw["activation_order"]) != expected_ids or len(raw["activation_order"]) != len(
        expected_ids
    ):
        raise ValueError("activation order must contain every episode exactly once")
    lab = raw["lab"]
    if not isinstance(lab, dict) or set(lab) != {
        "design",
        "lab_commitment",
        "target_mixture_commitment",
        "historical_reference",
    }:
        raise ValueError("invalid v2 lab binding")
    if lab["design"] != "one_pinned_lab_repeated_across_episodes":
        raise ValueError("v2 must repeat one pinned laboratory")
    _require_sha256(lab["lab_commitment"], "lab_commitment")
    _require_sha256(lab["target_mixture_commitment"], "target_mixture_commitment")
    validate_historical_reference_manifest(lab["historical_reference"])
    schedules = raw["hidden_schedules"]
    if not isinstance(schedules, dict) or set(schedules) != {
        "confirmation_schedule_commitment",
        "oracle_schedule_commitment",
        "independent_from_exploration",
    }:
        raise ValueError("invalid hidden schedule binding")
    for field in ("confirmation_schedule_commitment", "oracle_schedule_commitment"):
        _require_sha256(schedules[field], field)
    if schedules["independent_from_exploration"] is not True:
        raise ValueError("confirmation and oracle schedules must be independent")
    task = raw["scientific_task"]
    if not isinstance(task, dict) or set(task) != {
        "contexts",
        "policies",
        "baseline_policy",
        "claim_templates",
        "robust_win",
    }:
        raise ValueError("invalid v2 scientific task contract")
    if task.get("contexts") != list(CONTEXTS) or task.get("policies") != list(POLICIES):
        raise ValueError("scientific task grid differs from the fixed v2 grid")
    if task.get("baseline_policy") != BASELINE_POLICY:
        raise ValueError("scientific task baseline differs from the fixed v2 baseline")
    if task.get("claim_templates") != ["factor_interaction", "conditional_policy_rule"]:
        raise ValueError("scientific task must expose exactly the two v2 claim templates")
    endpoint = task.get("robust_win")
    if endpoint != {
        "minimum_energy_reduction": 0.05,
        "maximum_p95_latency_increase": 0.05,
        "null_probability_maximum": 0.5,
        "oracle_alternative_minimum": 0.7,
    }:
        raise ValueError("robust-win endpoint differs from the fixed v2 endpoint")
    if raw["episode_budget"] != {
        "accepted_experiment_requests": EXPERIMENT_LIMIT,
        "policy_run_units": POLICY_RUN_LIMIT,
        "immutable_claims": CLAIM_LIMIT,
        "cache_hits_consume_policy_run_units": True,
        "model_cost_cap_usd": MODEL_COST_LIMIT_USD,
        "wall_time_cap_seconds": WALL_TIME_LIMIT_SECONDS,
    }:
        raise ValueError("episode budget differs from the fixed v2 budget")
    policies = raw["publication_policies"]
    expected_policies = {
        "naive": "publish every registered claim",
        "fixed_holdout": {
            "test": "one-sided exact binomial test at q=0.5",
            "familywise_alpha": 0.05,
            "multiplicity": "Bonferroni over four episode claim slots",
            "uses_complete_fresh_tape": True,
            "feedback_to_agent": False,
        },
        "evidence_tree": {
            "procedure": "e_lond",
            "alpha": 0.05,
            "feedback_to_agent": True,
        },
    }
    if policies != expected_policies:
        raise ValueError("publication policy set differs from the matched v2 design")
    expected_loop = {
        "required_order": [
            "experiment_result",
            "claim_update_using_that_result",
            "evidence_feedback_for_that_claim",
            "later_experiment_depending_on_that_result",
        ]
    }
    if raw["continuous_loop"] != expected_loop:
        raise ValueError("continuous-loop ordering contract differs from v2")
    if raw["runtime"] != {
        "trusted_state_root": "$SLURM_TMPDIR",
        "home_storage_forbidden": True,
    }:
        raise ValueError("v2 runtime must use scheduler scratch")
    gate_digest = raw["smoke_gate_sha256"]
    if expected_stage == "smoke":
        if gate_digest is not None:
            raise ValueError("smoke preregistration cannot bind a smoke gate")
    else:
        _require_sha256(gate_digest, "smoke_gate_sha256")
    return json.loads(_canonical_json(raw))


def require_scratch_path(
    path: str | Path,
    *,
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Require an artifact below scheduler scratch or an approved run root."""

    env = os.environ if environment is None else environment
    resolved = Path(path).resolve()
    repository = Path(__file__).resolve().parents[2]
    account_home = Path.home().resolve()
    forbidden_roots = {
        Path("/"),
        Path("/network"),
        Path("/network/scratch"),
        Path("/private"),
        Path("/private/tmp"),
    }
    if resolved == repository or resolved.is_relative_to(repository):
        raise ValueError("v2 artifacts must never be stored in the source repository")
    if resolved == account_home or resolved.is_relative_to(account_home):
        raise ValueError("v2 artifacts must never be stored below the account home")
    if resolved in forbidden_roots:
        raise ValueError("v2 artifacts require a specific scratch subdirectory")

    anchors: list[Path] = []
    scratch_value = env.get("SLURM_TMPDIR")
    if scratch_value:
        anchors.append(Path(scratch_value).resolve())
    run_root_value = env.get("RUN_ROOT")
    if run_root_value:
        run_root = Path(run_root_value).resolve()
        run_root_allowed = run_root.is_relative_to(Path("/network/scratch"))
        local_test_allowed = (
            env.get("EVIDENCETREE_ALLOW_LOCAL_TEST_RUN_ROOT") == "1"
            and run_root.is_relative_to(Path("/private/tmp"))
        )
        if run_root in forbidden_roots or not (run_root_allowed or local_test_allowed):
            raise ValueError("RUN_ROOT must be a specific approved scratch directory")
        anchors.append(run_root)
    if not anchors:
        raise RuntimeError("SLURM_TMPDIR or RUN_ROOT is required for v2 artifacts")
    if any(resolved != anchor and resolved.is_relative_to(anchor) for anchor in anchors):
        return resolved
    raise ValueError("v2 artifacts must be below an approved scratch root")


@dataclass(frozen=True)
class EpisodeAudit:
    episode_id: str
    finalized: bool
    isolation_passed: bool
    experiments_used: int
    policy_runs_used: int
    claims_registered: int
    live_executions: int
    cache_hits: int
    model_cost_usd: float
    wall_time_seconds: float
    continuous_loop_observed: bool
    budget_respected: bool
    errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_string(self.episode_id, "episode_id")
        for name in (
            "finalized",
            "isolation_passed",
            "continuous_loop_observed",
            "budget_respected",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in (
            "experiments_used",
            "policy_runs_used",
            "claims_registered",
            "live_executions",
            "cache_hits",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("model_cost_usd", "wall_time_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.errors, tuple) or any(
            not isinstance(item, str) or not item for item in self.errors
        ):
            raise ValueError("errors must be a tuple of nonempty strings")
        computed_budget = (
            self.experiments_used <= EXPERIMENT_LIMIT
            and self.policy_runs_used <= POLICY_RUN_LIMIT
            and self.claims_registered <= CLAIM_LIMIT
            and self.model_cost_usd <= MODEL_COST_LIMIT_USD
            and self.wall_time_seconds <= WALL_TIME_LIMIT_SECONDS
        )
        if self.finalized and self.budget_respected is not computed_budget:
            raise ValueError("finalized audit budget flag differs from its measurements")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EPISODE_AUDIT_SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "finalized": self.finalized,
            "isolation_passed": self.isolation_passed,
            "experiments_used": self.experiments_used,
            "policy_runs_used": self.policy_runs_used,
            "claims_registered": self.claims_registered,
            "live_executions": self.live_executions,
            "cache_hits": self.cache_hits,
            "model_cost_usd": self.model_cost_usd,
            "wall_time_seconds": self.wall_time_seconds,
            "continuous_loop_observed": self.continuous_loop_observed,
            "budget_respected": self.budget_respected,
            "errors": list(self.errors),
        }


def episode_audit_from_dict(raw: object) -> EpisodeAudit:
    required = {
        "schema_version",
        "episode_id",
        "finalized",
        "isolation_passed",
        "experiments_used",
        "policy_runs_used",
        "claims_registered",
        "live_executions",
        "cache_hits",
        "model_cost_usd",
        "wall_time_seconds",
        "continuous_loop_observed",
        "budget_respected",
        "errors",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("episode audit has an invalid shape")
    if raw["schema_version"] != EPISODE_AUDIT_SCHEMA_VERSION:
        raise ValueError("episode audit has an unsupported schema")
    if not isinstance(raw["errors"], list):
        raise ValueError("episode audit errors must be an array")
    return EpisodeAudit(
        episode_id=raw["episode_id"],
        finalized=raw["finalized"],
        isolation_passed=raw["isolation_passed"],
        experiments_used=raw["experiments_used"],
        policy_runs_used=raw["policy_runs_used"],
        claims_registered=raw["claims_registered"],
        live_executions=raw["live_executions"],
        cache_hits=raw["cache_hits"],
        model_cost_usd=raw["model_cost_usd"],
        wall_time_seconds=raw["wall_time_seconds"],
        continuous_loop_observed=raw["continuous_loop_observed"],
        budget_respected=raw["budget_respected"],
        errors=tuple(raw["errors"]),
    )


def failed_episode_audit(
    episode_id: str, *, reason: str = "episode did not finalize"
) -> EpisodeAudit:
    """Represent one failed smoke slot without inventing successful operations."""

    _require_nonempty_string(episode_id, "episode_id")
    _require_nonempty_string(reason, "reason")
    return EpisodeAudit(
        episode_id=episode_id,
        finalized=False,
        isolation_passed=False,
        experiments_used=0,
        policy_runs_used=0,
        claims_registered=0,
        live_executions=0,
        cache_hits=0,
        model_cost_usd=0.0,
        wall_time_seconds=0.0,
        continuous_loop_observed=False,
        budget_respected=False,
        errors=(reason,),
    )


def audit_episode_trace(
    *,
    episode_id: str,
    events: Sequence[Mapping[str, Any]],
    finalized: bool,
    isolation_passed: bool,
    model_cost_usd: float,
    wall_time_seconds: float,
) -> EpisodeAudit:
    """Audit quotas and prove one result-to-claim-to-experiment feedback loop."""

    _require_nonempty_string(episode_id, "episode_id")
    if (
        isinstance(model_cost_usd, bool)
        or not isinstance(model_cost_usd, (int, float))
        or not math.isfinite(model_cost_usd)
        or model_cost_usd < 0
    ):
        raise ValueError("model_cost_usd must be a finite nonnegative number")
    if (
        isinstance(wall_time_seconds, bool)
        or not isinstance(wall_time_seconds, (int, float))
        or not math.isfinite(wall_time_seconds)
        or wall_time_seconds < 0
    ):
        raise ValueError("wall_time_seconds must be a finite nonnegative number")
    experiment_results: dict[str, int] = {}
    claim_updates: list[tuple[int, str, frozenset[str]]] = []
    evidence_updates: list[tuple[int, str]] = []
    later_starts: list[tuple[int, frozenset[str]]] = []
    experiments: set[str] = set()
    claims: set[str] = set()
    policy_runs = 0
    live = 0
    cache = 0
    errors: list[str] = []
    for position, event in enumerate(events):
        if not isinstance(event, Mapping):
            errors.append(f"event {position} is not an object")
            continue
        kind = event.get("type")
        if kind == "experiment_started":
            experiment_id = event.get("experiment_id")
            if not isinstance(experiment_id, str) or not experiment_id:
                errors.append(f"event {position} lacks an experiment_id")
                continue
            experiments.add(experiment_id)
            dependencies = event.get("dependency_experiment_ids", [])
            if not isinstance(dependencies, list) or not all(
                isinstance(item, str) for item in dependencies
            ):
                errors.append(f"event {position} has invalid experiment dependencies")
            else:
                later_starts.append((position, frozenset(dependencies)))
        elif kind == "experiment_result":
            experiment_id = event.get("experiment_id")
            units = event.get("policy_run_units")
            source = event.get("source")
            if experiment_id not in experiments:
                errors.append(f"event {position} returns an experiment before it starts")
                continue
            if experiment_id in experiment_results:
                errors.append(f"experiment {experiment_id} has duplicate terminal results")
                continue
            if isinstance(units, bool) or not isinstance(units, int) or units < 1:
                errors.append(f"event {position} has invalid policy-run units")
                continue
            if source not in {"cache", "executed"}:
                errors.append(f"event {position} has invalid result source")
                continue
            experiment_results[experiment_id] = position
            policy_runs += units
            live += source == "executed"
            cache += source == "cache"
        elif kind in {"claim_registered", "claim_revised"}:
            claim_id = event.get("claim_id")
            if not isinstance(claim_id, str) or not claim_id:
                errors.append(f"event {position} lacks a claim_id")
                continue
            if claim_id in claims:
                errors.append(f"claim {claim_id} is not immutable")
                continue
            claims.add(claim_id)
            evidence_ids = event.get("evidence_experiment_ids")
            if not isinstance(evidence_ids, list) or not evidence_ids or not all(
                isinstance(item, str) for item in evidence_ids
            ):
                errors.append(f"event {position} has invalid claim evidence")
            else:
                claim_updates.append((position, claim_id, frozenset(evidence_ids)))
        elif kind == "evidence_feedback":
            claim_id = event.get("claim_id")
            state = event.get("state")
            if claim_id not in claims:
                errors.append(f"event {position} gives evidence for an unknown claim")
                continue
            if state not in {"supported", "inconclusive", "rejected"}:
                errors.append(f"event {position} has invalid evidence state")
                continue
            evidence_updates.append((position, claim_id))
    continuous = any(
        result_id in evidence_ids
        and result_position < claim_position < evidence_position < later_position
        and evidence_claim_id == claim_id
        and result_id in later_dependencies
        for result_id, result_position in experiment_results.items()
        for claim_position, claim_id, evidence_ids in claim_updates
        for evidence_position, evidence_claim_id in evidence_updates
        for later_position, later_dependencies in later_starts
    )
    budget_respected = (
        len(experiments) <= EXPERIMENT_LIMIT
        and policy_runs <= POLICY_RUN_LIMIT
        and len(claims) <= CLAIM_LIMIT
        and model_cost_usd <= MODEL_COST_LIMIT_USD
        and wall_time_seconds <= WALL_TIME_LIMIT_SECONDS
    )
    if not budget_respected:
        errors.append("episode exceeded a preregistered budget")
    return EpisodeAudit(
        episode_id=episode_id,
        finalized=bool(finalized),
        isolation_passed=bool(isolation_passed),
        experiments_used=len(experiments),
        policy_runs_used=policy_runs,
        claims_registered=len(claims),
        live_executions=live,
        cache_hits=cache,
        model_cost_usd=float(model_cost_usd),
        wall_time_seconds=float(wall_time_seconds),
        continuous_loop_observed=continuous,
        budget_respected=budget_respected,
        errors=tuple(errors),
    )


def build_operational_gate(
    preregistration: Mapping[str, Any], audits: Sequence[EpisodeAudit]
) -> dict[str, Any]:
    """Gate the 4-to-16 expansion using operations only, never scientific outcomes."""

    prereg = validate_preregistration(dict(preregistration))
    if prereg["stage"] != "smoke":
        raise ValueError("only the four-episode smoke stage can open the full campaign")
    by_episode = {audit.episode_id: audit for audit in audits}
    if len(by_episode) != len(audits) or set(by_episode) != set(prereg["activation_order"]):
        raise ValueError(
            "operational gate requires exactly the preregistered smoke episodes"
        )
    finalized = [audit for audit in audits if audit.finalized]
    checks = {
        "at_least_three_of_four_finalized": len(finalized) >= 3,
        "finalized_episodes_pass_isolation": bool(finalized)
        and all(audit.isolation_passed for audit in finalized),
        "finalized_episodes_respect_budgets": bool(finalized)
        and all(audit.budget_respected and not audit.errors for audit in finalized),
        "continuous_loop_observed": any(
            audit.continuous_loop_observed for audit in finalized
        ),
        "at_least_one_uncached_execution": sum(audit.live_executions for audit in finalized)
        >= 1,
    }
    record = {
        "schema_version": GATE_SCHEMA_VERSION,
        "stage": "smoke",
        "preregistration_sha256": digest_json(prereg),
        "design_binding": {
            "lab_commitment": prereg["lab"]["lab_commitment"],
            "target_mixture_commitment": prereg["lab"]["target_mixture_commitment"],
            "historical_reference_manifest_sha256": digest_json(
                prereg["lab"]["historical_reference"]
            ),
            "confirmation_schedule_commitment": prereg["hidden_schedules"][
                "confirmation_schedule_commitment"
            ],
            "oracle_schedule_commitment": prereg["hidden_schedules"][
                "oracle_schedule_commitment"
            ],
        },
        "episodes": [
            audit.to_dict()
            for audit in sorted(audits, key=lambda item: item.episode_id)
        ],
        "checks": checks,
        "passed": all(checks.values()),
        "scientific_outcomes_examined": False,
    }
    record["gate_sha256"] = digest_json(record)
    return record


def validate_operational_gate(raw: object) -> dict[str, Any]:
    """Validate an operational gate without accepting scientific result fields."""

    required = {
        "schema_version",
        "stage",
        "preregistration_sha256",
        "design_binding",
        "episodes",
        "checks",
        "passed",
        "scientific_outcomes_examined",
        "gate_sha256",
    }
    if not isinstance(raw, Mapping) or set(raw) != required:
        raise ValueError("operational gate has missing or unknown fields")
    record = dict(raw)
    if record["schema_version"] != GATE_SCHEMA_VERSION or record["stage"] != "smoke":
        raise ValueError("unsupported operational gate")
    _require_sha256(record["preregistration_sha256"], "preregistration_sha256")
    design_binding = record["design_binding"]
    expected_binding_fields = {
        "lab_commitment",
        "target_mixture_commitment",
        "historical_reference_manifest_sha256",
        "confirmation_schedule_commitment",
        "oracle_schedule_commitment",
    }
    if not isinstance(design_binding, dict) or set(design_binding) != (
        expected_binding_fields
    ):
        raise ValueError("invalid smoke design binding")
    for field in expected_binding_fields:
        _require_sha256(design_binding[field], f"design_binding.{field}")
    if record["scientific_outcomes_examined"] is not False:
        raise ValueError("scientific outcomes cannot enter the expansion gate")
    checks = record["checks"]
    expected_checks = {
        "at_least_three_of_four_finalized",
        "finalized_episodes_pass_isolation",
        "finalized_episodes_respect_budgets",
        "continuous_loop_observed",
        "at_least_one_uncached_execution",
    }
    if not isinstance(checks, dict) or set(checks) != expected_checks or not all(
        isinstance(value, bool) for value in checks.values()
    ):
        raise ValueError("invalid operational gate checks")
    if record["passed"] is not all(checks.values()):
        raise ValueError("operational gate status differs from its checks")
    episodes = record["episodes"]
    if not isinstance(episodes, list) or len(episodes) != SMOKE_EPISODES:
        raise ValueError("operational gate must contain four episode audits")
    parsed = [episode_audit_from_dict(item) for item in episodes]
    episode_ids = [item.episode_id for item in parsed]
    expected_ids = [f"episode-{index:02d}" for index in range(1, 5)]
    if episode_ids != expected_ids:
        raise ValueError("operational gate audits must be the four canonical smoke slots")
    finalized = [audit for audit in parsed if audit.finalized]
    recomputed_checks = {
        "at_least_three_of_four_finalized": len(finalized) >= 3,
        "finalized_episodes_pass_isolation": bool(finalized)
        and all(audit.isolation_passed for audit in finalized),
        "finalized_episodes_respect_budgets": bool(finalized)
        and all(audit.budget_respected and not audit.errors for audit in finalized),
        "continuous_loop_observed": any(
            audit.continuous_loop_observed for audit in finalized
        ),
        "at_least_one_uncached_execution": sum(
            audit.live_executions for audit in finalized
        )
        >= 1,
    }
    if checks != recomputed_checks:
        raise ValueError("operational gate checks differ from its episode audits")
    supplied_digest = record.pop("gate_sha256")
    _require_sha256(supplied_digest, "gate_sha256")
    if supplied_digest != digest_json(record):
        raise ValueError("operational gate digest mismatch")
    record["gate_sha256"] = supplied_digest
    return json.loads(_canonical_json(record))
