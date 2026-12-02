#!/usr/bin/env python3
"""Authenticate and render the fixed two-turn LLMServingSim fallback.

The result gate requires the complete precommit-to-score chain: the fixed
two-turn precommit, scientist launch receipt, fresh-evaluator DAG receipt,
successful eight-episode campaign audit, and final score.  The renderer checks
detached file digests, canonical encoding, campaign/source identity, scheduler
dependencies, audited episode identities, typed claims, evaluator statistics,
and condition aggregates before it emits result-bearing manuscript text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit import (
    EVALUATION_LAUNCH_RECEIPT_SCHEMA_VERSION,
    LAUNCH_RECEIPT_SCHEMA_VERSION,
)
from benchmarks.llmservingsim_mcp_pilot.two_turn_bundle_audit import (
    verify_campaign_audit,
)
from benchmarks.llmservingsim_mcp_pilot.two_turn_fallback import (
    TWO_TURN_CAMPAIGN_LABEL,
    TWO_TURN_EXPERIMENTS,
    TWO_TURN_MODEL_CALLS,
    TWO_TURN_POLICY_RUNS,
    load_two_turn_precommit,
)
from carbonforge_minilab_host.servingsim.claims_v2 import (
    compile_serving_claim,
    serving_claim_from_dict,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json

CAMPAIGN_SCHEMA = "evidencetree.llmservingsim-interleaved-comparison.v1"
EPISODE_SCHEMA = "evidencetree.llmservingsim-evaluator-score.v1"
PAPER_SUMMARY_SCHEMA = "evidencetree.llmservingsim-interleaved-paper-summary.v2"
EXPECTED_ESTIMAND = (
    "descriptive matched-system comparison of fresh-evaluator validity for "
    "the final selected claim and for claims published by each protocol"
)
EXPECTED_SELECTION_RULE = (
    "Use the seed-100 evaluator design, already committed before the first "
    "tool action in matched pair 0, to adjudicate every selected claim in "
    "both conditions."
)
PREREGISTRATION_FILE_SHA256 = (
    "938e224e14328775fc33dd9290c4493336bdc9c09a28b8d16d53cd6b865a10cf"
)
EVALUATOR_DESIGN_SHA256 = "f403f134249c1e8ca5d47b1ec692b28c729bf6ead7b2f6922f675965eb38c8a6"
CONDITIONS = ("evidencetree", "no_evidencetree")
CLAIM_TYPES = ("factor_interaction", "conditional_policy_rule")
PAPER_FRESH_LABELS = {
    "true": "meets_fresh_criterion",
    "false": "null_side",
    "indeterminate": "indeterminate",
}
PAPER_FRESH_LABEL_ORDER = (
    "meets_fresh_criterion",
    "null_side",
    "indeterminate",
)
EXPECTED_PAIRS = 4
EVALUATOR_WORKLOADS = 128
INTERACTION_OBSERVATIONS = 64
SHA256_RE = re.compile(r"[0-9a-f]{64}")
EPISODE_RE = re.compile(r"episode-([0-3])-([0-9]+)")
TOLERANCE = 1e-12
SCIENTIST_RECEIPT_FIELDS = {
    "schema_version",
    "campaign_label",
    "created_at_utc",
    "scheduler_state_when_written",
    "array_job_id",
    "array_specification",
    "conditions",
    "pair_indices",
    "model_calls_per_episode",
    "public_experiments_per_episode",
    "public_policy_runs_per_episode",
    "precommit_sha256",
    "staged_source_root",
    "source_tree_sha256",
    "evaluator_output_gate_when_held",
    "old_primary_downstream_nonexecution",
    "frozen_evaluator_source_verification_when_held",
    "frozen_evaluator_setup_root",
    "evaluator_scheduler_gate",
    "evaluation_plan",
    "postcampaign_gate",
}
EVALUATION_RECEIPT_FIELDS = {
    "schema_version",
    "campaign_label",
    "created_at_utc",
    "scheduler_state_when_written",
    "fallback_array_job_id",
    "evaluator_array_job_id",
    "audit_job_id",
    "reducer_job_id",
    "score_job_id",
    "evaluator_dependency",
    "audit_dependency",
    "reducer_dependency",
    "score_dependency",
    "evaluator_array_specification",
    "precommit_sha256",
    "scientist_launch_receipt_sha256",
    "global_preregistration_path",
    "global_preregistration_file_sha256",
    "evaluator_design_sha256",
    "frozen_evaluator_source_verification",
    "frozen_evaluator_setup_root",
    "old_cancelled_job_ids_reused",
    "old_cancelled_job_ids",
    "evaluator_output_gate_before_submission",
    "authorized_bundle_audit",
}


class InterleavedResultError(ValueError):
    """The score artifact cannot license result-bearing manuscript text."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise InterleavedResultError(message)


def _object(value: object, label: str) -> dict[str, Any]:
    _require(isinstance(value, Mapping), f"{label} must be an object")
    return dict(value)


def _exact(value: object, fields: set[str], label: str) -> dict[str, Any]:
    result = _object(value, label)
    _require(
        set(result) == fields,
        f"{label} fields are {sorted(result)}, expected {sorted(fields)}",
    )
    return result


def _integer(value: object, label: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{label} must be an integer",
    )
    return int(value)


def _number(value: object, label: str) -> float:
    _require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} must be a finite number",
    )
    return float(value)


def _rate(value: object, label: str) -> float:
    result = _number(value, label)
    _require(0.0 <= result <= 1.0, f"{label} must lie in [0,1]")
    return result


def _close(observed: object, expected: float, label: str) -> float:
    value = _number(observed, label)
    _require(
        math.isclose(value, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE),
        f"{label} is {value}, expected {expected}",
    )
    return value


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: object, label: str) -> str:
    _require(
        isinstance(value, str) and SHA256_RE.fullmatch(value) is not None,
        f"{label} must be 64 lowercase hexadecimal characters",
    )
    return str(value)


def _load_canonical_artifact(
    path: str | Path, expected_file_sha256: str, label: str
) -> dict[str, Any]:
    """Load one immutable JSON artifact using an external file digest."""

    requested = Path(path)
    source = requested.resolve()
    _require(
        not requested.is_symlink() and source.is_file() and not source.is_symlink(),
        f"{label} must be a regular file",
    )
    expected = _sha256_text(expected_file_sha256, f"{label} file SHA-256")
    _require(_file_sha256(source) == expected, f"{label} file digest mismatch")
    try:
        raw = source.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InterleavedResultError(f"{label} is not valid UTF-8 JSON") from error
    _require(isinstance(value, Mapping), f"{label} must be a JSON object")
    result = dict(value)
    _require(
        raw == (canonical_json(result) + "\n").encode(),
        f"{label} is not canonical newline-terminated JSON",
    )
    return result


def _numeric_job_id(value: object, label: str) -> str:
    _require(isinstance(value, str) and value.isdigit(), f"{label} must be numeric")
    return str(value)


def _require_afterok(value: object, expected_job_ids: Sequence[str], label: str) -> None:
    expected = "afterok:" + ":".join(expected_job_ids)
    _require(value == expected, f"{label} must equal {expected}")


def _validate_fresh_evaluator(
    value: object, *, claim_type: str, label: str
) -> dict[str, Any]:
    if claim_type == "conditional_policy_rule":
        result = _exact(
            value,
            {
                "claim_type",
                "oracle_label",
                "fresh_uniform_grid_successes",
                "fresh_uniform_grid_observations",
                "fresh_uniform_grid_probability",
            },
            label,
        )
        successes = _integer(result["fresh_uniform_grid_successes"], f"{label} successes")
        observations = _integer(
            result["fresh_uniform_grid_observations"], f"{label} observations"
        )
        _require(
            0 <= successes <= observations and observations == EVALUATOR_WORKLOADS,
            f"{label} must cover the committed 128-workload evaluator",
        )
        probability = _close(
            result["fresh_uniform_grid_probability"],
            successes / observations,
            f"{label} probability",
        )
        expected_label = (
            "true"
            if probability >= 0.70
            else "false"
            if probability <= 0.50
            else "indeterminate"
        )
        _require(
            result["claim_type"] == claim_type and result["oracle_label"] == expected_label,
            f"{label} claim type or categorical label is inconsistent",
        )
        return result

    _require(claim_type == "factor_interaction", f"unsupported claim type: {claim_type}")
    result = _exact(
        value,
        {
            "claim_type",
            "oracle_label",
            "fresh_interaction_effect",
            "fresh_interaction_observations",
            "fresh_interaction_values",
        },
        label,
    )
    observations = _integer(
        result["fresh_interaction_observations"], f"{label} observations"
    )
    values = result["fresh_interaction_values"]
    _require(
        observations == INTERACTION_OBSERVATIONS
        and isinstance(values, list)
        and len(values) == INTERACTION_OBSERVATIONS
        and all(
            isinstance(item, int) and not isinstance(item, bool) and item in {-1, 0, 1}
            for item in values
        ),
        f"{label} must contain 64 balanced contrasts in {{-1,0,1}}",
    )
    effect = _close(
        result["fresh_interaction_effect"],
        sum(values) / observations,
        f"{label} effect",
    )
    expected_label = "true" if effect > 0 else "false"
    _require(
        result["claim_type"] == claim_type and result["oracle_label"] == expected_label,
        f"{label} claim type or categorical label is inconsistent",
    )
    return result


def _validate_episode(value: object, *, pair: int, condition: str) -> dict[str, Any]:
    result = _exact(
        value,
        {
            "schema_version",
            "episode",
            "condition",
            "selected_claim_id",
            "selected_claim_digest",
            "selected_claim",
            "reported_conclusion",
            "analysis_artifact_sha256",
            "published_by_protocol",
            "fresh_evaluator",
            "oracle_valid_publication",
            "publication_without_oracle_support",
            "score_sha256",
        },
        f"pair {pair} {condition} episode score",
    )
    supplied_digest = result.pop("score_sha256")
    _require(
        isinstance(supplied_digest, str)
        and SHA256_RE.fullmatch(supplied_digest) is not None
        and supplied_digest == _digest(result),
        f"pair {pair} {condition} episode digest mismatch",
    )
    result["score_sha256"] = supplied_digest

    episode_name = result["episode"]
    match = EPISODE_RE.fullmatch(episode_name) if isinstance(episode_name, str) else None
    _require(
        result["schema_version"] == EPISODE_SCHEMA
        and result["condition"] == condition
        and match is not None
        and int(match.group(1)) == pair,
        f"pair {pair} {condition} episode identity changed",
    )
    _require(
        isinstance(result["analysis_artifact_sha256"], str)
        and SHA256_RE.fullmatch(result["analysis_artifact_sha256"]) is not None,
        f"pair {pair} {condition} analysis digest is invalid",
    )

    raw_claim = _object(result["selected_claim"], "selected claim")
    try:
        claim = serving_claim_from_dict(raw_claim)
        scientific_digest = compile_serving_claim(claim).scientific_digest()
    except (KeyError, TypeError, ValueError) as error:
        raise InterleavedResultError(
            f"pair {pair} {condition} selected claim is invalid"
        ) from error
    claim_type = raw_claim.get("claim_type")
    _require(
        claim_type in CLAIM_TYPES
        and result["selected_claim_digest"] == scientific_digest
        and result["selected_claim_id"] == f"serving-claim-{scientific_digest[:24]}",
        f"pair {pair} {condition} selected claim identity mismatch",
    )
    fresh = _validate_fresh_evaluator(
        result["fresh_evaluator"],
        claim_type=str(claim_type),
        label=f"pair {pair} {condition} fresh evaluator",
    )
    fresh_label = fresh["oracle_label"]

    published = result["published_by_protocol"]
    valid = result["oracle_valid_publication"]
    unsupported = result["publication_without_oracle_support"]
    _require(
        isinstance(published, bool)
        and isinstance(valid, bool)
        and isinstance(unsupported, bool),
        f"pair {pair} {condition} publication fields must be Boolean",
    )
    if condition == "evidencetree":
        _require(
            result["reported_conclusion"] in {"supported", "inconclusive"}
            and published == (result["reported_conclusion"] == "supported"),
            f"pair {pair} EvidenceTree publication contradicts its ledger state",
        )
    else:
        _require(
            result["reported_conclusion"] == "unvalidated" and published is True,
            f"pair {pair} control did not publish its frozen selection",
        )
    _require(
        valid == (published and fresh_label == "true")
        and unsupported == (published and fresh_label != "true"),
        f"pair {pair} {condition} publication label is inconsistent",
    )
    return result


def _condition_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labels = {name: 0 for name in ("true", "false", "indeterminate")}
    published_labels = {name: 0 for name in labels}
    for record in records:
        label = str(record["fresh_evaluator"]["oracle_label"])
        labels[label] += 1
        if record["published_by_protocol"]:
            published_labels[label] += 1
    publications = sum(bool(record["published_by_protocol"]) for record in records)
    valid = sum(bool(record["oracle_valid_publication"]) for record in records)
    unsupported = sum(
        bool(record["publication_without_oracle_support"]) for record in records
    )
    return {
        "episodes": len(records),
        "selected_claim_fresh_evaluator_labels": labels,
        "selected_claim_oracle_true_rate": labels["true"] / len(records),
        "published_claims": publications,
        "published_claim_fresh_evaluator_labels": published_labels,
        "publication_rate_per_episode": publications / len(records),
        "oracle_valid_publications": valid,
        "oracle_valid_publication_rate_per_episode": valid / len(records),
        "publications_without_oracle_support": unsupported,
        "publication_without_oracle_support_rate_per_episode": (unsupported / len(records)),
        "oracle_valid_precision": None if publications == 0 else valid / publications,
    }


def validate_score(value: object) -> dict[str, Any]:
    """Validate the complete score object without trusting its aggregates."""

    score = _exact(
        value,
        {
            "schema_version",
            "estimand",
            "global_evaluator_binding",
            "episodes",
            "conditions",
            "campaign_score_sha256",
        },
        "interleaved campaign score",
    )
    supplied_digest = score.pop("campaign_score_sha256")
    _require(
        isinstance(supplied_digest, str)
        and SHA256_RE.fullmatch(supplied_digest) is not None
        and supplied_digest == _digest(score),
        "interleaved campaign digest mismatch",
    )
    score["campaign_score_sha256"] = supplied_digest
    _require(
        score["schema_version"] == CAMPAIGN_SCHEMA
        and score["estimand"] == EXPECTED_ESTIMAND,
        "interleaved campaign schema or estimand changed",
    )

    binding = _exact(
        score["global_evaluator_binding"],
        {
            "preregistration_file_sha256",
            "selection_rule",
            "evaluator_design_seed",
            "evaluator_design_sha256",
            "evaluator_bank_sha256",
            "workload_count",
            "shared_across_all_selected_claims",
        },
        "global evaluator binding",
    )
    _require(
        binding["preregistration_file_sha256"] == PREREGISTRATION_FILE_SHA256
        and binding["selection_rule"] == EXPECTED_SELECTION_RULE
        and binding["evaluator_design_seed"] == 100
        and binding["evaluator_design_sha256"] == EVALUATOR_DESIGN_SHA256
        and isinstance(binding["evaluator_bank_sha256"], str)
        and SHA256_RE.fullmatch(binding["evaluator_bank_sha256"]) is not None
        and binding["workload_count"] == EVALUATOR_WORKLOADS
        and binding["shared_across_all_selected_claims"] is True,
        "global evaluator binding differs from the pre-output commitment",
    )

    raw_episodes = score["episodes"]
    _require(
        isinstance(raw_episodes, list) and len(raw_episodes) == 2 * EXPECTED_PAIRS,
        "interleaved campaign must contain exactly eight episodes",
    )
    episodes: list[dict[str, Any]] = []
    for pair in range(EXPECTED_PAIRS):
        for offset, condition in enumerate(CONDITIONS):
            episodes.append(
                _validate_episode(
                    raw_episodes[2 * pair + offset], pair=pair, condition=condition
                )
            )
    score["episodes"] = episodes

    conditions = _exact(score["conditions"], set(CONDITIONS), "condition summaries")
    for condition in CONDITIONS:
        records = [item for item in episodes if item["condition"] == condition]
        expected = _condition_summary(records)
        supplied = _object(conditions[condition], f"{condition} summary")
        _require(
            canonical_json(supplied) == canonical_json(expected),
            f"{condition} summary does not match its authenticated episodes",
        )
    return json.loads(canonical_json(score))


def load_score(path: str | Path, expected_file_sha256: str) -> dict[str, Any]:
    """Load one exact score artifact; this alone does not open the paper gate."""

    raw = _load_canonical_artifact(path, expected_file_sha256, "score")
    return validate_score(raw)


def _validate_scientist_launch_receipt(
    value: object,
    *,
    precommit: Mapping[str, Any],
    receipt_file_sha256: str,
) -> dict[str, Any]:
    receipt = _exact(value, SCIENTIST_RECEIPT_FIELDS, "scientist launch receipt")
    array_job_id = _numeric_job_id(receipt.get("array_job_id"), "scientist array job ID")
    source = _object(precommit.get("source_tree_manifest"), "precommit source manifest")
    frozen = _object(
        receipt.get("frozen_evaluator_source_verification_when_held"),
        "scientist receipt frozen evaluator verification",
    )
    binding = _object(
        precommit.get("frozen_evaluator_source_binding"),
        "precommit frozen evaluator binding",
    )
    expected_frozen = {
        "source_root": binding.get("committed_source_root"),
        "manifest_file_sha256": binding.get("manifest_file_sha256"),
        "regular_files": binding.get("regular_files"),
        "source_bytes": binding.get("source_bytes"),
        "all_manifest_hashes_match": True,
        "source_tree_read_only": True,
    }
    _require(
        receipt.get("schema_version") == LAUNCH_RECEIPT_SCHEMA_VERSION
        and receipt.get("campaign_label") == TWO_TURN_CAMPAIGN_LABEL
        and precommit.get("campaign_label") == TWO_TURN_CAMPAIGN_LABEL
        and receipt.get("scheduler_state_when_written") == "array_job_held"
        and receipt.get("array_specification") == "0-7"
        and receipt.get("conditions") == list(CONDITIONS)
        and receipt.get("pair_indices") == list(range(EXPECTED_PAIRS))
        and receipt.get("model_calls_per_episode") == TWO_TURN_MODEL_CALLS
        and receipt.get("public_experiments_per_episode") == TWO_TURN_EXPERIMENTS
        and receipt.get("public_policy_runs_per_episode") == TWO_TURN_POLICY_RUNS
        and receipt.get("precommit_sha256") == _digest(precommit)
        and receipt.get("staged_source_root") == precommit.get("staged_source_root")
        and receipt.get("source_tree_sha256") == source.get("tree_sha256")
        and receipt.get("evaluator_output_gate_when_held", {}).get("all_absent") is True
        and receipt.get("old_primary_downstream_nonexecution")
        == precommit.get("primary_downstream_nonexecution")
        and all(frozen.get(key) == item for key, item in expected_frozen.items())
        and isinstance(receipt.get("frozen_evaluator_setup_root"), str)
        and Path(str(receipt["frozen_evaluator_setup_root"])).is_absolute(),
        "scientist launch receipt is not bound to the fixed two-turn precommit",
    )
    expected_plan = {
        "reuse_cancelled_job_ids": False,
        "fresh_evaluator_dependency": f"afterok:{array_job_id}",
        "fresh_evaluator_cells": EVALUATOR_WORKLOADS,
        "fresh_fallback_bundle_audits": 2 * EXPECTED_PAIRS,
        "score_dependency": "fresh reducer plus fallback-specific audit",
    }
    _require(
        receipt.get("evaluation_plan") == expected_plan
        and receipt.get("postcampaign_gate")
        == "all eight two_turn_bundle_audit episode checks must pass before scorer",
        "scientist launch receipt has a different post-campaign gate",
    )
    return {
        "array_job_id": array_job_id,
        "source_tree_sha256": _sha256_text(
            source.get("tree_sha256"), "source tree SHA-256"
        ),
        "receipt_file_sha256": receipt_file_sha256,
        "frozen_evaluator_verification": frozen,
        "frozen_evaluator_setup_root": receipt["frozen_evaluator_setup_root"],
    }


def _validate_evaluation_launch_receipt(
    value: object,
    *,
    precommit: Mapping[str, Any],
    scientist_receipt: Mapping[str, Any],
    scientist_binding: Mapping[str, Any],
    receipt_file_sha256: str,
) -> dict[str, Any]:
    receipt = _exact(value, EVALUATION_RECEIPT_FIELDS, "evaluation launch receipt")
    fallback_job = _numeric_job_id(
        receipt.get("fallback_array_job_id"), "fallback scientist array job ID"
    )
    evaluator_job = _numeric_job_id(
        receipt.get("evaluator_array_job_id"), "fresh evaluator array job ID"
    )
    audit_job = _numeric_job_id(receipt.get("audit_job_id"), "fallback audit job ID")
    reducer_job = _numeric_job_id(receipt.get("reducer_job_id"), "evaluator reducer job ID")
    score_job = _numeric_job_id(receipt.get("score_job_id"), "fallback score job ID")
    fresh_jobs = {evaluator_job, audit_job, reducer_job, score_job}
    _require(
        len(fresh_jobs) == 4 and fallback_job not in fresh_jobs,
        "fresh DAG job IDs overlap",
    )
    _require_afterok(
        receipt.get("evaluator_dependency"), (fallback_job,), "evaluator dependency"
    )
    _require_afterok(receipt.get("audit_dependency"), (fallback_job,), "audit dependency")
    _require_afterok(
        receipt.get("reducer_dependency"), (evaluator_job,), "reducer dependency"
    )
    _require_afterok(
        receipt.get("score_dependency"), (reducer_job, audit_job), "score dependency"
    )

    old_jobs = _object(
        precommit.get("primary_downstream_nonexecution"),
        "primary downstream nonexecution",
    ).get("jobs")
    _require(isinstance(old_jobs, list), "precommit old-job list is missing")
    old_job_ids = {
        _numeric_job_id(item.get("job_id"), "cancelled primary job ID")
        for item in old_jobs
        if isinstance(item, Mapping)
    }
    supplied_old_ids = receipt.get("old_cancelled_job_ids")
    _require(
        isinstance(supplied_old_ids, list)
        and len(supplied_old_ids) == len(old_job_ids)
        and set(supplied_old_ids) == old_job_ids
        and not fresh_jobs.intersection(old_job_ids)
        and fallback_job not in old_job_ids,
        "evaluation launch receipt reuses or misstates cancelled primary jobs",
    )
    preregistration_path = receipt.get("global_preregistration_path")
    _require(
        receipt.get("schema_version") == EVALUATION_LAUNCH_RECEIPT_SCHEMA_VERSION
        and receipt.get("campaign_label") == TWO_TURN_CAMPAIGN_LABEL
        and receipt.get("scheduler_state_when_written")
        == "fresh_evaluator_and_audit_held"
        and receipt.get("evaluator_array_specification") == "0-127"
        and fallback_job == scientist_binding.get("array_job_id")
        and receipt.get("precommit_sha256") == _digest(precommit)
        and receipt.get("scientist_launch_receipt_sha256")
        == scientist_binding.get("receipt_file_sha256")
        and receipt.get("global_preregistration_file_sha256")
        == precommit.get("evaluator", {}).get("global_preregistration_file_sha256")
        and receipt.get("evaluator_design_sha256")
        == precommit.get("evaluator", {}).get("design_sha256")
        and receipt.get("frozen_evaluator_source_verification")
        == scientist_binding.get("frozen_evaluator_verification")
        and receipt.get("frozen_evaluator_setup_root")
        == scientist_binding.get("frozen_evaluator_setup_root")
        and receipt.get("old_cancelled_job_ids_reused") is False
        and receipt.get("evaluator_output_gate_before_submission")
        == scientist_receipt.get("evaluator_output_gate_when_held")
        and receipt.get("authorized_bundle_audit") == "two_turn_bundle_audit:8"
        and isinstance(preregistration_path, str)
        and Path(preregistration_path).is_absolute(),
        "evaluation launch receipt is not bound to the fixed fallback DAG",
    )
    return {
        "receipt_file_sha256": receipt_file_sha256,
        "job_ids": {
            "scientist_array": fallback_job,
            "evaluator_array": evaluator_job,
            "campaign_audit": audit_job,
            "evaluator_reducer": reducer_job,
            "campaign_score": score_job,
        },
        "dependencies": {
            key: receipt[key]
            for key in (
                "evaluator_dependency",
                "audit_dependency",
                "reducer_dependency",
                "score_dependency",
            )
        },
    }


def load_authenticated_fallback_result(
    *,
    precommit_path: str | Path,
    precommit_file_sha256: str,
    scientist_receipt_path: str | Path,
    scientist_receipt_file_sha256: str,
    evaluation_receipt_path: str | Path,
    evaluation_receipt_file_sha256: str,
    campaign_audit_path: str | Path,
    campaign_audit_file_sha256: str,
    score_path: str | Path,
    score_file_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate the fixed fallback's complete provenance and result chain."""

    raw_precommit = _load_canonical_artifact(
        precommit_path, precommit_file_sha256, "two-turn precommit"
    )
    try:
        precommit = load_two_turn_precommit(Path(precommit_path))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise InterleavedResultError(
            f"two-turn precommit failed verification: {error}"
        ) from error
    _require(precommit == raw_precommit, "two-turn precommit verifier changed its content")

    scientist_receipt = _load_canonical_artifact(
        scientist_receipt_path,
        scientist_receipt_file_sha256,
        "scientist launch receipt",
    )
    scientist_binding = _validate_scientist_launch_receipt(
        scientist_receipt,
        precommit=precommit,
        receipt_file_sha256=scientist_receipt_file_sha256,
    )
    evaluation_receipt = _load_canonical_artifact(
        evaluation_receipt_path,
        evaluation_receipt_file_sha256,
        "evaluation launch receipt",
    )
    evaluation_binding = _validate_evaluation_launch_receipt(
        evaluation_receipt,
        precommit=precommit,
        scientist_receipt=scientist_receipt,
        scientist_binding=scientist_binding,
        receipt_file_sha256=evaluation_receipt_file_sha256,
    )

    raw_audit = _load_canonical_artifact(
        campaign_audit_path, campaign_audit_file_sha256, "two-turn campaign audit"
    )
    try:
        campaign_audit = verify_campaign_audit(Path(campaign_audit_path))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise InterleavedResultError(
            f"two-turn campaign audit failed verification: {error}"
        ) from error
    _require(campaign_audit == raw_audit, "campaign-audit verifier changed its content")
    _require(
        campaign_audit.get("campaign_label") == TWO_TURN_CAMPAIGN_LABEL
        and campaign_audit.get("staged_source_root") == precommit.get("staged_source_root")
        and campaign_audit.get("source_tree_sha256")
        == scientist_binding.get("source_tree_sha256"),
        "campaign audit belongs to another source tree or campaign",
    )

    score = load_score(score_path, score_file_sha256)
    score_binding = _object(
        score.get("global_evaluator_binding"), "score evaluator binding"
    )
    _require(
        score_binding.get("preregistration_file_sha256")
        == precommit.get("evaluator", {}).get("global_preregistration_file_sha256")
        and score_binding.get("evaluator_design_sha256")
        == precommit.get("evaluator", {}).get("design_sha256"),
        "score uses an evaluator other than the two-turn precommit",
    )

    audited_episodes: dict[tuple[str, int], str] = {}
    expected_root = Path(str(precommit["run_root"])) / "two-turn-fallback"
    for item in campaign_audit["audits"]:
        condition = item.get("condition")
        pair = item.get("pair_index")
        episode_root = item.get("episode_root")
        _require(
            condition in CONDITIONS
            and isinstance(pair, int)
            and pair in range(EXPECTED_PAIRS)
            and isinstance(episode_root, str)
            and Path(episode_root).is_absolute(),
            "campaign audit contains an invalid episode identity",
        )
        episode_path = Path(episode_root)
        match = EPISODE_RE.fullmatch(episode_path.name)
        _require(
            episode_path.parent == expected_root / str(condition)
            and match is not None
            and int(match.group(1)) == pair,
            "campaign audit episode is outside the committed fallback run",
        )
        _sha256_text(item.get("episode_audit_sha256"), "episode audit SHA-256")
        _sha256_text(item.get("bundle_manifest_sha256"), "bundle manifest SHA-256")
        audited_episodes[(str(condition), pair)] = episode_path.name
    _require(len(audited_episodes) == 2 * EXPECTED_PAIRS, "campaign audit is incomplete")
    for episode in score["episodes"]:
        match = EPISODE_RE.fullmatch(str(episode["episode"]))
        assert match is not None
        identity = (str(episode["condition"]), int(match.group(1)))
        _require(
            audited_episodes.get(identity) == episode["episode"],
            (
                f"score episode {episode['episode']} does not match the audited "
                "fallback episode"
            ),
        )

    authentication = {
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "precommit_file_sha256": precommit_file_sha256,
        "precommit_sha256": _digest(precommit),
        "scientist_launch_receipt_file_sha256": scientist_receipt_file_sha256,
        "evaluation_launch_receipt_file_sha256": evaluation_receipt_file_sha256,
        "campaign_audit_file_sha256": campaign_audit_file_sha256,
        "campaign_audit_sha256": _digest(campaign_audit),
        "source_tree_sha256": scientist_binding["source_tree_sha256"],
        "staged_source_root": precommit["staged_source_root"],
        "run_root": precommit["run_root"],
        "job_ids": evaluation_binding["job_ids"],
        "dependencies": evaluation_binding["dependencies"],
    }
    return score, authentication


def summarize_score(
    score: Mapping[str, Any],
    *,
    score_file_sha256: str,
    fallback_authentication: Mapping[str, Any],
) -> dict[str, Any]:
    """Project an authenticated two-turn result chain into paper-facing groups."""

    _require(
        fallback_authentication.get("campaign_label") == TWO_TURN_CAMPAIGN_LABEL,
        "paper summary requires the separately labelled two-turn fallback",
    )
    for field in (
        "precommit_file_sha256",
        "precommit_sha256",
        "scientist_launch_receipt_file_sha256",
        "evaluation_launch_receipt_file_sha256",
        "campaign_audit_file_sha256",
        "campaign_audit_sha256",
        "source_tree_sha256",
    ):
        _sha256_text(fallback_authentication.get(field), field)

    groups: dict[str, Any] = {}
    for condition in CONDITIONS:
        condition_records = [
            item for item in score["episodes"] if item["condition"] == condition
        ]
        claim_groups: dict[str, Any] = {}
        for claim_type in CLAIM_TYPES:
            records = [
                item
                for item in condition_records
                if item["fresh_evaluator"]["claim_type"] == claim_type
            ]
            values = []
            labels = {name: 0 for name in PAPER_FRESH_LABEL_ORDER}
            for item in records:
                match = EPISODE_RE.fullmatch(item["episode"])
                assert match is not None
                fresh = item["fresh_evaluator"]
                metric = (
                    fresh["fresh_interaction_effect"]
                    if claim_type == "factor_interaction"
                    else fresh["fresh_uniform_grid_probability"]
                )
                paper_label = PAPER_FRESH_LABELS[fresh["oracle_label"]]
                labels[paper_label] += 1
                values.append(
                    {
                        "pair": int(match.group(1)),
                        "value": metric,
                        "fresh_evaluator_category": paper_label,
                        "protocol_retained": item["published_by_protocol"],
                    }
                )
            claim_groups[claim_type] = {
                "selected_claims": len(records),
                "protocol_retained_claims": sum(
                    bool(item["published_by_protocol"]) for item in records
                ),
                "fresh_evaluator_categories": labels,
                "continuous_metric": (
                    "fresh_mean_robust_win_contrast"
                    if claim_type == "factor_interaction"
                    else "fresh_balanced_grid_robust_win_rate"
                ),
                "values_by_pair": values,
            }
        groups[condition] = {
            "selected_claims": len(condition_records),
            "protocol_retained_claims": sum(
                bool(item["published_by_protocol"]) for item in condition_records
            ),
            "selected_claims_meeting_fresh_criterion": sum(
                item["fresh_evaluator"]["oracle_label"] == "true"
                for item in condition_records
            ),
            "protocol_retained_claims_meeting_fresh_criterion": sum(
                bool(item["oracle_valid_publication"]) for item in condition_records
            ),
            "protocol_retained_fresh_categories": {
                label: sum(
                    bool(item["published_by_protocol"])
                    and PAPER_FRESH_LABELS[item["fresh_evaluator"]["oracle_label"]]
                    == label
                    for item in condition_records
                )
                for label in PAPER_FRESH_LABEL_ORDER
            },
            "claim_types": claim_groups,
        }
    return {
        "schema_version": PAPER_SUMMARY_SCHEMA,
        "source": {
            **dict(fallback_authentication),
            "score_file_sha256": score_file_sha256,
            "campaign_score_sha256": score["campaign_score_sha256"],
            "evaluator_bank_sha256": score["global_evaluator_binding"][
                "evaluator_bank_sha256"
            ],
            "preregistration_file_sha256": PREREGISTRATION_FILE_SHA256,
        },
        "matched_pairs": EXPECTED_PAIRS,
        "conditions": groups,
        "inference_scope": {
            "descriptive_workflow_comparison": True,
            "equal_public_exploration_and_model_ceilings": True,
            "equal_total_compute": False,
            "powered_causal_effect_estimate": False,
            "protected_confirmation_only_in_evidencetree": True,
        },
    }


def _format_value(value: float) -> str:
    normalized = 0.0 if abs(value) < 0.0005 else value
    return f"{normalized:.3f}"


def _metric_cell(group: Mapping[str, Any], claim_type: str) -> str:
    values = group["values_by_pair"]
    if not values:
        return r"\textemdash"
    symbol = r"\widehat{\Delta}" if claim_type == "factor_interaction" else r"\widehat q"
    pairs = r",\;".join(
        f"p_{{{item['pair']}}}:{_format_value(float(item['value']))}" for item in values
    )
    return f"${symbol}\\; {pairs}$"


def render_tex(summary: Mapping[str, Any]) -> str:
    """Render the result gate and compact condition-by-claim-type table."""

    rows: list[str] = []
    condition_labels = {
        "evidencetree": "EvidenceTree",
        "no_evidencetree": "No EvidenceTree",
    }
    claim_labels = {
        "factor_interaction": "Factor interaction",
        "conditional_policy_rule": "Policy rule",
    }
    for condition in CONDITIONS:
        for claim_type in CLAIM_TYPES:
            group = summary["conditions"][condition]["claim_types"][claim_type]
            if group["selected_claims"] == 0:
                continue
            labels = group["fresh_evaluator_categories"]
            rows.append(
                " & ".join(
                    (
                        condition_labels[condition],
                        claim_labels[claim_type],
                        str(group["selected_claims"]),
                        str(group["protocol_retained_claims"]),
                        (
                            f"{labels['meets_fresh_criterion']}/"
                            f"{labels['null_side']}/{labels['indeterminate']}"
                        ),
                        _metric_cell(group, claim_type),
                    )
                )
                + r" \\"
            )
    evidencetree = summary["conditions"]["evidencetree"]
    control = summary["conditions"]["no_evidencetree"]
    source = _object(summary.get("source"), "paper summary source")
    _require(
        summary.get("schema_version") == PAPER_SUMMARY_SCHEMA
        and source.get("campaign_label") == TWO_TURN_CAMPAIGN_LABEL,
        "result-bearing TeX requires an authenticated two-turn paper summary",
    )
    for field in (
        "precommit_file_sha256",
        "scientist_launch_receipt_file_sha256",
        "evaluation_launch_receipt_file_sha256",
        "campaign_audit_file_sha256",
        "score_file_sha256",
    ):
        _sha256_text(source.get(field), field)
    return "\n".join(
        (
            "% Generated only from an authenticated complete two-turn fallback score.",
            r"\newif\ifLSSInterleavedResultsReady",
            r"\LSSInterleavedResultsReadytrue",
            (
                r"\newcommand{\LSSInterleavedScoreFileSHA}{"
                + source["score_file_sha256"]
                + "}"
            ),
            (
                r"\newcommand{\LSSInterleavedCampaignSHA}{"
                + source["campaign_score_sha256"]
                + "}"
            ),
            (
                r"\newcommand{\LSSInterleavedPrecommitFileSHA}{"
                + source["precommit_file_sha256"]
                + "}"
            ),
            (
                r"\newcommand{\LSSInterleavedCampaignAuditFileSHA}{"
                + source["campaign_audit_file_sha256"]
                + "}"
            ),
            (
                r"\newcommand{\LSSInterleavedETPublishable}{"
                + str(evidencetree["protocol_retained_claims"])
                + "}"
            ),
            (
                r"\newcommand{\LSSInterleavedETPublishableMeeting}{"
                + str(
                    evidencetree[
                        "protocol_retained_claims_meeting_fresh_criterion"
                    ]
                )
                + "}"
            ),
            (
                r"\newcommand{\LSSInterleavedETSelectedMeeting}{"
                + str(evidencetree["selected_claims_meeting_fresh_criterion"])
                + "}"
            ),
            (
                r"\newcommand{\LSSInterleavedControlPublishableMeeting}{"
                + str(control["protocol_retained_claims_meeting_fresh_criterion"])
                + "}"
            ),
            r"\newcommand{\LSSInterleavedResultTable}{%",
            r"  \begin{table}[!ht]",
            r"  \centering",
            r"  \scriptsize",
            (
                r"  \caption{\textbf{Fresh evaluation of four setting-matched two-turn "
                r"pairs.} Publishable denotes the workflow gate; M/N/I means criterion "
                r"met, null side, or indeterminate. The last column gives each fresh mean "
                r"contrast "
                r"$\widehat{\Delta}$ or policy robust-win probability $\widehat q$.}"
            ),
            r"  \label{tab:llmservingsim-interleaved}",
            r"  \setlength{\tabcolsep}{3pt}",
            r"  \begin{tabular}{@{}llrrcl@{}}",
            r"  \toprule",
            (
                r"  Condition & Claim type & Selected & Publishable & M/N/I & "
                r"Fresh estimate by pair \\"
            ),
            r"  \midrule",
            *(f"  {row}" for row in rows),
            r"  \bottomrule",
            r"  \end{tabular}",
            r"  \end{table}",
            r"}",
            r"\newcommand{\LSSInterleavedResultParagraph}{%",
            (
                r"  \paragraph{Secondary two-turn comparison "
                r"(descriptive feasibility result).}%"
            ),
            (
                r"  EvidenceTree's confirmation gate made "
                + f"{evidencetree['protocol_retained_claims']}/"
                + f"{evidencetree['selected_claims']}"
                + r" selected claims publishable; "
                + f"{evidencetree['protocol_retained_claims_meeting_fresh_criterion']}"
                + r" of them met their prespecified fresh criterion. The ungated control "
                + r"would publish "
                + f"{control['protocol_retained_claims']}/"
                + f"{control['selected_claims']}"
                + r", of which "
                + f"{control['protocol_retained_claims_meeting_fresh_criterion']}"
                + r" met the criterion. The shared fresh evaluator ran only after every "
                + r"selection was immutable.%"
            ),
            r"  \LSSInterleavedResultTable",
            (
                r"  Because only EvidenceTree used protected simulations and lifecycle "
                r"actions, this descriptive comparison is neither equal-compute nor a "
                r"causal estimate. An earlier one-turn campaign ended incomplete and was "
                r"not scored, and the two-turn protocol allowed no replacement "
                r"(Appendix~\ref{app:llmservingsim-interleaved}).%"
            ),
            r"}",
            "",
        )
    )


def _write_atomic(path: Path, content: str) -> None:
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Authenticate and render the completed fixed two-turn fallback"
    )
    parser.add_argument("--precommit", required=True, type=Path)
    parser.add_argument("--precommit-sha256", required=True)
    parser.add_argument("--scientist-launch-receipt", required=True, type=Path)
    parser.add_argument("--scientist-launch-receipt-sha256", required=True)
    parser.add_argument("--evaluation-launch-receipt", required=True, type=Path)
    parser.add_argument("--evaluation-launch-receipt-sha256", required=True)
    parser.add_argument("--campaign-audit", required=True, type=Path)
    parser.add_argument("--campaign-audit-sha256", required=True)
    parser.add_argument("--score", required=True, type=Path)
    parser.add_argument("--score-sha256", required=True)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-tex", required=True, type=Path)
    args = parser.parse_args(argv)

    score, fallback_authentication = load_authenticated_fallback_result(
        precommit_path=args.precommit,
        precommit_file_sha256=args.precommit_sha256,
        scientist_receipt_path=args.scientist_launch_receipt,
        scientist_receipt_file_sha256=args.scientist_launch_receipt_sha256,
        evaluation_receipt_path=args.evaluation_launch_receipt,
        evaluation_receipt_file_sha256=args.evaluation_launch_receipt_sha256,
        campaign_audit_path=args.campaign_audit,
        campaign_audit_file_sha256=args.campaign_audit_sha256,
        score_path=args.score,
        score_file_sha256=args.score_sha256,
    )
    summary = summarize_score(
        score,
        score_file_sha256=args.score_sha256,
        fallback_authentication=fallback_authentication,
    )
    encoded_summary = json.dumps(summary, sort_keys=True, indent=2) + "\n"
    encoded_tex = render_tex(summary)
    _write_atomic(args.output_json, encoded_summary)
    _write_atomic(args.output_tex, encoded_tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
