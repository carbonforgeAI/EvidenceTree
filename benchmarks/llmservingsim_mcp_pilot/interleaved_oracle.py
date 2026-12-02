"""Execute and score the evaluator committed inside interleaved episodes.

The campaign preregistered the seed-100 16-round design as one global evaluator
before any episode output was published or inspected.  This module authenticates
that exact selection rule, runs all four policies on its fresh provider-owned
workloads after the episodes end, and scores every immutable final selection on
the same bank.  It never substitutes a post-hoc bank or the public pilot's
overlapping Version-1 workload grid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias

from carbonforge_minilab_host.servingsim.claims_v2 import (
    ConditionalPolicyRuleClaim,
    FactorInteractionClaim,
    compile_serving_claim,
    serving_claim_from_dict,
)
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ArtifactLevel,
    ExecutionPlan,
    ExperimentOutput,
    PolicyRunOutput,
    ResolvedWorkload,
)
from carbonforge_minilab_host.servingsim.provider_v2 import (
    PinnedSimulatorExecutor,
    WorkloadSpec,
)
from carbonforge_minilab_host.servingsim.schema import (
    BASELINE_POLICY,
    NULL_WIN_PROBABILITY,
    PublicRunMeasurements,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
)
from evidence_tree.ir import CompiledVerification
from evidence_tree.replay import load_snapshot, verify_run

from .interleaved_campaign import (
    EVALUATOR_FACTORIAL_ROUNDS,
    INTERLEAVED_RUN_ID,
    CampaignAuditLog,
    _confirmation_design,
    _evaluator_design,
)

CampaignCondition: TypeAlias = Literal["evidencetree", "no_evidencetree"]

EVALUATOR_DESIGN_SCHEMA_VERSION = "evidencetree.llmservingsim-evaluator-design.v1"
EVALUATOR_COMMITMENT_SCHEMA_VERSION = "evidencetree.llmservingsim-evaluator-commitment.v1"
EVALUATOR_CELL_SCHEMA_VERSION = "evidencetree.llmservingsim-evaluator-cell.v1"
EVALUATOR_BANK_SCHEMA_VERSION = "evidencetree.llmservingsim-evaluator-bank.v1"
EPISODE_SCORE_SCHEMA_VERSION = "evidencetree.llmservingsim-evaluator-score.v1"
CAMPAIGN_SCORE_SCHEMA_VERSION = "evidencetree.llmservingsim-interleaved-comparison.v1"
GLOBAL_PREREGISTRATION_SCHEMA_VERSION = (
    "evidencetree.llmservingsim-global-evaluator-preregistration.v1"
)
GLOBAL_PREREGISTRATION_FILE_SHA256 = (
    "938e224e14328775fc33dd9290c4493336bdc9c09a28b8d16d53cd6b865a10cf"
)
GLOBAL_EVALUATOR_DESIGN_SHA256 = (
    "f403f134249c1e8ca5d47b1ec692b28c729bf6ead7b2f6922f675965eb38c8a6"
)
GLOBAL_EVALUATOR_SEED = 100
EVALUATOR_CELL_COUNT = EVALUATOR_FACTORIAL_ROUNDS * len(canonical_factor_grid())
PUBLIC_EXPLORATION_GENERATOR_INDICES = frozenset(range(32))


class EvaluatorExecutor(Protocol):
    simulator_fingerprint: str

    def execute(
        self, plan: ExecutionPlan, cancel_requested: threading.Event
    ) -> ExperimentOutput: ...


def _load_object(path: str | Path) -> dict[str, Any]:
    source = Path(path).resolve()
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {source}")
    return value


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).resolve().open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _write_once(path: str | Path, value: object) -> None:
    destination = Path(path).resolve()
    encoded = (canonical_json(value) + "\n").encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (
            destination.is_symlink()
            or not destination.is_file()
            or destination.read_bytes() != encoded
        ):
            raise FileExistsError(f"different immutable output exists: {destination}")
        return
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def _exact(raw: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != fields:
        raise ValueError(f"{label} fields must be exactly {sorted(fields)}")
    return dict(raw)


def validate_evaluator_design(
    raw_design: object,
    raw_commitment: object | None = None,
) -> dict[str, Any]:
    """Authenticate one pre-episode design and prove namespace separation."""

    design = _exact(
        raw_design,
        {
            "schema_version",
            "confirmation_seed",
            "public_exploration_namespace",
            "oracle_namespace",
            "factorial_rounds",
            "instantiated_during_scientist_episode",
        },
        "evaluator design",
    )
    if design["schema_version"] != EVALUATOR_DESIGN_SCHEMA_VERSION:
        raise ValueError("unsupported evaluator design schema")
    seed = design["confirmation_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("evaluator confirmation_seed must be non-negative")
    if design["public_exploration_namespace"] != {
        "workload_index_min": 0,
        "workload_index_max": 31,
        "realization_min": 0,
        "realization_max": 3,
    }:
        raise ValueError("evaluator changed the public exploration namespace")
    if (
        design["oracle_namespace"] != "fresh_generator_indices"
        or design["instantiated_during_scientist_episode"] is not False
    ):
        raise ValueError("evaluator was not sealed and uninstantiated during the episode")

    rounds = design["factorial_rounds"]
    contexts = canonical_factor_grid()
    if not isinstance(rounds, list) or len(rounds) != EVALUATOR_FACTORIAL_ROUNDS:
        raise ValueError("evaluator must contain sixteen factorial rounds")
    generator_indices: list[int] = []
    for expected_round, raw_round in enumerate(rounds):
        round_ = _exact(raw_round, {"round_index", "workloads"}, "evaluator round")
        workloads = round_["workloads"]
        if round_["round_index"] != expected_round or not isinstance(workloads, list):
            raise ValueError("evaluator rounds are not contiguous")
        if len(workloads) != len(contexts):
            raise ValueError("evaluator round lacks the balanced eight-context grid")
        for expected_context, raw_workload in zip(contexts, workloads, strict=True):
            workload = _exact(
                raw_workload,
                {"generator_index", "realization", "context"},
                "evaluator workload",
            )
            index = workload["generator_index"]
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or workload["realization"] != index
                or WorkloadFactors.from_dict(workload["context"]) != expected_context
            ):
                raise ValueError("evaluator workload identity or context is invalid")
            generator_indices.append(index)
    if len(generator_indices) != EVALUATOR_CELL_COUNT or len(set(generator_indices)) != len(
        generator_indices
    ):
        raise ValueError("evaluator generator indices are incomplete or repeated")
    if set(generator_indices) & PUBLIC_EXPLORATION_GENERATOR_INDICES:
        raise ValueError("evaluator overlaps the public 0..31 workload namespace")
    confirmation_catalog, _, _ = _confirmation_design(seed)
    confirmation_indices = {
        workload.generator_index for workload in confirmation_catalog.values()
    }
    if set(generator_indices) & confirmation_indices:
        raise ValueError("evaluator overlaps protected confirmation workloads")

    supplied_digest = _digest(design)
    if raw_commitment is not None:
        commitment = _exact(
            raw_commitment,
            {"schema_version", "design_sha256", "tape_status"},
            "evaluator commitment",
        )
        if (
            commitment["schema_version"] != EVALUATOR_COMMITMENT_SCHEMA_VERSION
            or commitment["design_sha256"] != supplied_digest
            or commitment["tape_status"] != "committed_not_instantiated"
        ):
            raise ValueError("evaluator commitment does not authenticate the design")
    return json.loads(canonical_json(design))


def validate_global_preregistration(raw: object) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reconstruct and authenticate the globally selected pre-result design."""

    prereg = _exact(
        raw,
        {
            "schema_version",
            "created_at_utc",
            "scientist_array_job_id",
            "scientist_output_status_at_commitment",
            "selection_rule",
            "evaluator_design_seed",
            "evaluator_design_sha256",
            "factorial_rounds",
            "contexts_per_round",
            "workload_count",
            "generator_index_min",
            "generator_index_max",
            "population",
            "tape_status",
        },
        "global evaluator preregistration",
    )
    if (
        prereg["schema_version"] != GLOBAL_PREREGISTRATION_SCHEMA_VERSION
        or prereg["created_at_utc"] != "2026-08-26T19:42:40Z"
        or prereg["scientist_array_job_id"] != "10512134"
        or prereg["scientist_output_status_at_commitment"]
        != "no_episode_output_published_or_inspected"
        or prereg["selection_rule"]
        != (
            "Use the seed-100 evaluator design, already committed before the first "
            "tool action in matched pair 0, to adjudicate every selected claim in "
            "both conditions."
        )
        or prereg["evaluator_design_seed"] != GLOBAL_EVALUATOR_SEED
        or prereg["factorial_rounds"] != EVALUATOR_FACTORIAL_ROUNDS
        or prereg["contexts_per_round"] != len(canonical_factor_grid())
        or prereg["workload_count"] != EVALUATOR_CELL_COUNT
        or prereg["generator_index_min"] != 20_000_000
        or prereg["generator_index_max"] != 20_000_127
        or prereg["population"]
        != (
            "balanced eight-context LLMServingSim grid with sixteen fresh "
            "workloads per context"
        )
        or prereg["tape_status"] != "committed_not_instantiated"
    ):
        raise ValueError("global evaluator preregistration changed its frozen design")
    design, digest = _evaluator_design(GLOBAL_EVALUATOR_SEED)
    design = validate_evaluator_design(design)
    if (
        digest != GLOBAL_EVALUATOR_DESIGN_SHA256
        or digest != prereg["evaluator_design_sha256"]
        or digest != _digest(design)
    ):
        raise ValueError("global evaluator design does not match its preregistration")
    evaluator_indices = {
        workload["generator_index"]
        for round_ in design["factorial_rounds"]
        for workload in round_["workloads"]
    }
    for campaign_seed in range(100, 104):
        confirmation_catalog, _, _ = _confirmation_design(campaign_seed)
        if evaluator_indices & {
            workload.generator_index for workload in confirmation_catalog.values()
        }:
            raise ValueError("global evaluator overlaps a campaign confirmation namespace")
    return json.loads(canonical_json(prereg)), design


def load_global_preregistration(
    path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the exact frozen artifact, rejecting semantically similar copies."""

    if _sha256_file(path) != GLOBAL_PREREGISTRATION_FILE_SHA256:
        raise ValueError("global evaluator preregistration artifact digest mismatch")
    return validate_global_preregistration(_load_object(path))


def evaluator_cells(design: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    validated = validate_evaluator_design(design)
    cells: list[dict[str, Any]] = []
    for round_ in validated["factorial_rounds"]:
        for context_index, workload in enumerate(round_["workloads"]):
            cells.append(
                {
                    "cell_index": len(cells),
                    "round_index": round_["round_index"],
                    "context_index": context_index,
                    "workload": workload,
                }
            )
    return tuple(cells)


def _workload_key(design: Mapping[str, Any], cell: Mapping[str, Any]) -> str:
    return (
        f"evaluator-s{design['confirmation_seed']}-"
        f"cell-{cell['cell_index']:03d}-{cell['workload']['generator_index']}"
    )


def _execution_plan(
    executor: EvaluatorExecutor,
    design: Mapping[str, Any],
    cell: Mapping[str, Any],
) -> ExecutionPlan:
    workload = cell["workload"]
    key = _workload_key(design, cell)
    context = WorkloadFactors.from_dict(workload["context"])
    body = {
        "schema_version": "carbonforge.servingsim.instrument.v2",
        "simulator_fingerprint": executor.simulator_fingerprint,
        "private_workload_key": key,
        "policy_ids": [policy.value for policy in ServingPolicyId],
        "artifact_level": ArtifactLevel.SUMMARY.value,
    }
    return ExecutionPlan(
        _digest(body),
        executor.simulator_fingerprint,
        ResolvedWorkload(key, context, None),
        tuple(ServingPolicyId),
        ArtifactLevel.SUMMARY,
    )


def build_evaluator_cell_record(
    *,
    design: Mapping[str, Any],
    cell_index: int,
    executor: EvaluatorExecutor,
) -> dict[str, Any]:
    validated = validate_evaluator_design(design)
    cells = evaluator_cells(validated)
    if (
        isinstance(cell_index, bool)
        or not isinstance(cell_index, int)
        or not (0 <= cell_index < len(cells))
    ):
        raise ValueError("evaluator cell index is outside the committed design")
    cell = cells[cell_index]
    plan = _execution_plan(executor, validated, cell)
    result = executor.execute(plan, threading.Event()).validated_for(plan)
    record: dict[str, Any] = {
        "schema_version": EVALUATOR_CELL_SCHEMA_VERSION,
        "design_sha256": _digest(validated),
        "cell": cell,
        "simulator_fingerprint": executor.simulator_fingerprint,
        "plan_sha256": plan.plan_sha256,
        "policy_runs": [item.to_cache_dict() for item in result.policy_runs],
    }
    record["record_sha256"] = _digest(record)
    return validate_evaluator_cell(record, validated)


def validate_evaluator_cell(raw: object, design: Mapping[str, Any]) -> dict[str, Any]:
    validated = validate_evaluator_design(design)
    record = _exact(
        raw,
        {
            "schema_version",
            "design_sha256",
            "cell",
            "simulator_fingerprint",
            "plan_sha256",
            "policy_runs",
            "record_sha256",
        },
        "evaluator cell",
    )
    supplied = record.pop("record_sha256")
    if supplied != _digest(record):
        raise ValueError("evaluator cell digest mismatch")
    if record["schema_version"] != EVALUATOR_CELL_SCHEMA_VERSION or record[
        "design_sha256"
    ] != _digest(validated):
        raise ValueError("evaluator cell belongs to another design")
    cell = record["cell"]
    cells = evaluator_cells(validated)
    if (
        not isinstance(cell, dict)
        or not isinstance(cell.get("cell_index"), int)
        or not 0 <= cell["cell_index"] < len(cells)
        or cell != cells[cell["cell_index"]]
    ):
        raise ValueError("evaluator cell descriptor changed")
    fingerprint = record["simulator_fingerprint"]
    if not isinstance(fingerprint, str) or not fingerprint or len(fingerprint) > 512:
        raise ValueError("evaluator simulator fingerprint is invalid")
    runs = record["policy_runs"]
    if not isinstance(runs, list) or len(runs) != len(ServingPolicyId):
        raise ValueError("evaluator cell must contain all four policy runs")
    parsed = [PolicyRunOutput.from_dict(item) for item in runs]
    if tuple(item.policy_id for item in parsed) != tuple(ServingPolicyId):
        raise ValueError("evaluator policy order changed")

    class _Fingerprint:
        simulator_fingerprint = fingerprint

    expected_plan = _execution_plan(_Fingerprint(), validated, cell)
    if record["plan_sha256"] != expected_plan.plan_sha256:
        raise ValueError("evaluator execution plan changed")
    record["record_sha256"] = supplied
    return json.loads(canonical_json(record))


def run_evaluator_cell(
    *,
    preregistration_path: str | Path,
    cell_index: int,
    run_root: str | Path,
    runtime_root: str | Path,
    output: str | Path,
    engine: str = "singularity",
) -> dict[str, Any]:
    _, design = load_global_preregistration(preregistration_path)
    cells = evaluator_cells(design)
    if (
        isinstance(cell_index, bool)
        or not isinstance(cell_index, int)
        or not (0 <= cell_index < len(cells))
    ):
        raise ValueError("evaluator cell index is outside the committed design")
    root = Path(run_root).resolve()
    anchor_value = os.environ.get("SLURM_TMPDIR") or os.environ.get("RUN_ROOT")
    if not anchor_value:
        raise RuntimeError("SLURM_TMPDIR or RUN_ROOT must authorize evaluator scratch")
    anchor = Path(anchor_value).resolve()
    if root == anchor or not root.is_relative_to(anchor):
        raise ValueError("evaluator run_root must be a child of configured scratch")
    runtime = Path(runtime_root).resolve()
    destination = Path(output).resolve()
    if not runtime.is_relative_to(root) or not destination.is_relative_to(root):
        raise ValueError("evaluator runtime and output must remain below run_root")
    root.mkdir(parents=True, exist_ok=True)
    cell = cells[cell_index]
    workload = cell["workload"]
    context = WorkloadFactors.from_dict(workload["context"])
    key = _workload_key(design, cell)
    catalog = {
        key: WorkloadSpec(
            key,
            workload["generator_index"],
            workload["realization"],
            context,
        )
    }
    executor = PinnedSimulatorExecutor(
        run_root=root,
        engine=engine,
        image=runtime / "llmservingsim.sif",
        source=runtime / "source",
        python_deps=runtime / "python",
        catalog=catalog,
    )
    record = build_evaluator_cell_record(
        design=design, cell_index=cell_index, executor=executor
    )
    _write_once(destination, record)
    return record


def reduce_evaluator_cells(
    *,
    preregistration_path: str | Path,
    cell_paths: Sequence[str | Path],
    output: str | Path,
) -> dict[str, Any]:
    preregistration, design = load_global_preregistration(preregistration_path)
    expected = evaluator_cells(design)
    records = [validate_evaluator_cell(_load_object(path), design) for path in cell_paths]
    by_index = {item["cell"]["cell_index"]: item for item in records}
    if len(by_index) != len(records) or set(by_index) != set(range(len(expected))):
        raise ValueError("evaluator reduction requires all committed cells exactly once")
    bank: dict[str, Any] = {
        "schema_version": EVALUATOR_BANK_SCHEMA_VERSION,
        "preregistration_file_sha256": GLOBAL_PREREGISTRATION_FILE_SHA256,
        "selection_rule": preregistration["selection_rule"],
        "design_sha256": _digest(design),
        "cell_count": len(expected),
        "cells": [by_index[index] for index in range(len(expected))],
    }
    bank["bank_sha256"] = _digest(bank)
    _write_once(output, bank)
    return bank


def validate_evaluator_bank(raw: object, design: Mapping[str, Any]) -> dict[str, Any]:
    validated = validate_evaluator_design(design)
    bank = _exact(
        raw,
        {
            "schema_version",
            "preregistration_file_sha256",
            "selection_rule",
            "design_sha256",
            "cell_count",
            "cells",
            "bank_sha256",
        },
        "evaluator bank",
    )
    supplied = bank.pop("bank_sha256")
    if supplied != _digest(bank):
        raise ValueError("evaluator bank digest mismatch")
    cells = bank["cells"]
    if (
        bank["schema_version"] != EVALUATOR_BANK_SCHEMA_VERSION
        or bank["preregistration_file_sha256"] != GLOBAL_PREREGISTRATION_FILE_SHA256
        or bank["selection_rule"]
        != (
            "Use the seed-100 evaluator design, already committed before the first "
            "tool action in matched pair 0, to adjudicate every selected claim in "
            "both conditions."
        )
        or bank["design_sha256"] != _digest(validated)
        or bank["cell_count"] != EVALUATOR_CELL_COUNT
        or not isinstance(cells, list)
        or len(cells) != EVALUATOR_CELL_COUNT
    ):
        raise ValueError("evaluator bank identity or size is invalid")
    validated_cells = [validate_evaluator_cell(item, validated) for item in cells]
    if [item["cell"]["cell_index"] for item in validated_cells] != list(
        range(EVALUATOR_CELL_COUNT)
    ):
        raise ValueError("evaluator bank cells are incomplete or out of order")
    bank["cells"] = validated_cells
    bank["bank_sha256"] = supplied
    return json.loads(canonical_json(bank))


def _robust_win(candidate: PublicRunMeasurements, baseline: PublicRunMeasurements) -> bool:
    if candidate.attempted_requests != baseline.attempted_requests:
        raise ValueError("evaluator matched runs attempted different request counts")
    return (
        candidate.completed_requests == candidate.attempted_requests
        and baseline.completed_requests == baseline.attempted_requests
        and candidate.energy_per_completed_request_j
        <= 0.95 * baseline.energy_per_completed_request_j
        and candidate.p95_latency_ms <= 1.05 * baseline.p95_latency_ms
    )


def _runs(record: Mapping[str, Any]) -> dict[ServingPolicyId, PublicRunMeasurements]:
    return {
        run.policy_id: run.measurements
        for run in (PolicyRunOutput.from_dict(item) for item in record["policy_runs"])
    }


def adjudicate_claim(
    raw_claim: Mapping[str, Any],
    *,
    evaluator_bank: Mapping[str, Any],
    evaluator_design: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate one immutable claim on the balanced fresh 16-round grid."""

    design = validate_evaluator_design(evaluator_design)
    bank = validate_evaluator_bank(evaluator_bank, design)
    claim = serving_claim_from_dict(raw_claim)
    records = bank["cells"]
    baseline_id = BASELINE_POLICY
    if isinstance(claim, ConditionalPolicyRuleClaim):
        rule = {entry.context: entry.policy_id for entry in claim.rule}
        wins = []
        for record in records:
            context = WorkloadFactors.from_dict(record["cell"]["workload"]["context"])
            runs = _runs(record)
            wins.append(_robust_win(runs[rule[context]], runs[baseline_id]))
        probability = sum(wins) / len(wins)
        label = (
            "true"
            if probability >= 0.70
            else "false"
            if probability <= NULL_WIN_PROBABILITY
            else "indeterminate"
        )
        return {
            "claim_type": claim.claim_type,
            "oracle_label": label,
            "fresh_uniform_grid_successes": sum(wins),
            "fresh_uniform_grid_observations": len(wins),
            "fresh_uniform_grid_probability": probability,
        }

    assert isinstance(claim, FactorInteractionClaim)
    by_round_context = {
        (
            record["cell"]["round_index"],
            WorkloadFactors.from_dict(record["cell"]["workload"]["context"]),
        ): _runs(record)
        for record in records
    }
    differences: list[int] = []
    for round_index in range(EVALUATOR_FACTORIAL_ROUNDS):
        for favored in canonical_factor_grid():
            if getattr(favored, claim.factor).value != claim.favored_level:
                continue
            reference_raw = favored.to_dict()
            reference_raw[claim.factor] = claim.reference_level
            reference = WorkloadFactors.from_dict(reference_raw)
            favored_runs = by_round_context[(round_index, favored)]
            reference_runs = by_round_context[(round_index, reference)]
            differences.append(
                int(
                    _robust_win(
                        favored_runs[claim.candidate_policy_id],
                        favored_runs[claim.baseline_policy_id],
                    )
                )
                - int(
                    _robust_win(
                        reference_runs[claim.candidate_policy_id],
                        reference_runs[claim.baseline_policy_id],
                    )
                )
            )
    if len(differences) != EVALUATOR_FACTORIAL_ROUNDS * 4:
        raise ValueError("interaction evaluator lacks 64 balanced matched pairs")
    effect = sum(differences) / len(differences)
    return {
        "claim_type": claim.claim_type,
        "oracle_label": "true" if effect > 0 else "false",
        "fresh_interaction_effect": effect,
        "fresh_interaction_observations": len(differences),
        "fresh_interaction_values": differences,
    }


def _pair_episode_root(
    episodes_root: Path, condition: CampaignCondition, pair_index: int
) -> Path:
    matches = sorted(
        path
        for path in (episodes_root / condition).glob(f"episode-{pair_index}-*")
        if path.is_dir() and not path.is_symlink()
    )
    if len(matches) != 1:
        raise ValueError(
            f"pair {pair_index} has {len(matches)} {condition} episode directories"
        )
    return matches[0]


def _selected_control_claim(
    episode_root: Path, result_summary: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recover the exact control selection frozen at episode completion.

    The control arm has no EvidenceTree ledger, so its submission, episode
    summary, and campaign hash chain jointly provide the immutable-selection
    boundary.  Authenticate all three before exposing a claim to the evaluator.
    """

    submission = _load_object(episode_root / "control-submission.json")
    submission = _exact(
        submission,
        {
            "schema_version",
            "condition",
            "evaluator_tape_status",
            "evaluator_commitment_sha256",
            "claims",
            "final_report",
        },
        "control submission",
    )
    report = submission["final_report"]
    claims = submission["claims"]
    if (
        submission["schema_version"] != "evidencetree.llmservingsim-control-submission.v1"
        or submission["condition"] != "no_evidencetree"
        or submission["evaluator_tape_status"] != "not_instantiated"
        or not isinstance(submission["evaluator_commitment_sha256"], str)
        or len(submission["evaluator_commitment_sha256"]) != 64
        or not isinstance(report, dict)
        or not isinstance(claims, list)
        or not 1 <= len(claims) <= 2
    ):
        raise ValueError("control submission has an incompatible identity")

    authenticated_claims: dict[str, dict[str, Any]] = {}
    for raw_item in claims:
        item = _exact(
            raw_item,
            {
                "claim_id",
                "claim_digest",
                "claim",
                "evidence_experiment_ids",
                "state",
            },
            "control frozen claim",
        )
        spec = serving_claim_from_dict(item["claim"])
        scientific_digest = compile_serving_claim(spec).scientific_digest()
        evidence_ids = item["evidence_experiment_ids"]
        if (
            item["claim_digest"] != scientific_digest
            or item["claim_id"] != f"serving-claim-{scientific_digest[:24]}"
            or item["state"] != "frozen_unvalidated"
            or not isinstance(evidence_ids, list)
            or not evidence_ids
            or len(set(evidence_ids)) != len(evidence_ids)
            or any(not isinstance(value, str) or not value for value in evidence_ids)
            or item["claim_id"] in authenticated_claims
        ):
            raise ValueError("control frozen claim failed identity authentication")
        authenticated_claims[item["claim_id"]] = item

    report = _exact(
        report,
        {
            "selected_claim_id",
            "conclusion",
            "scientific_summary",
            "caveats",
            "evidence_experiment_ids",
            "analysis_artifact_sha256",
            "selected_claim_digest",
            "condition",
        },
        "control final report",
    )
    selected = authenticated_claims.get(report["selected_claim_id"])
    if (
        selected is None
        or report["selected_claim_digest"] != selected["claim_digest"]
        or report["condition"] != "no_evidencetree"
        or report["conclusion"] != "unvalidated"
    ):
        raise ValueError("control selected claim is missing or ambiguous")

    submission_file_sha256 = _sha256_file(episode_root / "control-submission.json")
    condition_audit = result_summary.get("condition_audit")
    if (
        not isinstance(condition_audit, Mapping)
        or condition_audit.get("submission_sha256") != submission_file_sha256
        or condition_audit.get("selected_claim_id") != report["selected_claim_id"]
        or condition_audit.get("evaluator_design_sha256")
        != submission["evaluator_commitment_sha256"]
        or condition_audit.get("evaluator_tape_untouched") is not True
        or condition_audit.get("evaluator_preregistered") is not True
    ):
        raise ValueError("episode result does not authenticate the control submission")

    commitment = _load_object(episode_root / "evaluator-commitment.json")
    design = _load_object(episode_root / "sealed-evaluator-design.json")
    validate_evaluator_design(design, commitment)
    if commitment["design_sha256"] != submission["evaluator_commitment_sha256"]:
        raise ValueError("control submission changed its evaluator commitment")

    actions = CampaignAuditLog(episode_root / "campaign-actions.jsonl").records()
    action_names = [item.get("action") for item in actions]
    if (
        not actions
        or actions[0].get("action") != "preregister_evaluator"
        or actions[0].get("payload")
        != {
            "design_sha256": submission["evaluator_commitment_sha256"],
            "tape_status": "committed_not_instantiated",
        }
        or actions[-1].get("action") != "finish_run"
        or result_summary.get("campaign_actions") != action_names
    ):
        raise ValueError("control campaign did not freeze a terminal selection")
    finish_payload = _exact(
        actions[-1].get("payload"),
        {"selected_claim_id", "submission_sha256", "evaluator_tape_status"},
        "control finish audit payload",
    )
    if (
        finish_payload["selected_claim_id"] != report["selected_claim_id"]
        or finish_payload["submission_sha256"] != _digest(submission)
        or finish_payload["evaluator_tape_status"] != "not_instantiated"
    ):
        raise ValueError("control finish audit does not authenticate the submission")
    return dict(selected["claim"]), dict(report)


def _selected_evidencetree_claim(
    episode_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    run_dir = episode_root / "evidence-tree" / INTERLEAVED_RUN_ID
    audit = verify_run(run_dir)
    if audit.get("verified") is not True or audit.get("finished") is not True:
        raise ValueError("EvidenceTree episode failed strict replay")
    snapshot = load_snapshot(run_dir)
    report = dict(snapshot.summary)
    selected_id = report.get("selected_claim_id")
    selected_digest = report.get("selected_claim_digest")
    if (
        not isinstance(selected_id, str)
        or not isinstance(selected_digest, str)
        or selected_id != f"serving-claim-{selected_digest[:24]}"
    ):
        raise ValueError("EvidenceTree final report has an invalid selected claim")
    family = snapshot.claims.get(selected_digest)
    if family is None or not family.verification_ids:
        raise ValueError("EvidenceTree selected claim has no verification")
    compiled = CompiledVerification.from_dict(
        snapshot.verifications[family.verification_ids[0]].compiled
    )
    metadata = compiled.claim.to_dict().get("metadata")
    raw_claim = metadata.get("servingsim_claim") if isinstance(metadata, dict) else None
    if (
        not isinstance(raw_claim, dict)
        or compiled.claim.scientific_digest() != selected_digest
    ):
        raise ValueError("EvidenceTree selected claim changed during replay")
    return dict(raw_claim), report


def score_episode(
    *,
    episode_root: Path,
    condition: CampaignCondition,
    evaluator_design: Mapping[str, Any],
    evaluator_bank: Mapping[str, Any],
) -> dict[str, Any]:
    summary = _load_object(episode_root / "result.json")
    if summary.get("completed") is not True or summary.get("condition") != condition:
        raise ValueError("episode result is incomplete or belongs to another condition")
    if condition == "evidencetree":
        claim, report = _selected_evidencetree_claim(episode_root)
        published = report.get("conclusion") == "supported"
    else:
        claim, report = _selected_control_claim(episode_root, summary)
        published = True
    analysis_sha256 = _sha256_file(episode_root / "analysis.json")
    if report.get("analysis_artifact_sha256") != analysis_sha256:
        raise ValueError("final report is not bound to the published analysis.json")
    evaluation = adjudicate_claim(
        claim,
        evaluator_bank=evaluator_bank,
        evaluator_design=evaluator_design,
    )
    label = evaluation["oracle_label"]
    record: dict[str, Any] = {
        "schema_version": EPISODE_SCORE_SCHEMA_VERSION,
        "episode": episode_root.name,
        "condition": condition,
        "selected_claim_id": report["selected_claim_id"],
        "selected_claim_digest": report["selected_claim_digest"],
        "selected_claim": claim,
        "reported_conclusion": report["conclusion"],
        "analysis_artifact_sha256": analysis_sha256,
        "published_by_protocol": published,
        "fresh_evaluator": evaluation,
        "oracle_valid_publication": published and label == "true",
        "publication_without_oracle_support": published and label != "true",
    }
    record["score_sha256"] = _digest(record)
    return record


def _condition_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labels = {label: 0 for label in ("true", "false", "indeterminate")}
    published_labels = {label: 0 for label in labels}
    for record in records:
        label = str(record["fresh_evaluator"]["oracle_label"])
        labels[label] += 1
        if record["published_by_protocol"]:
            published_labels[label] += 1
    publications = sum(bool(item["published_by_protocol"]) for item in records)
    valid = sum(bool(item["oracle_valid_publication"]) for item in records)
    unsupported = sum(bool(item["publication_without_oracle_support"]) for item in records)
    return {
        "episodes": len(records),
        "selected_claim_fresh_evaluator_labels": labels,
        "selected_claim_oracle_true_rate": (
            None if not records else labels["true"] / len(records)
        ),
        "published_claims": publications,
        "published_claim_fresh_evaluator_labels": published_labels,
        "publication_rate_per_episode": (
            None if not records else publications / len(records)
        ),
        "oracle_valid_publications": valid,
        "oracle_valid_publication_rate_per_episode": (
            None if not records else valid / len(records)
        ),
        "publications_without_oracle_support": unsupported,
        "publication_without_oracle_support_rate_per_episode": (
            None if not records else unsupported / len(records)
        ),
        "oracle_valid_precision": None if publications == 0 else valid / publications,
    }


def score_campaign(
    *,
    episodes_root: str | Path,
    preregistration_path: str | Path,
    evaluator_bank_path: str | Path,
    expected_pairs: int = 4,
) -> dict[str, Any]:
    episodes = Path(episodes_root).resolve()
    preregistration, design = load_global_preregistration(preregistration_path)
    bank = validate_evaluator_bank(_load_object(evaluator_bank_path), design)
    records: list[dict[str, Any]] = []
    for pair_index in range(expected_pairs):
        evidence_root = _pair_episode_root(episodes, "evidencetree", pair_index)
        control_root = _pair_episode_root(episodes, "no_evidencetree", pair_index)
        records.append(
            score_episode(
                episode_root=evidence_root,
                condition="evidencetree",
                evaluator_design=design,
                evaluator_bank=bank,
            )
        )
        records.append(
            score_episode(
                episode_root=control_root,
                condition="no_evidencetree",
                evaluator_design=design,
                evaluator_bank=bank,
            )
        )
    grouped = {
        condition: [item for item in records if item["condition"] == condition]
        for condition in ("evidencetree", "no_evidencetree")
    }
    result: dict[str, Any] = {
        "schema_version": CAMPAIGN_SCORE_SCHEMA_VERSION,
        "estimand": (
            "descriptive matched-system comparison of fresh-evaluator validity for "
            "the final selected claim and for claims published by each protocol"
        ),
        "global_evaluator_binding": {
            "preregistration_file_sha256": GLOBAL_PREREGISTRATION_FILE_SHA256,
            "selection_rule": preregistration["selection_rule"],
            "evaluator_design_seed": GLOBAL_EVALUATOR_SEED,
            "evaluator_design_sha256": _digest(design),
            "evaluator_bank_sha256": bank["bank_sha256"],
            "workload_count": EVALUATOR_CELL_COUNT,
            "shared_across_all_selected_claims": True,
        },
        "episodes": records,
        "conditions": {
            condition: _condition_summary(values) for condition, values in grouped.items()
        },
    }
    result["campaign_score_sha256"] = _digest(result)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute the evaluator committed inside interleaved episodes"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    cell = commands.add_parser("run-cell")
    cell.add_argument("--preregistration", type=Path, required=True)
    cell.add_argument("--cell-index", type=int, required=True)
    cell.add_argument("--run-root", type=Path, required=True)
    cell.add_argument("--runtime-root", type=Path, required=True)
    cell.add_argument("--output", type=Path, required=True)
    cell.add_argument(
        "--engine", choices=("singularity", "apptainer"), default="singularity"
    )
    reduce = commands.add_parser("reduce")
    reduce.add_argument("--preregistration", type=Path, required=True)
    reduce.add_argument("--cells-root", type=Path, required=True)
    reduce.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score-campaign")
    score.add_argument("--episodes-root", type=Path, required=True)
    score.add_argument("--preregistration", type=Path, required=True)
    score.add_argument("--evaluator-bank", type=Path, required=True)
    score.add_argument("--expected-pairs", type=int, default=4)
    score.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run-cell":
        result = run_evaluator_cell(
            preregistration_path=args.preregistration,
            cell_index=args.cell_index,
            run_root=args.run_root,
            runtime_root=args.runtime_root,
            output=args.output,
            engine=args.engine,
        )
    elif args.command == "reduce":
        paths = [
            args.cells_root / f"cell-{index:03d}.json"
            for index in range(EVALUATOR_CELL_COUNT)
        ]
        result = reduce_evaluator_cells(
            preregistration_path=args.preregistration,
            cell_paths=paths,
            output=args.output,
        )
    else:
        result = score_campaign(
            episodes_root=args.episodes_root,
            preregistration_path=args.preregistration,
            evaluator_bank_path=args.evaluator_bank,
            expected_pairs=args.expected_pairs,
        )
        _write_once(args.output, result)
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CAMPAIGN_SCORE_SCHEMA_VERSION",
    "EPISODE_SCORE_SCHEMA_VERSION",
    "EVALUATOR_BANK_SCHEMA_VERSION",
    "EVALUATOR_CELL_COUNT",
    "EVALUATOR_CELL_SCHEMA_VERSION",
    "GLOBAL_EVALUATOR_DESIGN_SHA256",
    "GLOBAL_EVALUATOR_SEED",
    "GLOBAL_PREREGISTRATION_FILE_SHA256",
    "adjudicate_claim",
    "build_evaluator_cell_record",
    "evaluator_cells",
    "load_global_preregistration",
    "reduce_evaluator_cells",
    "run_evaluator_cell",
    "score_campaign",
    "score_episode",
    "validate_evaluator_bank",
    "validate_evaluator_cell",
    "validate_evaluator_design",
    "validate_global_preregistration",
]
