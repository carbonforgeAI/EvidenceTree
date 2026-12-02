"""Prospect on discovery data and freeze a power-screened validation plan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from candidate_model import (  # noqa: E402
    SAFE_FEATURE_MAPS,
    SOURCE_FEATURES,
    design_matrix,
    fit_standardized_candidate,
)

from evidence_tree import ELOND, Claim, OneSidedHypothesis  # noqa: E402
from evidence_tree.ir import CompilerPolicy, EProcessIR  # noqa: E402
from evidence_tree.procedures import procedure_from_dict  # noqa: E402
from evidence_tree.replay import load_snapshot  # noqa: E402
from evidence_tree.stats import (  # noqa: E402
    ADAPTIVE_BETTING_V1,
    AFFINE_NORMALIZATION_V1,
    EPROCESS_BACKEND_VERSION,
    instantiate_eprocess,
)

TARGET = "compressive_strength_mpa"
ENDPOINT = "paired clipped absolute-error improvement divided by 100 MPa"
POPULATION = (
    "the deterministic UCI Concrete confirmation bank defined by "
    "archive-derived seed 3671612692"
)
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class Specification:
    feature_map: str
    ridge_lambda: float

    @property
    def label(self) -> str:
        return f"{self.feature_map}:ridge={self.ridge_lambda:g}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict[str, Any], *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _fold_ids(size: int, folds: int, seed: int) -> np.ndarray:
    if folds < 2 or folds > size:
        raise ValueError("fold count must lie between 2 and the number of rows")
    permutation = np.random.default_rng(seed).permutation(size)
    result = np.empty(size, dtype=int)
    result[permutation] = np.arange(size) % folds
    return result


def _fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    specification: Specification,
) -> np.ndarray:
    train = design_matrix(x_train, specification.feature_map)
    test = design_matrix(x_test, specification.feature_map)
    means = train.mean(axis=0)
    scales = train.std(axis=0)
    if np.any(scales <= 0):
        raise ValueError("a candidate basis feature has zero variance in a fold")
    standardized = (train - means) / scales
    intercept = float(y_train.mean())
    coefficients = np.linalg.solve(
        standardized.T @ standardized
        + specification.ridge_lambda * np.eye(train.shape[1]),
        standardized.T @ (y_train - intercept),
    )
    return intercept + ((test - means) / scales) @ coefficients


def _fixed_oof(
    x: np.ndarray,
    y: np.ndarray,
    specification: Specification,
    *,
    folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    fold_ids = _fold_ids(len(y), folds, seed)
    predictions = np.empty_like(y)
    baselines = np.empty_like(y)
    for fold in range(folds):
        validation = fold_ids == fold
        training = ~validation
        predictions[validation] = _fit_predict(
            x[training], y[training], x[validation], specification
        )
        baselines[validation] = y[training].mean()
    return predictions, baselines


def _nested_oof(
    x: np.ndarray,
    y: np.ndarray,
    specifications: tuple[Specification, ...],
    *,
    outer_folds: int,
    inner_folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    outer_ids = _fold_ids(len(y), outer_folds, seed)
    predictions = np.empty_like(y)
    baselines = np.empty_like(y)
    selections: list[str] = []
    for outer in range(outer_folds):
        validation = outer_ids == outer
        training = ~validation
        scores: list[tuple[float, str, Specification]] = []
        for specification in specifications:
            inner_predictions, _ = _fixed_oof(
                x[training],
                y[training],
                specification,
                folds=inner_folds,
                seed=seed + 1009 * (outer + 1),
            )
            scores.append(
                (
                    float(np.mean(np.abs(y[training] - inner_predictions))),
                    specification.label,
                    specification,
                )
            )
        _, _, selected = min(scores, key=lambda item: (item[0], item[1]))
        selections.append(selected.label)
        predictions[validation] = _fit_predict(
            x[training], y[training], x[validation], selected
        )
        baselines[validation] = y[training].mean()
    return predictions, baselines, selections


def _eprocess_ir(boundary: float, policy: CompilerPolicy) -> EProcessIR:
    return EProcessIR(
        kind="bounded_mean",
        backend=ADAPTIVE_BETTING_V1,
        backend_version=EPROCESS_BACKEND_VERSION,
        normalization=AFFINE_NORMALIZATION_V1,
        lower=-1.0,
        upper=1.0,
        configuration=policy.backend_configuration(),
        direction="greater",
        null_boundary=boundary,
    )


def _estimated_power(
    observations: np.ndarray,
    *,
    chunk_sizes: list[int],
    boundary: float,
    log_threshold: float,
    trials: int,
    seed: int,
    policy: CompilerPolicy,
) -> int:
    rng = np.random.default_rng(seed)
    supports = 0
    ir = _eprocess_ir(boundary, policy)
    for _ in range(trials):
        baseline = 0.0
        supported = False
        for chunk_size in chunk_sizes:
            process = instantiate_eprocess(ir)
            for value in rng.choice(observations, chunk_size, replace=True):
                if baseline + process.update(float(value)) >= log_threshold:
                    supported = True
                    break
            baseline += process.log_e_value
            if supported:
                break
        supports += int(supported)
    return supports


def _allocation(run_dir: Path) -> tuple[float, int, int, set[str], dict[str, Any]]:
    if (run_dir / "manifest.json").is_file():
        snapshot = load_snapshot(run_dir)
        if snapshot.finished:
            raise ValueError(f"EvidenceTree run is finished: {run_dir}")
        claim_index = len(snapshot.claims) + 1
        completed_supports = sum(claim.supported for claim in snapshot.claims.values())
        procedure = procedure_from_dict(snapshot.manifest["procedure"])
        bound = {
            str(view.plan["resource_id"])
            for view in snapshot.verifications.values()
        }
        procedure_raw = snapshot.manifest["procedure"]
    else:
        claim_index = 1
        completed_supports = 0
        procedure = ELOND(0.10)
        bound = set()
        procedure_raw = procedure.to_dict()
    return (
        procedure.allocation(claim_index, completed_supports),
        claim_index,
        completed_supports,
        bound,
        procedure_raw,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="engineered-v1")
    parser.add_argument("--minimum-effect-mpa", type=float, default=3.0)
    parser.add_argument("--planned-resources", type=int, default=2)
    parser.add_argument("--minimum-power", type=float, default=0.80)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name) is None:
        raise ValueError("--name must contain only letters, digits, dot, dash, underscore")
    if not math.isfinite(args.minimum_effect_mpa) or not 0 <= args.minimum_effect_mpa < 100:
        raise ValueError("--minimum-effect-mpa must lie in [0, 100)")
    if args.planned_resources < 1:
        raise ValueError("--planned-resources must be positive")
    if not 0 < args.minimum_power <= 1:
        raise ValueError("--minimum-power must lie in (0, 1]")
    if args.trials < 100:
        raise ValueError("--trials must be at least 100")

    discovery_path = PROJECT_ROOT / "data" / "discovery.csv"
    manifest_path = PROJECT_ROOT / "data" / "split-manifest.json"
    with discovery_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    x = np.asarray([[float(row[name]) for name in SOURCE_FEATURES] for row in rows])
    y = np.asarray([float(row[TARGET]) for row in rows])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seed = int(manifest["split_seed"])
    specifications = tuple(
        Specification(feature_map, ridge)
        for feature_map in SAFE_FEATURE_MAPS
        for ridge in RIDGE_GRID
    )

    nested_predictions, nested_baselines, outer_selections = _nested_oof(
        x,
        y,
        specifications,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        seed=seed,
    )
    improvements = np.abs(y - nested_baselines) - np.abs(y - nested_predictions)
    mean_improvement = float(improvements.mean())
    standard_deviation = float(improvements.std(ddof=1))
    standard_error = standard_deviation / math.sqrt(len(improvements))
    lower_bound = mean_improvement - 1.6448536269514722 * standard_error

    leaderboard: list[dict[str, Any]] = []
    for specification in specifications:
        predictions, baselines = _fixed_oof(
            x, y, specification, folds=10, seed=seed + 7919
        )
        paired = np.abs(y - baselines) - np.abs(y - predictions)
        leaderboard.append(
            {
                "label": specification.label,
                "feature_map": specification.feature_map,
                "ridge_lambda": specification.ridge_lambda,
                "oof_candidate_mae_mpa": float(np.mean(np.abs(y - predictions))),
                "oof_improvement_mpa": float(paired.mean()),
            }
        )
    leaderboard.sort(key=lambda item: (-item["oof_improvement_mpa"], item["label"]))
    selected_row = leaderboard[0]
    selected = Specification(
        str(selected_row["feature_map"]), float(selected_row["ridge_lambda"])
    )

    run_dir = Path(
        os.environ.get(
            "EVIDENCE_TREE_CONCRETE_RUN_DIR",
            PROJECT_ROOT / "runs" / "evidencetree" / "concrete-v1",
        )
    ).expanduser().resolve()
    allocated_alpha, claim_index, completed_supports, bound, procedure = _allocation(
        run_dir
    )
    available = [
        resource
        for resource in manifest["confirmation_resources"]
        if str(resource["resource_id"]) not in bound
    ]
    if len(available) < args.planned_resources:
        raise ValueError(
            f"requested {args.planned_resources} resources but only {len(available)} remain"
        )
    allocated = available[: args.planned_resources]
    resource_ids = [str(item["resource_id"]) for item in allocated]
    chunk_sizes = [int(item["rows"]) for item in allocated]
    boundary = args.minimum_effect_mpa / 100.0
    log_threshold = -math.log(allocated_alpha)
    policy = CompilerPolicy()
    normalized_improvements = np.clip(improvements / 100.0, -1.0, 1.0)
    simulation_seed = seed ^ 0xE71D3E
    supports = _estimated_power(
        normalized_improvements,
        chunk_sizes=chunk_sizes,
        boundary=boundary,
        log_threshold=log_threshold,
        trials=args.trials,
        seed=simulation_seed,
        policy=policy,
    )
    estimated_power = supports / args.trials
    margin_pass = lower_bound > args.minimum_effect_mpa
    power_pass = estimated_power >= args.minimum_power
    reasons = []
    if not margin_pass:
        reasons.append("nested_oof_lower_bound_does_not_clear_null")
    if not power_pass:
        reasons.append("estimated_support_probability_below_minimum")

    candidate_path = PROJECT_ROOT / "models" / "candidates" / f"{args.name}.json"
    prospectus_path = (
        PROJECT_ROOT / "analysis" / "prospectuses" / f"{args.name}.json"
    )
    if not args.force:
        for output in (candidate_path, prospectus_path):
            if output.exists():
                raise FileExistsError(
                    f"{output} already exists; pass --force to replace it"
                )
    candidate = fit_standardized_candidate(
        x,
        y,
        candidate_name=args.name,
        feature_map=selected.feature_map,
        ridge_lambda=selected.ridge_lambda,
        provenance={
            "training_data_sha256": _sha256(discovery_path),
            "split_manifest_sha256": _sha256(manifest_path),
            "split_seed": seed,
            "discovery_nested_oof_improvement_mpa": mean_improvement,
            "discovery_nested_oof_lower_90_mpa": lower_bound,
            "discovery_candidate_mae_mpa": float(
                np.mean(np.abs(y - nested_predictions))
            ),
            "discovery_mean_baseline_mae_mpa": float(
                np.mean(np.abs(y - nested_baselines))
            ),
        },
    )
    _write_json(candidate_path, candidate, force=args.force)
    candidate_digest = _sha256(candidate_path)

    effect_text = f"{args.minimum_effect_mpa:g}"
    statement = (
        f"Candidate {args.name} improves clipped absolute error over the "
        f"training-mean baseline by more than {effect_text} MPa on average."
    )
    scientific_claim = Claim(
        statement=statement,
        population=POPULATION,
        endpoint=ENDPOINT,
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="greater", null_boundary=boundary),
    )
    prospectus = {
        "schema_version": 1,
        "kind": "uci_concrete_candidate_prospectus",
        "candidate": {
            "name": args.name,
            "path": candidate_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": candidate_digest,
            "feature_map": selected.feature_map,
            "ridge_lambda": selected.ridge_lambda,
        },
        "claim_plan": {
            "statement": statement,
            "population": POPULATION,
            "endpoint": ENDPOINT,
            "estimand": "mean",
            "hypothesis_kind": "one_sided",
            "direction": "greater",
            "null_boundary": boundary,
            "target_improvement_mpa": args.minimum_effect_mpa,
            "scientific_digest": scientific_claim.scientific_digest(),
        },
        "discovery_evaluation": {
            "method": "nested_oof_model_selection_v1",
            "outer_folds": args.outer_folds,
            "inner_folds": args.inner_folds,
            "seed": seed,
            "nested_oof_candidate_mae_mpa": float(
                np.mean(np.abs(y - nested_predictions))
            ),
            "nested_oof_baseline_mae_mpa": float(
                np.mean(np.abs(y - nested_baselines))
            ),
            "nested_oof_improvement_mpa": mean_improvement,
            "nested_oof_improvement_sd_mpa": standard_deviation,
            "nested_oof_improvement_se_mpa": standard_error,
            "nested_oof_lower_90_mpa": lower_bound,
            "leaderboard": leaderboard,
            "outer_selections": outer_selections,
        },
        "resource_plan": {
            "resource_ids": resource_ids,
            "chunk_sizes": chunk_sizes,
            "total_observations": sum(chunk_sizes),
            "planned_resources": len(resource_ids),
        },
        "power_simulation": {
            "method": "bootstrap_nested_oof_exact_chunk_reset_eprocess_v1",
            "trials": args.trials,
            "seed": simulation_seed,
            "allocated_alpha": allocated_alpha,
            "log_threshold": log_threshold,
            "estimated_power": estimated_power,
            "supports": supports,
        },
        "multiplicity_plan": {
            "procedure": procedure,
            "claim_index": claim_index,
            "completed_supports": completed_supports,
        },
        "readiness": {
            "minimum_power": args.minimum_power,
            "margin_pass": margin_pass,
            "power_pass": power_pass,
            "eligible": margin_pass and power_pass,
            "reasons": reasons,
        },
        "compiler": {
            "policy": policy.to_dict(),
            "eprocess": _eprocess_ir(boundary, policy).to_dict(),
        },
    }
    _write_json(prospectus_path, prospectus, force=args.force)
    summary = {
        "candidate_path": candidate_path.relative_to(PROJECT_ROOT).as_posix(),
        "candidate_sha256": candidate_digest,
        "prospectus_path": prospectus_path.relative_to(PROJECT_ROOT).as_posix(),
        "prospectus_sha256": _sha256(prospectus_path),
        "selected_specification": selected.label,
        "nested_oof_improvement_mpa": mean_improvement,
        "nested_oof_lower_90_mpa": lower_bound,
        "estimated_power": estimated_power,
        "planned_resource_ids": resource_ids,
        "eligible": prospectus["readiness"]["eligible"],
        "claim": scientific_claim.to_dict(),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if prospectus["readiness"]["eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
