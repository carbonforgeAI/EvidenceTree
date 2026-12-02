"""Score a sweep against the oracle and evaluate the predeclared checks.

Joins ``<logdir>/episodes.jsonl`` with ``oracle-<dataset>.npz`` and writes
``<logdir>/hpo_report.json``. A supported claim is a false discovery when the
oracle estimate of its declared estimand (the clipped paired difference) does
not exceed DELTA; claims whose oracle gap lies within two standard errors of
DELTA are counted separately as boundary cases.

Usage:
    python report.py --logdir runs/pilot
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from . import demo, oracle
except ImportError:  # direct script execution
    import demo
    import oracle

from evidence_tree.events import utc_now, write_json_atomic

HERE = Path(__file__).resolve().parent

GAP_BINS = (
    ("null", -math.inf, demo.DELTA),
    ("weak", demo.DELTA, 0.02),
    ("small", 0.02, 0.05),
    ("medium", 0.05, 0.10),
    ("large", 0.10, math.inf),
)
COST_GAP_FLOOR = 0.02  # supported-claim gap floor for the grid-vs-adaptive cost check
CONTROLLED_FWER_ARMS = ("adaptive_fwer", "grid_fwer", "sha_certified")
FDR_ARMS = ("adaptive_elond",)
NAIVE_ARMS = ("naive_peek", "naive_pooled", "pilot_only")

# Frozen after the pilot; see research_log.jsonl proposal hpo-mlp-v1.
THRESHOLDS = {
    "error_upper_99": 0.065,
    "naive_fwer_floor": 0.10,
    "elond_support_factor": 1.0,
    "optimism_floor": 0.0,
}


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def wilson_upper_99(values: list[float]) -> float:
    if not values:
        return 1.0
    z = 2.576
    count = len(values)
    proportion = _mean(values)
    denominator = 1.0 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count))
        / denominator
    )
    return min(1.0, center + half_width)


def empirical_bernstein_upper_99(values: list[float]) -> float:
    if len(values) < 2:
        return 1.0
    confidence_log = math.log(300.0)
    variance = statistics.variance(values)
    radius = math.sqrt(2 * variance * confidence_log / len(values)) + (
        3 * confidence_log / len(values)
    )
    return min(1.0, _mean(values) + radius)


def gap_bin(gap: float) -> str:
    for name, low, high in GAP_BINS:
        if low <= gap < high:
            return name
    return GAP_BINS[-1][0]


def score_episode(row: dict[str, Any], truth: oracle.Oracle) -> dict[str, Any]:
    best_code, best_acc = truth.best_marginal()
    claims = []
    for claim in row["claims"]:
        pair = truth.pair(claim["incumbent"], claim["candidate"])
        scored = dict(claim)
        scored.update(pair)
        scored["bin"] = gap_bin(pair["gap"])
        scored["truly_improves"] = pair["gap"] > demo.DELTA
        scored["boundary"] = abs(pair["gap"] - demo.DELTA) < 2 * pair["gap_se"]
        scored["false_discovery"] = claim["supported"] and not scored["truly_improves"]
        scored["harmful"] = claim["supported"] and pair["gap"] <= 0.0
        claims.append(scored)
    discoveries = sum(c["supported"] for c in claims)
    false = sum(c["false_discovery"] for c in claims)
    final = row["path"][-1]
    return {
        **{k: v for k, v in row.items() if k != "claims"},
        "claims": claims,
        "false_discoveries": false,
        "true_discoveries": discoveries - false,
        "harmful_discoveries": sum(c["harmful"] for c in claims),
        "boundary_claims": sum(c["boundary"] for c in claims),
        "fdp": false / discoveries if discoveries else 0.0,
        "attempted_true": sum(c["truly_improves"] for c in claims),
        "final_accuracy": truth.marginal(final),
        "final_code": final,
        "final_accuracy_se": truth.marginal_se(final),
        "start_accuracy": truth.marginal(row["start"]),
        "regret": best_acc - truth.marginal(final),
        "best_code": best_code,
    }


def _final_groups(episodes: list[dict[str, Any]]) -> dict[int, tuple[int, float]]:
    """Count of reporting episodes and oracle SE per reported configuration."""

    groups: dict[int, tuple[int, float]] = {}
    for e in episodes:
        if e.get("reported_accuracy") is None:
            continue
        count, se = groups.get(e["final_code"], (0, e["final_accuracy_se"]))
        groups[e["final_code"]] = (count + 1, se)
    return groups


def aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    fwer_flags = [1.0 if e["false_discoveries"] else 0.0 for e in episodes]
    fdps = [e["fdp"] for e in episodes]
    claims = [c for e in episodes for c in e["claims"]]
    supported = [c for c in claims if c["supported"]]
    cost_by_bin: dict[str, list[float]] = defaultdict(list)
    for c in supported:
        cost_by_bin[c["bin"]].append(c["observations"])
    attempted_by_bin: dict[str, int] = defaultdict(int)
    supported_by_bin: dict[str, int] = defaultdict(int)
    for c in claims:
        attempted_by_bin[c["bin"]] += 1
        supported_by_bin[c["bin"]] += c["supported"]
    reported = [
        e["reported_accuracy"] for e in episodes if e.get("reported_accuracy") is not None
    ]
    optimism = [
        e["reported_accuracy"] - e["final_accuracy"]
        for e in episodes
        if e.get("reported_accuracy") is not None
    ]
    return {
        "episodes": len(episodes),
        "fwer": _mean(fwer_flags),
        "fwer_upper_99": wilson_upper_99(fwer_flags),
        "fdr": _mean(fdps),
        # FDP <= 1{any false support}, so the Wilson bound on that indicator is a
        # valid 99% upper bound on FDR; the empirical-Bernstein bound on FDP is
        # reported alongside.
        "fdr_upper_99": wilson_upper_99(fwer_flags),
        "fdr_upper_99_bernstein": empirical_bernstein_upper_99(fdps),
        "claims_per_episode": _mean([len(e["claims"]) for e in episodes]),
        "discoveries_per_episode": _mean([e["discoveries"] for e in episodes]),
        "true_discoveries_per_episode": _mean([e["true_discoveries"] for e in episodes]),
        "false_discoveries_total": sum(e["false_discoveries"] for e in episodes),
        "harmful_fraction": (
            sum(e["harmful_discoveries"] for e in episodes) / len(supported)
            if supported
            else 0.0
        ),
        "boundary_claims_total": sum(e["boundary_claims"] for e in episodes),
        "null_claims_attempted": sum(1 for c in claims if not c["truly_improves"]),
        "null_claims_supported": sum(
            1 for c in claims if c["supported"] and not c["truly_improves"]
        ),
        "boundary_supported": sum(1 for c in supported if c["boundary"]),
        "power_by_bin": {
            b: (supported_by_bin[b] / attempted_by_bin[b] if attempted_by_bin[b] else None)
            for b in sorted(attempted_by_bin)
        },
        "trainings_min": min(e["trainings"] for e in episodes),
        "power": (
            sum(1 for c in claims if c["supported"] and c["truly_improves"])
            / max(1, sum(1 for c in claims if c["truly_improves"]))
        ),
        "median_n_supported": _median([c["observations"] for c in supported]),
        "median_n_supported_gap_floor": _median(
            [c["observations"] for c in supported if c["gap"] >= COST_GAP_FLOOR]
        ),
        "median_n_by_bin": {b: _median(v) for b, v in sorted(cost_by_bin.items())},
        "attempted_by_bin": dict(sorted(attempted_by_bin.items())),
        "supported_by_bin": dict(sorted(supported_by_bin.items())),
        "confirmation_samples_per_episode": _mean(
            [e["confirmation_samples"] for e in episodes]
        ),
        "pilot_samples_per_episode": _mean([e["pilot_samples"] for e in episodes]),
        "final_accuracy": _mean([e["final_accuracy"] for e in episodes]),
        "start_accuracy": _mean([e["start_accuracy"] for e in episodes]),
        "regret": _mean([e["regret"] for e in episodes]),
        "trainings_per_episode": _mean([e["trainings"] for e in episodes]),
        "reported_accuracy": _mean(reported) if reported else None,
        "optimism": _mean(optimism) if optimism else None,
        "optimism_lower_99": (
            _mean(optimism) - 2.576 * statistics.stdev(optimism) / math.sqrt(len(optimism))
            if len(optimism) > 1
            else None
        ),
        # Oracle error is shared by episodes that report the same configuration.
        "optimism_lower_99_oracle": (
            _mean(optimism)
            - 2.576
            * math.sqrt(
                statistics.variance(optimism) / len(optimism)
                + sum(
                    (count / len(optimism)) ** 2 * se**2
                    for count, se in _final_groups(episodes).values()
                )
            )
            if len(optimism) > 1
            else None
        ),
        "optimism_positive_fraction": (
            _mean([1.0 if o > 0 else 0.0 for o in optimism]) if optimism else None
        ),
        "seconds_per_episode": _mean([e["seconds"] for e in episodes]),
        "traced": sum(1 for e in episodes if e.get("lane") == "traced"),
        "replay_verified": sum(1 for e in episodes if e.get("replay_verified")),
        "memory_match": sum(1 for e in episodes if e.get("memory_match")),
    }


def evaluate(cells: dict[str, dict[str, Any]], datasets: list[str]) -> list[dict[str, Any]]:
    checks = []

    def cell(dataset: str, arm: str) -> dict[str, Any] | None:
        return cells.get(f"{dataset}/{arm}")

    for dataset in datasets:
        for arm in CONTROLLED_FWER_ARMS:
            c = cell(dataset, arm)
            if c:
                checks.append(
                    {
                        "id": f"{dataset}/{arm}/fwer_control",
                        "passed": c["fwer_upper_99"] <= THRESHOLDS["error_upper_99"],
                        "value": c["fwer_upper_99"],
                    }
                )
        for arm in FDR_ARMS:
            c = cell(dataset, arm)
            if c:
                checks.append(
                    {
                        "id": f"{dataset}/{arm}/fdr_control",
                        "passed": c["fdr_upper_99"] <= THRESHOLDS["error_upper_99"],
                        "value": c["fdr_upper_99"],
                    }
                )
        for arm in NAIVE_ARMS:
            c = cell(dataset, arm)
            if c:
                checks.append(
                    {
                        "id": f"{dataset}/{arm}/inflated_fwer",
                        "passed": c["fwer"] >= THRESHOLDS["naive_fwer_floor"],
                        "value": c["fwer"],
                    }
                )
        peek, pooled = cell(dataset, "naive_peek"), cell(dataset, "naive_pooled")
        if peek and pooled:
            checks.append(
                {
                    "id": f"{dataset}/naive_pooled/selection_bias_adds_error",
                    "passed": pooled["fwer"] >= peek["fwer"],
                    "value": [pooled["fwer"], peek["fwer"]],
                }
            )
        fwer, elond = cell(dataset, "adaptive_fwer"), cell(dataset, "adaptive_elond")
        if fwer and elond:
            checks.append(
                {
                    "id": f"{dataset}/adaptive_elond/support_gain",
                    "passed": elond["discoveries_per_episode"]
                    > THRESHOLDS["elond_support_factor"] * fwer["discoveries_per_episode"],
                    "value": [
                        elond["discoveries_per_episode"],
                        fwer["discoveries_per_episode"],
                    ],
                }
            )
        sha = cell(dataset, "sha")
        if sha and sha["optimism_lower_99"] is not None:
            checks.append(
                {
                    "id": f"{dataset}/sha/reported_score_is_optimistic",
                    "passed": sha["optimism_lower_99"] > THRESHOLDS["optimism_floor"],
                    "value": [sha["optimism"], sha["optimism_lower_99"]],
                }
            )
        grid = cell(dataset, "grid_fwer")
        if fwer and grid:
            a, g = (
                fwer["median_n_supported_gap_floor"],
                grid["median_n_supported_gap_floor"],
            )
            checks.append(
                {
                    "id": f"{dataset}/grid_fwer/fewer_observations_than_adaptive",
                    "passed": a is not None and g is not None and g < a,
                    "value": [g, a],
                }
            )
    return checks


PAIRED_ARMS = (("naive_peek", "adaptive_fwer"), ("sha", "sha_certified"))


def paired_accuracy(
    first: list[dict[str, Any]], second: list[dict[str, Any]]
) -> dict[str, Any]:
    """Per-seed final-accuracy differences, first minus second, on shared seeds."""

    by_seed = {e["seed"]: e["final_accuracy"] for e in second}
    diffs = [
        e["final_accuracy"] - by_seed[e["seed"]] for e in first if e["seed"] in by_seed
    ]
    n = len(diffs)
    mean = _mean(diffs)
    half = 2.576 * statistics.stdev(diffs) / math.sqrt(n) if n > 1 else None
    return {
        "seeds": n,
        "mean": mean,
        "ci99": [mean - half, mean + half] if half is not None else None,
        "median": _median(diffs),
        "first_better_by_half_point": _mean([1.0 if d > 0.005 else 0.0 for d in diffs]),
        "second_better_by_half_point": _mean([1.0 if d < -0.005 else 0.0 for d in diffs]),
        "first_better_by_five_points": _mean([1.0 if d >= 0.05 else 0.0 for d in diffs]),
    }


def build_report(logdir: Path, oracle_dir: Path, min_seed: int = 1) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in (logdir / "episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if row["seed"] >= min_seed]
    datasets = sorted({row["dataset"] for row in rows})
    oracles = {name: oracle.Oracle.load(name, oracle_dir) for name in datasets}
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cell[f"{row['dataset']}/{row['arm']}"].append(
            score_episode(row, oracles[row["dataset"]])
        )
    cells = {
        key: aggregate(sorted(eps, key=lambda e: e["seed"])) for key, eps in by_cell.items()
    }
    paired = {
        f"{dataset}/{a}-{b}": paired_accuracy(
            by_cell[f"{dataset}/{a}"], by_cell[f"{dataset}/{b}"]
        )
        for dataset in datasets
        for a, b in PAIRED_ARMS
        if f"{dataset}/{a}" in by_cell and f"{dataset}/{b}" in by_cell
    }
    checks = evaluate(cells, datasets)
    manifest_path = logdir / "sweep_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    return {
        "created_utc": utc_now(),
        "logdir": str(logdir),
        "min_seed": min_seed,
        "sweep_manifest": manifest,
        "oracle": {
            name: {"draws": o.draws, "best": o.best_marginal()}
            for name, o in oracles.items()
        },
        "thresholds": THRESHOLDS,
        "gap_bins": [
            [name, None if math.isinf(low) else low, None if math.isinf(high) else high]
            for name, low, high in GAP_BINS
        ],
        "cells": cells,
        "paired": paired,
        "checks": checks,
        "all_checks_passed": all(c["passed"] for c in checks),
    }


def print_summary(report: dict[str, Any]) -> None:
    columns = (
        ("episodes", "n", "{:d}"),
        ("fwer", "FWER", "{:.3f}"),
        ("fdr", "FDR", "{:.3f}"),
        ("discoveries_per_episode", "disc/ep", "{:.1f}"),
        ("false_discoveries_total", "false", "{:d}"),
        ("power", "power", "{:.2f}"),
        ("median_n_supported", "med n", "{}"),
        ("median_n_supported_gap_floor", "med n>=2pt", "{}"),
        ("confirmation_samples_per_episode", "confirm/ep", "{:.0f}"),
        ("trainings_per_episode", "train/ep", "{:.0f}"),
        ("final_accuracy", "final acc", "{:.3f}"),
        ("optimism", "optimism", "{:.3f}"),
        ("harmful_fraction", "harmful", "{:.3f}"),
        ("seconds_per_episode", "s/ep", "{:.0f}"),
    )
    print(f"{'cell':28s}" + "".join(f"{title:>12s}" for _, title, _ in columns))
    for key, cell in sorted(report["cells"].items()):
        line = f"{key:28s}"
        for name, _, fmt in columns:
            value = cell[name]
            line += f"{(fmt.format(value) if value is not None else '-'):>12s}"
        print(line)
    print()
    for check in report["checks"]:
        print(f"[{'PASS' if check['passed'] else 'FAIL'}] {check['id']}: {check['value']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, default=HERE / "runs" / "pilot")
    parser.add_argument("--oracle-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--min-seed", type=int, default=1, help="score only seeds >= this")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    report = build_report(args.logdir, args.oracle_dir, args.min_seed)
    write_json_atomic(args.output or (args.logdir / "hpo_report.json"), report)
    print_summary(report)
    print(f"\nall checks passed: {report['all_checks_passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
