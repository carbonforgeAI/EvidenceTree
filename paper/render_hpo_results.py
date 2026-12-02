#!/usr/bin/env python3
"""Validate the frozen live-training HPO reports and render TeX macros.

Each dataset report is the ``hpo_report.json`` written by
``examples/hpo_mlp/report.py`` for the confirmatory sweep, bound here by
SHA-256. The renderer re-checks that every predeclared check passed and that
the sweep manifest carries the predeclared constants before emitting only the
quantities the manuscript prints. A dataset whose report is not yet frozen
renders as pending so the manuscript still builds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/hpo-mlp"
DEFAULT_OUTPUT = HERE / "tables/hpo_metrics.tex"

DATASETS = {"iris": "Iris"}
REPORT_SHA256 = {
    "iris": "39529a15e3e5295e7e5d601a51a2ace785c4a2b8167a2badebe6c7adc182a883",
}
# Re-scoring without the ten seeds previewed by the final pilot (research_log.jsonl).
UNPREVIEWED_SHA256 = {
    "iris": "dfc8d0bc096ea4bd9c1f38362daff2adf80c80917ac2f2195c25886b06a748d7",
}
BINS = ("null", "weak", "small", "medium", "large")
SEEDS = {"iris": 150}
ARMS = {
    "adaptive_fwer": "AdaptiveFwer",
    "grid_fwer": "GridFwer",
    "adaptive_elond": "AdaptiveElond",
    "naive_peek": "NaivePeek",
    "naive_pooled": "NaivePooled",
    "pilot_only": "PilotOnly",
    "sha": "Sha",
    "sha_certified": "ShaCertified",
}
CONSTANTS = {
    "ALPHA": 0.05,
    "DELTA": 0.01,
    "BOUNDS": [-0.1, 0.1],
    "TRAINING_BUDGET": 4800,
    "CAP": 256,
    "PILOT_DRAWS": 8,
    "TOP_K": 3,
    "MAX_CLAIMS": 32,
    "MIN_CLAIM_CAP": 32,
    "SHA_N": 64,
    "SHA_R0": 2,
    "SHA_ETA": 2,
    "SHA_EXPLORE_SHARE": 0.5,
}
PENDING = r"\textemdash{}"


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_report(
    dataset: str, path: Path, *, expected: str | None, pinned: bool = True
) -> dict[str, Any]:
    if pinned:
        _require(expected is not None, f"{dataset} report is not frozen yet")
        actual = _sha256(path)
        _require(
            actual == expected, f"{dataset} report digest {actual} != frozen {expected}"
        )
    report = json.loads(path.read_text(encoding="utf-8"))
    _require(
        report.get("all_checks_passed") is True, f"{dataset}: a predeclared check failed"
    )
    manifest = report["sweep_manifest"]
    _require(manifest["seeds"] == SEEDS[dataset], f"{dataset}: seed count changed")
    _require(manifest["constants"] == CONSTANTS, f"{dataset}: sweep constants changed")
    _require(sorted(manifest["arms"]) == sorted(ARMS), f"{dataset}: arm set changed")
    cells = report["cells"]
    expected_episodes = SEEDS[dataset] - (int(report.get("min_seed", 1)) - 1)
    for arm in ARMS:
        cell = cells[f"{dataset}/{arm}"]
        _require(cell["episodes"] == expected_episodes, f"{dataset}/{arm}: incomplete cell")
        if cell["traced"]:
            _require(
                cell["replay_verified"] == cell["traced"] == cell["memory_match"],
                f"{dataset}/{arm}: a traced episode failed replay or memory match",
            )
    _require(report["oracle"][dataset]["draws"] == 500, f"{dataset}: oracle draws changed")
    return report


def _pct(value: float) -> str:
    return f"{100 * value:.1f}"


def _fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", r"{,}")


def _macros(dataset: str, report: dict[str, Any] | None) -> list[str]:
    tag = DATASETS[dataset]
    lines: list[str] = []

    def macro(name: str, value: str) -> None:
        lines.append(rf"\newcommand{{\HPO{tag}{name}}}{{{value}}}")

    if report is None:
        for arm_tag in ARMS.values():
            for metric in (
                "FWER",
                "FWERUpper",
                "FDR",
                "FDRUpper",
                "False",
                "Supported",
                "Power",
                "MedianN",
                "MedianNGap",
                "FinalAcc",
                "Regret",
                "Harmful",
                "Optimism",
                "OptimismLower",
                "OptimismLowerOracle",
                "Discoveries",
                "Trainings",
                "TrainingsMin",
                "Traced",
                "NullAttempted",
                "NullSupported",
                "BoundarySupported",
            ):
                macro(f"{arm_tag}{metric}", PENDING)
            for b in BINS:
                for metric in ("Attempted", "Supported", "Power", "MedianN"):
                    macro(f"{arm_tag}{metric}{b.title()}", PENDING)
        for name in (
            "Seeds",
            "Episodes",
            "OracleBest",
            "ReportSHA",
            "Commit",
            "TracedTotal",
            "ChecksPassed",
            "ChecksTotal",
            "UnpreviewedSeeds",
            "UnpreviewedFalse",
            "UnpreviewedFWERUpper",
            "UnpreviewedSHA",
        ) + tuple(
            f"{tag}{m}"
            for tag in ("PeekVsCertified", "ShaVsCertified")
            for m in (
                "Mean",
                "CILow",
                "CIHigh",
                "Median",
                "FirstBetter",
                "SecondBetter",
                "FirstBetterFive",
            )
        ):
            macro(name, PENDING)
        return lines

    cells = report["cells"]
    for arm, arm_tag in ARMS.items():
        c = cells[f"{dataset}/{arm}"]
        supported = int(c["discoveries_per_episode"] * c["episodes"] + 0.5)
        macro(f"{arm_tag}FWER", _pct(c["fwer"]))
        macro(f"{arm_tag}FWERUpper", _pct(c["fwer_upper_99"]))
        macro(f"{arm_tag}FDR", _pct(c["fdr"]))
        macro(f"{arm_tag}FDRUpper", _pct(c["fdr_upper_99"]))
        macro(f"{arm_tag}False", _fmt_int(c["false_discoveries_total"]))
        macro(f"{arm_tag}Supported", _fmt_int(supported))
        macro(f"{arm_tag}Power", f"{c['power']:.2f}")
        med = c["median_n_supported"]
        macro(f"{arm_tag}MedianN", "0" if not med else f"{med:.0f}")
        medg = c["median_n_supported_gap_floor"]
        macro(f"{arm_tag}MedianNGap", "0" if not medg else f"{medg:.0f}")
        macro(f"{arm_tag}FinalAcc", f"{100 * c['final_accuracy']:.1f}")
        macro(f"{arm_tag}Regret", f"{100 * c['regret']:.1f}")
        macro(f"{arm_tag}Harmful", _pct(c["harmful_fraction"]))
        opt = c.get("optimism")
        macro(f"{arm_tag}Optimism", PENDING if opt is None else f"{100 * opt:.2f}")
        low = c.get("optimism_lower_99")
        macro(f"{arm_tag}OptimismLower", PENDING if low is None else f"{100 * low:.2f}")
        macro(f"{arm_tag}Discoveries", f"{c['discoveries_per_episode']:.1f}")
        macro(f"{arm_tag}Trainings", _fmt_int(int(round(c["trainings_per_episode"]))))
        macro(f"{arm_tag}TrainingsMin", _fmt_int(int(c["trainings_min"])))
        macro(f"{arm_tag}Traced", str(c["traced"]))
        macro(f"{arm_tag}NullAttempted", _fmt_int(c["null_claims_attempted"]))
        macro(f"{arm_tag}NullSupported", _fmt_int(c["null_claims_supported"]))
        macro(f"{arm_tag}BoundarySupported", _fmt_int(c["boundary_supported"]))
        ol = c.get("optimism_lower_99_oracle")
        macro(
            f"{arm_tag}OptimismLowerOracle", PENDING if ol is None else f"{100 * ol:.2f}"
        )
        for b in BINS:
            att = c["attempted_by_bin"].get(b, 0)
            sup = c["supported_by_bin"].get(b, 0)
            med = c["median_n_by_bin"].get(b)
            macro(f"{arm_tag}Attempted{b.title()}", _fmt_int(att))
            macro(f"{arm_tag}Supported{b.title()}", _fmt_int(sup))
            macro(f"{arm_tag}Power{b.title()}", PENDING if not att else f"{sup / att:.2f}")
            macro(f"{arm_tag}MedianN{b.title()}", PENDING if not med else f"{med:.0f}")
    manifest = report["sweep_manifest"]
    checks = report["checks"]
    macro("Seeds", str(manifest["seeds"]))
    macro("Episodes", _fmt_int(manifest["seeds"] * len(ARMS)))
    macro("OracleBest", f"{100 * report['oracle'][dataset]['best'][1]:.1f}")
    macro("ReportSHA", r"\url{" + REPORT_SHA256[dataset] + "}")
    macro("Commit", manifest["git"]["commit"][:8])
    macro("TracedTotal", str(sum(cells[f"{dataset}/{a}"]["traced"] for a in ARMS)))
    macro("ChecksPassed", str(sum(1 for c in checks if c["passed"])))
    macro("ChecksTotal", str(len(checks)))
    for (a, b), pair_tag in (
        (("naive_peek", "adaptive_fwer"), "PeekVsCertified"),
        (("sha", "sha_certified"), "ShaVsCertified"),
    ):
        pair = report["paired"][f"{dataset}/{a}-{b}"]
        macro(f"{pair_tag}Mean", f"{100 * pair['mean']:.1f}")
        macro(f"{pair_tag}CILow", f"{100 * pair['ci99'][0]:.1f}")
        macro(f"{pair_tag}CIHigh", f"{100 * pair['ci99'][1]:.1f}")
        macro(f"{pair_tag}Median", f"{100 * pair['median']:.1f}")
        macro(f"{pair_tag}FirstBetter", _pct(pair["first_better_by_half_point"]))
        macro(f"{pair_tag}SecondBetter", _pct(pair["second_better_by_half_point"]))
        macro(f"{pair_tag}FirstBetterFive", _pct(pair["first_better_by_five_points"]))
    unpreviewed = report.get("_unpreviewed")
    if unpreviewed is not None:
        _require(
            unpreviewed["all_checks_passed"] is True,
            f"{dataset}: unpreviewed re-score failed",
        )
        cells11 = unpreviewed["cells"]
        macro("UnpreviewedSeeds", str(cells11[f"{dataset}/adaptive_fwer"]["episodes"]))
        macro(
            "UnpreviewedFalse",
            _fmt_int(
                sum(
                    cells11[f"{dataset}/{a}"]["false_discoveries_total"]
                    for a in (
                        "adaptive_fwer",
                        "grid_fwer",
                        "adaptive_elond",
                        "sha_certified",
                    )
                )
            ),
        )
        macro(
            "UnpreviewedFWERUpper",
            _pct(cells11[f"{dataset}/adaptive_fwer"]["fwer_upper_99"]),
        )
        macro("UnpreviewedSHA", r"\url{" + UNPREVIEWED_SHA256[dataset] + "}")
    return lines


def render(
    paths: dict[str, Path | None],
    output: Path,
    *,
    unpreviewed: dict[str, Path | None] | None = None,
    pinned: bool = True,
) -> None:
    lines = ["% Generated by render_hpo_results.py from the frozen HPO reports."]
    frozen = []
    for dataset in DATASETS:
        path = paths.get(dataset)
        report = None
        if path is not None and (REPORT_SHA256[dataset] is not None or not pinned):
            report = load_report(
                dataset, path, expected=REPORT_SHA256[dataset], pinned=pinned
            )
            extra = (unpreviewed or {}).get(dataset)
            if extra is not None:
                report["_unpreviewed"] = load_report(
                    dataset, extra, expected=UNPREVIEWED_SHA256[dataset], pinned=pinned
                )
            frozen.append(dataset)
        lines.extend(_macros(dataset, report))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"rendered {', '.join(frozen) or 'no'} frozen dataset(s); wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iris", type=Path, default=DATA / "hpo_report_iris.json")
    parser.add_argument(
        "--iris-unpreviewed", type=Path, default=DATA / "hpo_report_iris_seeds11-150.json"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--allow-unpinned",
        action="store_true",
        help="render a regenerated report without checking the frozen digest",
    )
    args = parser.parse_args()
    render(
        {
            "iris": args.iris if args.iris.exists() else None,
        },
        args.output,
        unpreviewed={
            "iris": args.iris_unpreviewed if args.iris_unpreviewed.exists() else None
        },
        pinned=not args.allow_unpinned,
    )


if __name__ == "__main__":
    main()
