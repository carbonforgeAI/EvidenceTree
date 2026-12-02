"""Render the figures for the live-training HPO audit (Iris confirmatory sweep).

Inputs are the frozen report ``paper/data/hpo-mlp/hpo_report_iris.json`` for
every aggregate the manuscript prints, plus the raw sweep artifacts under
``examples/hpo_mlp/runs`` (gitignored; produced by ``sweep.py`` and
``oracle.py``) for anything that needs per-claim or per-configuration detail:
``episodes.jsonl``, ``oracle-iris.npz``, and one traced ledger. Claims are
re-scored here exactly as ``report.py`` scores them (oracle mean of the clipped
paired difference, DELTA = 0.01), and the re-scored aggregates are asserted
against the frozen report so the figures cannot drift from the table.

Outputs (PDF + PNG in ``figures/generated``), one file per panel, without
letters or numbers, for the paper, where ``subcaption`` assembles the panels and
the captions carry the numbers through ``tables/hpo_metrics.tex``:

  hpo_results_a       error control: episodes with at least one false support
  hpo_results_b       final true accuracy
  hpo_dynamics_a      e-value trajectories of one traced episode
  hpo_dynamics_b      incumbent accuracy over claims
  hpo_dynamics_legend arm legend shared by the panels
"""

from __future__ import annotations

import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

REPORT = HERE.parent / "data" / "hpo-mlp" / "hpo_report_iris.json"
RUNS = ROOT / "examples" / "hpo_mlp" / "runs"
EPISODES = RUNS / "full-iris" / "episodes.jsonl"
ORACLE = RUNS / "oracle-iris.npz"
TRACED = RUNS / "full-iris" / "traced" / "iris-adaptive_fwer-seed1"
OUT = HERE / "generated"

FULL = 5.5
DELTA = 0.01
BOUNDS = (-0.10, 0.10)
CAP = 256
BINS = (("null", -math.inf, DELTA), ("weak", DELTA, 0.02), ("small", 0.02, 0.05),
        ("medium", 0.05, 0.10), ("large", 0.10, math.inf))

OI = {
    "blue": "#0072B2", "sky": "#56B4E9", "green": "#009E73", "orange": "#E69F00",
    "vermil": "#D55E00", "purple": "#CC79A7", "gray": "#8A8A8A", "black": "#000000",
}
ARMS = [
    ("adaptive_fwer", "adaptive, $\\alpha$-spending", OI["blue"], "-", "o"),
    ("grid_fwer", "grid, $\\alpha$-spending", OI["sky"], "--", "s"),
    ("adaptive_elond", "adaptive, e-LOND", OI["green"], "-.", "^"),
    ("naive_peek", "$z$-test at every look", OI["vermil"], "-", "v"),
    ("naive_pooled", "$z$-test pooled with pilot", OI["orange"], "--", "D"),
    ("pilot_only", "pilot mean only", OI["purple"], ":", "x"),
    ("sha", "SHA, reports winner", OI["gray"], ":", "P"),
    ("sha_certified", "SHA, certified", OI["black"], "-", "*"),
]
LOCAL_ARMS = [a for a in ARMS if a[0] not in ("sha", "sha_certified")]
CERTIFIED = ("adaptive_fwer", "grid_fwer", "adaptive_elond", "sha_certified")


def _configure() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8.0,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6,
        "axes.linewidth": 0.55, "lines.linewidth": 1.0, "lines.markersize": 3,
        "xtick.major.width": 0.55, "ytick.major.width": 0.55,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def _light(color: str, amount: float = 0.6) -> tuple[float, float, float]:
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def _xlabel(ax, one_line: str, two_lines: str) -> None:
    """Use the two-line label when the panel is rendered narrow (split PDFs)."""
    ax.set_xlabel(two_lines if ax.figure.get_figwidth() < 0.5 * FULL else one_line)

def _save(fig, name: str, *, tight: bool = True) -> None:
    """Write PDF and PNG; ``tight=False`` keeps the exact figure size so that
    panels assembled side by side in LaTeX share one height."""
    OUT.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"savefig.bbox": "tight" if tight else None}):
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


# --------------------------------------------------------------------------- data


def gap_bin(gap: float) -> str:
    for name, low, high in BINS:
        if low <= gap < high:
            return name
    return BINS[-1][0]


class Truth:
    def __init__(self, path: Path) -> None:
        with np.load(path) as raw:
            self.acc = raw["accuracy"].astype(np.float64)  # (840, 500)
        self.mean = self.acc.mean(axis=1)
        self.sd = self.acc.std(axis=1, ddof=1)
        self.best = int(self.mean.argmax())
        self._pairs: dict[tuple[int, int], tuple[float, float, np.ndarray]] = {}

    def pair(self, incumbent: int, candidate: int) -> tuple[float, float, np.ndarray]:
        key = (incumbent, candidate)
        if key not in self._pairs:
            clipped = np.clip(self.acc[candidate] - self.acc[incumbent], *BOUNDS)
            self._pairs[key] = (
                float(clipped.mean()),
                float(clipped.std(ddof=1) / math.sqrt(clipped.size)),
                clipped,
            )
        return self._pairs[key]


def load_episodes(truth: Truth) -> dict[str, list[dict]]:
    by_arm: dict[str, list[dict]] = defaultdict(list)
    with EPISODES.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["dataset"] != "iris":
                continue
            for claim in row["claims"]:
                gap, se, _ = truth.pair(claim["incumbent"], claim["candidate"])
                claim["gap"], claim["gap_se"], claim["bin"] = gap, se, gap_bin(gap)
                claim["true"] = gap > DELTA
                claim["false"] = claim["supported"] and not claim["true"]
                claim["harmful"] = claim["supported"] and gap <= 0.0
            row["final_accuracy"] = float(truth.mean[row["path"][-1]])
            row["any_false"] = any(c["false"] for c in row["claims"])
            by_arm[row["arm"]].append(row)
    for arm in by_arm:
        by_arm[arm].sort(key=lambda r: r["seed"])
    return by_arm


def assert_matches_report(by_arm: dict[str, list[dict]], report: dict) -> None:
    """The re-scored sweep must reproduce the frozen report's headline numbers."""
    for arm, rows in by_arm.items():
        cell = report["cells"][f"iris/{arm}"]
        assert len(rows) == cell["episodes"], arm
        fwer = np.mean([r["any_false"] for r in rows])
        false = sum(c["false"] for r in rows for c in r["claims"])
        final = np.mean([r["final_accuracy"] for r in rows])
        assert abs(fwer - cell["fwer"]) < 1e-9, (arm, fwer, cell["fwer"])
        assert false == cell["false_discoveries_total"], (arm, false)
        assert abs(final - cell["final_accuracy"]) < 1e-6, (arm, final)


def load_trace() -> list[dict]:
    """log e-value paths and thresholds for every claim of one traced episode."""
    events = sorted(glob.glob(str(TRACED / "events-*.jsonl")))
    claims: dict[str, dict] = {}
    with open(events[0], encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            p = row["payload"]
            if row["type"] == "verification_activated":
                claims[p["verification_id"]] = {
                    "index": p["claim_index"], "threshold": p["log_threshold"],
                    "log_e": [], "state": None,
                }
            elif row["type"] == "observation_recorded":
                c = claims[p["verification_id"]]
                c["log_e"].append(p["log_e_value"])
                if p["terminal"]:
                    c["state"] = p["terminal"]["state"]
    return sorted(claims.values(), key=lambda c: c["index"])


# -------------------------------------------------------------------- fig: results


def _split(name: str, height: float, panels) -> None:
    """Save each panel as its own PDF for LaTeX assembly with ``subcaption``.

    ``panels`` is a list of ``(suffix, width_fraction, draw)``; each panel is
    rendered at ``width_fraction`` of the text width so that its fonts keep
    their size when included at the same fraction of ``\\textwidth``.
    """
    for suffix, frac, draw in panels:
        fig, ax = plt.subplots(figsize=(frac * FULL, height), constrained_layout=True)
        draw(ax)
        _save(fig, f"{name}_{suffix}", tight=False)


def _legend(name: str, handles, ncol: int = 4) -> None:
    fig = plt.figure(figsize=(FULL, 0.42))
    fig.legend(handles=handles, loc="center", ncol=ncol, handlelength=2.2,
               columnspacing=1.2, handletextpad=0.5, fontsize=6.4)
    _save(fig, f"{name}_legend", tight=False)


def _arm_handles(keys=None) -> list[Line2D]:
    return [Line2D([], [], color=color, ls=ls, lw=0.9, marker=marker, ms=2.6,
                   mfc="white" if key in CERTIFIED else color, mec=color, label=label)
            for key, label, color, ls, marker in ARMS if keys is None or key in keys]


def panel_results_a(ax, report: dict, *, annotate: bool) -> None:
    """Realized any-false-support rate with its Wilson-99 upper bound."""
    cells = report["cells"]
    order = list(ARMS)
    ypos = {a[0]: i for i, a in enumerate(reversed(order))}
    ax.axvspan(0, 0.065, color="0.93", lw=0)
    ax.axvline(0.05, color="0.55", lw=0.6, ls="--")
    ax.text(0.05, len(order) - 0.45, "$\\alpha$", fontsize=7, color="0.4", ha="center")
    for key, label, color, _, marker in order:
        cell = cells[f"iris/{key}"]
        y = ypos[key]
        if key == "sha":
            if annotate:
                ax.text(0.02, y, "no confirmation step", fontsize=6, color="0.4",
                        va="center")
            continue
        upper = cell["fwer_upper_99"]
        ax.plot([cell["fwer"], upper], [y, y], color=color, lw=1.4, solid_capstyle="butt",
                clip_on=False)
        ax.plot(cell["fwer"], y, marker=marker, color=color, ms=4, mec=color,
                mfc="white" if key in CERTIFIED else color, zorder=3, clip_on=False)
        if annotate:
            txt = f"{100 * cell['fwer']:.0f}%"
            if cell["false_discoveries_total"]:
                txt += f" ({cell['false_discoveries_total']} false)"
            ax.text(min(upper, 0.995) + 0.02, y, txt, fontsize=6, va="center", color="0.2")
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels([a[1] for a in order][::-1])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(order) - 0.3)
    _xlabel(ax, "episodes with $\\geq$1 false support", "episodes with\n$\\geq$1 false support")
    ax.tick_params(axis="y", length=0)


def panel_results_b(ax, by_arm: dict[str, list[dict]], report: dict, *,
                    annotate: bool) -> None:
    """Final true accuracy over seeds, same arm order as panel (a)."""
    cells = report["cells"]
    order = list(ARMS)
    ypos = {a[0]: i for i, a in enumerate(reversed(order))}
    rng = np.random.default_rng(0)
    best = report["oracle"]["iris"]["best"][1]
    start = cells["iris/adaptive_fwer"]["start_accuracy"]
    ax.axvline(100 * best, color="0.5", lw=0.6, ls="--")
    ax.text(100 * best - 0.4, -0.55, "grid optimum", fontsize=6, color="0.4", ha="right",
            va="bottom")
    ax.axvline(100 * start, color="0.5", lw=0.6, ls=":")
    ax.text(100 * start + 0.4, len(order) - 0.45, "mean start", fontsize=6, color="0.4",
            ha="left")
    for key, label, color, _, marker in order:
        y = ypos[key]
        vals = 100 * np.array([r["final_accuracy"] for r in by_arm[key]])
        jitter = rng.uniform(-0.25, 0.25, size=vals.size)
        ax.scatter(vals, y + jitter, s=2.5, color=_light(color, 0.45), lw=0, zorder=2)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax.plot([q1, q3], [y, y], color=color, lw=1.4, zorder=3)
        ax.plot(med, y, marker=marker, color=color, ms=4.5, mec="black", mew=0.4, zorder=4)
        if annotate:
            ax.text(97.6, y, f"{vals.mean():.1f}", fontsize=6, ha="left", va="center",
                    color="0.2")
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.set_xlim(70, 101.5 if annotate else 100.5)
    ax.set_xticks([70, 80, 90, 100])
    ax.set_xlabel("final true val. accuracy (%)")
    if annotate:
        ax.text(97.6, len(order) - 0.45, "mean", fontsize=6, color="0.2", ha="left")


def fig_results(by_arm: dict[str, list[dict]], report: dict) -> None:
    # One PDF per panel, letters and numbers left to the LaTeX captions (paper).
    _split("hpo_results", 2.3, [
        ("a", 0.40, lambda ax: panel_results_a(ax, report, annotate=False)),
        ("b", 0.30, lambda ax: panel_results_b(ax, by_arm, report, annotate=False)),
    ])


# ------------------------------------------------------------------- fig: dynamics


def panel_dynamics_a(ax, trace: list[dict], *, annotate: bool) -> None:
    """E-value trajectories of one traced episode, normalised by threshold."""
    ax.axhline(1.0, color="0.3", lw=0.7)
    ax.text(1.1, 1.03, "support threshold", fontsize=6, ha="left", va="bottom", color="0.3")
    ax.axvline(CAP, color="0.6", lw=0.5, ls=":")
    ax.text(CAP * 0.92, 1.17, "cap", fontsize=6, ha="right", va="top", color="0.4")
    for c in trace:
        y = np.array(c["log_e"]) / c["threshold"]
        x = np.arange(1, y.size + 1)
        ok = c["state"] == "supported"
        ax.plot(x, y, color=OI["blue"] if ok else OI["vermil"], lw=0.7 if ok else 0.6,
                alpha=0.9 if ok else 0.7)
    if annotate:
        n_ok = sum(c["state"] == "supported" for c in trace)
        ax.text(0.97, 0.13, f"{n_ok} supported", color=OI["blue"], fontsize=6.5,
                transform=ax.transAxes, ha="right")
        ax.text(0.97, 0.04, f"{len(trace) - n_ok} exhausted the cap", color=OI["vermil"],
                fontsize=6.5, transform=ax.transAxes, ha="right")
    ax.set_xscale("log")
    ax.set_xlim(1, 300)
    ax.set_ylim(-0.55, 1.2)
    _xlabel(ax, "confirmation observations (log)", "confirmation\nobservations (log)")
    ax.set_ylabel("log e-value / log threshold")


def panel_dynamics_b(ax, truth: Truth, by_arm: dict[str, list[dict]],
                     report: dict) -> list[Line2D]:
    """True accuracy of the incumbent after k claims, mean over episodes."""
    K = 33
    handles = []
    for key, label, color, ls, marker in ARMS:
        rows = by_arm[key]
        curve = np.zeros((len(rows), K))
        for i, r in enumerate(rows):
            incs = [c["incumbent"] for c in r["claims"]]
            for k in range(K):
                code = incs[k] if k < len(incs) else r["path"][-1]
                curve[i, k] = truth.mean[code]
        mean = 100 * curve.mean(axis=0)
        (h,) = ax.plot(range(K), mean, color=color, ls=ls, lw=0.9, label=label,
                       marker=marker, ms=2.6, markevery=(0, 4),
                       mfc="white" if key in CERTIFIED else color, mec=color)
        handles.append(h)
    best = report["oracle"]["iris"]["best"][1]
    ax.axhline(100 * best, color="0.5", lw=0.6, ls="--")
    ax.text(K - 1.5, 100 * best + 0.35, "grid optimum", fontsize=6, color="0.4",
            ha="right", va="bottom")
    ax.set_xlim(0, K - 1)
    ax.set_ylim(72, 98)
    ax.set_xlabel("claims attempted")
    ax.set_ylabel("true acc. of incumbent (%)")
    return handles


def fig_dynamics(truth: Truth, by_arm: dict[str, list[dict]], trace: list[dict],
                 report: dict) -> None:
    _split("hpo_dynamics", 2.45, [
        ("a", 0.325, lambda ax: panel_dynamics_a(ax, trace, annotate=False)),
        ("b", 0.345, lambda ax: panel_dynamics_b(ax, truth, by_arm, report)),
    ])
    _legend("hpo_dynamics", _arm_handles())


# ----------------------------------------------------------------------------- main


def main() -> int:
    _configure()
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    truth = Truth(ORACLE)
    assert truth.best == report["oracle"]["iris"]["best"][0]
    by_arm = load_episodes(truth)
    assert_matches_report(by_arm, report)
    trace = load_trace()
    fig_results(by_arm, report)
    fig_dynamics(truth, by_arm, trace, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
