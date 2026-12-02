#!/usr/bin/env python3
"""All-null false-support audit of a "restart after an inconclusive verification" policy.

The archived benchmark ``paper/data/benchmark-20260810T200351Z-11059901.json`` was
produced by a synthetic harness (``src/evidence_tree/synthetic.py`` at commit
252a8f8) that has since been deleted.  This script re-implements that harness's
``lucky_null`` world seed-for-seed on top of the live, formula-identical e-process
and procedure code, reproduces the archived cells as a gate, and then measures
what happens when an investigator answers an inconclusive verification (the
128-draw cap is reached without a crossing) by discarding the e-value, opening a
fresh confirmation stream for the same edge, and retesting under the *same* claim
index with the *same* allocated alpha.  That is the move EvidenceTree forbids.
The matched valid alternative (carry the log e-value forward as a baseline into
the fresh stream, which is EvidenceTree's continuation rule) is computed as a
control.

Run::

    .venv/bin/python scripts/restart_policy_audit.py --seeds 5000

Everything is deterministic: the confirmation and pilot values are pure SHA-256
hashes of (seed, edge, stream, index), so the numbers do not depend on the number
of worker processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from evidence_tree.ir import CompilerPolicy, EProcessIR
from evidence_tree.procedures import ELOND, AlphaSpendingFWER
from evidence_tree.stats import (
    ADAPTIVE_BETTING_V1,
    AFFINE_NORMALIZATION_V1,
    GRID_MIXTURE_V1,
    instantiate_eprocess,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_AUDIT = REPO_ROOT / "paper" / "data" / "benchmark-20260810T200351Z-11059901.json"
DEFAULT_OUTPUT = REPO_ROOT / "paper" / "data" / "restart_policy_audit.json"
FROZEN_HARNESS_COMMIT = "252a8f8"

HASH_PREFIX = "evidence-tree-v1"
ALPHA = 0.05
Z_99 = 2.576  # the constant the frozen harness used for its 99% Wilson bound
NAIVE_FIXED_TIME_V1 = "naive_fixed_time_v1"


# --------------------------------------------------------------------------- world


@dataclass(frozen=True)
class World:
    """The frozen harness's ``lucky_null`` preset plus its hard-coded constants."""

    name: str = "lucky_null"
    branching: int = 8
    depth: int = 5
    max_samples: int = 128  # confirmation draws per verification attempt
    pilot_draws: int = 8
    episode_budget: int = 8192  # confirmation observations per episode
    pilot_stream: str = "pilot"
    confirm_stream: str = "confirm"
    lower: float = -1.0
    upper: float = 1.0
    null_boundary: float = 0.0


LUCKY_NULL = World()


def uniform(seed: int, edge_id: str, stream: str, index: int) -> float:
    """The frozen harness's ``_uniform``: a pure hash of the draw's coordinates."""

    key = f"{HASH_PREFIX}|{seed}|{edge_id}|{stream}|{index}".encode()
    integer = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return integer / 2**64


def edge_id(path: tuple[int, ...]) -> str:
    return ".".join(map(str, path))


def rademacher(seed: int, path: tuple[int, ...], stream: str, index: int) -> float:
    """Every edge of ``lucky_null`` is null: a fair +/-1 draw."""

    return -1.0 if uniform(seed, edge_id(path), stream, index) < 0.5 else 1.0


def confirmation_stream(world: World, attempt: int) -> str:
    """Attempt 0 reads the archived ``confirm`` stream; restart k reads ``confirm-rk``."""

    if attempt == 0:
        return world.confirm_stream
    return f"{world.confirm_stream}-r{attempt}"


# ---------------------------------------------------------------------- procedures


@dataclass(frozen=True)
class PerClaim:
    """Uncorrected per-claim alpha; the frozen harness's benchmark-only baseline."""

    alpha: float = ALPHA
    name: str = "per_claim"

    def allocation(self, index: int, prior_supports: int = 0) -> float:
        del index, prior_supports
        return self.alpha


PROCEDURES: dict[str, Any] = {
    "alpha_spending_fwer": AlphaSpendingFWER(ALPHA),
    "e_lond": ELOND(ALPHA),
    "per_claim": PerClaim(ALPHA),
}


# ---------------------------------------------------------------------- e-processes


class NaivePeekProcess:
    """The frozen harness's ``_NaivePeekProcess``: fixed-time Hoeffding at every look.

    ``log_e = 2 n (max(0, mean - boundary))^2`` on the values affinely mapped to
    [0, 1].  Intentionally not an e-process; kept only so the archived
    ``naive_peek`` cell can be reproduced as an extra gate row.
    """

    def __init__(self, world: World) -> None:
        width = world.upper - world.lower
        self._lower = world.lower
        self._width = width
        self._boundary = (world.null_boundary - world.lower) / width
        self._observations = 0
        self._sum = 0.0
        self._log_e = 0.0

    @property
    def log_e_value(self) -> float:
        return self._log_e

    def update(self, value: float) -> float:
        x = (value - self._lower) / self._width
        self._observations += 1
        self._sum += x
        excess = max(0.0, self._sum / self._observations - self._boundary)
        self._log_e = 2.0 * self._observations * excess * excess
        return self._log_e


def eprocess_ir(backend: str, world: World = LUCKY_NULL) -> EProcessIR:
    """The leaf IR the frozen compiler emitted for the synthetic one-sided claim.

    The frozen ``compile_verification`` built exactly this object (plus an
    ``obligations`` field that the live IR no longer carries); the backend
    configuration comes from ``CompilerPolicy.backend_configuration`` in both
    versions, so the update numerics are the same program.
    """

    return EProcessIR(
        kind="bounded_mean",
        backend=backend,
        backend_version=1,
        normalization=AFFINE_NORMALIZATION_V1,
        lower=world.lower,
        upper=world.upper,
        configuration=CompilerPolicy(betting_strategy=backend).backend_configuration(),  # type: ignore[arg-type]
        direction="greater",
        null_boundary=world.null_boundary,
    )


_IR_CACHE: dict[tuple[str, World], EProcessIR] = {}


def fresh_process(backend: str, world: World = LUCKY_NULL) -> Any:
    """A fresh evidence process at E = 1."""

    if backend == NAIVE_FIXED_TIME_V1:
        return NaivePeekProcess(world)
    key = (backend, world)
    ir = _IR_CACHE.get(key)
    if ir is None:
        ir = _IR_CACHE[key] = eprocess_ir(backend, world)
    return instantiate_eprocess(ir)


# -------------------------------------------------------------------------- policies

BASE_POLICIES: dict[str, tuple[str, str]] = {
    "naive_peek": (NAIVE_FIXED_TIME_V1, "per_claim"),
    "per_claim_e": (ADAPTIVE_BETTING_V1, "per_claim"),
    "e_fwer_grid": (GRID_MIXTURE_V1, "alpha_spending_fwer"),
    "e_fwer_adaptive": (ADAPTIVE_BETTING_V1, "alpha_spending_fwer"),
    "e_lond_adaptive": (ADAPTIVE_BETTING_V1, "e_lond"),
}
GATE_POLICIES: tuple[str, ...] = (
    "e_fwer_grid",
    "e_fwer_adaptive",
    "e_lond_adaptive",
    "per_claim_e",
)
EXTRA_GATE_POLICIES: tuple[str, ...] = ("naive_peek",)
RESTART_BASES: tuple[str, ...] = ("e_lond_adaptive", "e_fwer_grid")
RESTART_SWEEP: tuple[int | None, ...] = (1, 2, 3, None)  # None: until the budget is gone
# The matched valid rule for every e-LOND restart count reported in the main
# table, plus R = 1 for the grid base.  The budget-limited e-LOND continuation
# chains up to 64 attempts while retaining every factor.  The grid-mixture
# e-process is about five times slower per update, so only its R = 1 control runs.
CONTROL_CELLS: tuple[tuple[str, int | None], ...] = (
    ("e_lond_adaptive", 1),
    ("e_lond_adaptive", 2),
    ("e_lond_adaptive", 3),
    ("e_fwer_grid", 1),
    ("e_lond_adaptive", None),
)


@dataclass(frozen=True)
class PolicySpec:
    """A base policy plus what it does with an inconclusive verification.

    ``restarts``: 0 reproduces the archived harness; ``k`` allows at most ``k``
    fresh-stream retests of the same claim; ``None`` retests until the episode's
    confirmation budget is exhausted.  ``carry_forward`` switches the retest from
    the invalid rule (discard the e-value, restart from E = 1 under the same
    threshold) to EvidenceTree's valid continuation (the fresh stream's log
    e-value is added to the log e-value the first stream ended with).
    """

    base: str
    restarts: int | None = 0
    carry_forward: bool = False

    def __post_init__(self) -> None:
        if self.base not in BASE_POLICIES:
            raise ValueError(f"unknown base policy: {self.base}")
        if self.restarts is not None and self.restarts < 0:
            raise ValueError("restarts must be nonnegative or None")
        if self.carry_forward and self.restarts == 0:
            raise ValueError("carry_forward needs at least one continuation")

    @property
    def backend(self) -> str:
        return BASE_POLICIES[self.base][0]

    @property
    def procedure(self) -> Any:
        return PROCEDURES[BASE_POLICIES[self.base][1]]

    @property
    def restart_label(self) -> str:
        return "budget_limited" if self.restarts is None else str(self.restarts)

    @property
    def label(self) -> str:
        if self.restarts == 0:
            return self.base
        rule = "carry_forward" if self.carry_forward else "restart"
        return f"{self.base}+{rule}(R={self.restart_label})"


# --------------------------------------------------------------------------- episode


@dataclass(frozen=True)
class Episode:
    seed: int
    supports: int
    confirmation_samples: int
    claims_tested: int
    restart_attempts: int  # attempts beyond the first, summed over claims
    supports_on_restart: int  # supports whose crossing happened on a restart


class Lane:
    """The frozen ``_MemoryLane`` bookkeeping: claim index and prior supports."""

    def __init__(self) -> None:
        self.activations = 0
        self.supports = 0


def verify_claim(
    spec: PolicySpec,
    world: World,
    seed: int,
    path: tuple[int, ...],
    lane: Lane,
    remaining_budget: int,
) -> tuple[bool, int, int]:
    """Verify one claim.  Returns ``(supported, draws_used, attempts_started)``.

    The claim index advances once and the threshold is fixed once, for the
    whole sequence of attempts; that is precisely the invalid reuse under test.
    """

    lane.activations += 1
    allocated = spec.procedure.allocation(lane.activations, lane.supports)
    threshold = -math.log(allocated)
    used_total = 0
    baseline = 0.0
    attempt = 0
    while True:
        remaining = remaining_budget - used_total
        if remaining <= 0:
            return False, used_total, attempt
        cap = min(world.max_samples, remaining)
        process = fresh_process(spec.backend, world)
        stream = confirmation_stream(world, attempt)
        log_e = 0.0
        for index in range(cap):
            log_e = process.update(rademacher(seed, path, stream, index))
            if baseline + log_e >= threshold:
                lane.supports += 1
                return True, used_total + index + 1, attempt + 1
        used_total += cap
        attempt += 1
        if spec.restarts is not None and attempt > spec.restarts:
            return False, used_total, attempt
        if spec.carry_forward:
            baseline += log_e


def run_episode(spec: PolicySpec, seed: int, world: World = LUCKY_NULL) -> Episode:
    """The frozen ``run_episode`` greedy loop on the memory lane."""

    lane = Lane()
    supports = 0
    confirmation_samples = 0
    claims_tested = 0
    restart_attempts = 0
    supports_on_restart = 0
    frontier: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    while frontier and confirmation_samples < world.episode_budget:
        frontier.sort(key=lambda item: (-item[0], item[1]))
        _, parent_path = frontier.pop(0)
        if len(parent_path) >= world.depth:
            continue
        candidates: list[tuple[float, tuple[int, ...]]] = []
        for child_index in range(world.branching):
            path = (*parent_path, child_index)
            pilot = statistics.fmean(
                rademacher(seed, path, world.pilot_stream, index)
                for index in range(world.pilot_draws)
            )
            candidates.append((pilot, path))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        for pilot, path in candidates:
            remaining = world.episode_budget - confirmation_samples
            if remaining <= 0:
                break
            claims_tested += 1
            supported, used, attempts = verify_claim(
                spec, world, seed, path, lane, remaining
            )
            confirmation_samples += used
            restart_attempts += max(0, attempts - 1)
            if not supported:
                continue
            supports += 1
            supports_on_restart += int(attempts > 1)
            frontier.append((pilot, path))
    return Episode(
        seed=seed,
        supports=supports,
        confirmation_samples=confirmation_samples,
        claims_tested=claims_tested,
        restart_attempts=restart_attempts,
        supports_on_restart=supports_on_restart,
    )


# ------------------------------------------------------------------------- driver


def _simulate_chunk(
    task: tuple[str, int | None, bool, int, int],
) -> tuple[list[tuple[int, int, int, int, int, int]], float]:
    base, restarts, carry_forward, start, stop = task
    spec = PolicySpec(base, restarts, carry_forward)
    t0 = time.perf_counter()
    rows = [
        (
            episode.seed,
            episode.supports,
            episode.confirmation_samples,
            episode.claims_tested,
            episode.restart_attempts,
            episode.supports_on_restart,
        )
        for episode in (run_episode(spec, seed) for seed in range(start, stop))
    ]
    return rows, time.perf_counter() - t0


CellCallback = Callable[[PolicySpec, list[Episode], float], None]


def simulate_many(
    specs: Sequence[PolicySpec],
    seeds: range,
    *,
    workers: int = 1,
    chunk: int | None = None,
    on_cell_done: CellCallback | None = None,
) -> list[list[Episode]]:
    """Run every spec on every seed; the results do not depend on ``workers``.

    All chunks of all cells go to one pool up front, so a slow cell's last
    chunks never leave the other workers idle.  ``on_cell_done`` receives each
    finished cell together with the seconds its chunks spent inside workers.
    """

    if workers <= 1 or len(seeds) <= 1:
        results: list[list[Episode]] = []
        for spec in specs:
            t0 = time.perf_counter()
            episodes = [run_episode(spec, seed) for seed in seeds]
            if on_cell_done is not None:
                on_cell_done(spec, episodes, time.perf_counter() - t0)
            results.append(episodes)
        return results
    if chunk is None:
        # Small chunks balance the load across fast and slow cores.
        chunk = max(1, min(50, math.ceil(len(seeds) / (16 * workers))))
    tasks: list[tuple[str, int | None, bool, int, int]] = []
    owners: list[int] = []
    for index, spec in enumerate(specs):
        for start in range(seeds.start, seeds.stop, chunk):
            stop = min(start + chunk, seeds.stop)
            tasks.append((spec.base, spec.restarts, spec.carry_forward, start, stop))
            owners.append(index)
    rows: list[list[tuple[int, int, int, int, int, int]]] = [[] for _ in specs]
    core_seconds = [0.0] * len(specs)
    pending = [owners.count(index) for index in range(len(specs))]
    finished: list[list[Episode]] = [[] for _ in specs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # ``map`` yields in submission order and tasks are grouped by cell, so a
        # cell is complete exactly when its last chunk is yielded.
        parts = pool.map(_simulate_chunk, tasks)
        for owner, (part, elapsed) in zip(owners, parts, strict=True):
            rows[owner].extend(part)
            core_seconds[owner] += elapsed
            pending[owner] -= 1
            if pending[owner] == 0:
                rows[owner].sort()
                finished[owner] = [Episode(*row) for row in rows[owner]]
                if on_cell_done is not None:
                    on_cell_done(specs[owner], finished[owner], core_seconds[owner])
    return finished


def simulate(
    spec: PolicySpec,
    seeds: range,
    *,
    workers: int = 1,
    chunk: int | None = None,
) -> list[Episode]:
    """Run one spec on every seed; see ``simulate_many``."""

    return simulate_many([spec], seeds, workers=workers, chunk=chunk)[0]


def wilson_interval(successes: int, count: int, z: float = Z_99) -> tuple[float, float]:
    if count <= 0:
        return 0.0, 1.0
    proportion = successes / count
    denominator = 1.0 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def aggregate(episodes: list[Episode]) -> dict[str, Any]:
    count = len(episodes)
    with_support = sum(1 for episode in episodes if episode.supports > 0)
    samples = [float(episode.confirmation_samples) for episode in episodes]
    lower, upper = wilson_interval(with_support, count)
    return {
        "episodes": count,
        "episodes_with_support": with_support,
        "fwer": with_support / count if count else 0.0,
        "fwer_wilson_99": [lower, upper],
        "mean_discoveries": statistics.fmean(e.supports for e in episodes)
        if count
        else 0.0,
        "mean_confirmation_samples": statistics.fmean(samples) if count else 0.0,
        "median_confirmation_samples": statistics.median(samples) if count else 0.0,
        "mean_claims_tested": (
            statistics.fmean(e.claims_tested for e in episodes) if count else 0.0
        ),
        "mean_restart_attempts": (
            statistics.fmean(e.restart_attempts for e in episodes) if count else 0.0
        ),
        "supports_on_restart": sum(e.supports_on_restart for e in episodes),
    }


# ---------------------------------------------------------------------------- gate

GATE_FIELDS: dict[str, float] = {
    "fwer": 5e-5,
    "mean_discoveries": 5e-5,
    "mean_confirmation_samples": 5e-4,
}


def load_archived_cells(
    path: Path = ARCHIVED_AUDIT, world: str = "lucky_null"
) -> dict[str, Any]:
    report = json.loads(path.read_text())
    cells = {
        cell["policy"]: cell["metrics"]
        for cell in report["cells"]
        if cell["world"] == world
    }
    return {
        "benchmark_id": report["benchmark_id"],
        "repetitions": report["repetitions"],
        "cells": cells,
    }


def compare_gate(
    archived: dict[str, float], reproduced: dict[str, float]
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    matched = True
    for field, tolerance in GATE_FIELDS.items():
        difference = reproduced[field] - archived[field]
        ok = abs(difference) <= tolerance
        matched = matched and ok
        rows[field] = {
            "archived": archived[field],
            "reproduced": reproduced[field],
            "difference": difference,
            "tolerance": tolerance,
            "matched": ok,
        }
    return {"matched": matched, "fields": rows}


# ------------------------------------------------------------------------ metadata


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "head": head,
        "dirty": bool(status) if status is not None else None,
        "frozen_harness_commit": FROZEN_HARNESS_COMMIT,
    }


def _cpu_brand() -> str | None:
    try:
        completed = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or None
    return completed.stdout.strip() or None


def environment() -> dict[str, Any]:
    try:
        package_version = metadata.version("evidence-tree")
    except metadata.PackageNotFoundError:
        package_version = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "cpu": _cpu_brand(),
        "cpu_count": os.cpu_count(),
        "evidence_tree": package_version,
    }


# ------------------------------------------------------------------------------ main


def _fmt_interval(interval: list[float]) -> str:
    return f"[{interval[0]:.4f}, {interval[1]:.4f}]"


def _print_arm_row(cell: dict[str, Any]) -> None:
    m = cell["metrics"]
    print(
        f"  {cell['label']:<44s} {m['fwer']:7.4f} "
        f"{_fmt_interval(m['fwer_wilson_99']):>18s} "
        f"{m['mean_discoveries']:10.4f} {m['mean_confirmation_samples']:9.1f} "
        f"{m['supports_on_restart']:10d}"
    )


def run_audit(
    seeds: range,
    *,
    workers: int,
    archived_path: Path = ARCHIVED_AUDIT,
    progress: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    archived = load_archived_cells(archived_path)
    gate_evaluable = (seeds.start, seeds.stop) == (0, archived["repetitions"])
    gate_specs = [PolicySpec(policy) for policy in (*GATE_POLICIES, *EXTRA_GATE_POLICIES)]
    restart_specs = [
        PolicySpec(base, restarts) for base in RESTART_BASES for restarts in RESTART_SWEEP
    ]
    control_specs = [
        PolicySpec(base, restarts, carry_forward=True) for base, restarts in CONTROL_CELLS
    ]
    specs = [*gate_specs, *restart_specs, *control_specs]
    cell_core_seconds: dict[str, float] = {}
    metrics_by_label: dict[str, dict[str, Any]] = {}

    def on_cell_done(
        spec: PolicySpec, episodes: list[Episode], core_seconds: float
    ) -> None:
        metrics = metrics_by_label[spec.label] = aggregate(episodes)
        cell_core_seconds[spec.label] = core_seconds
        if progress:
            print(
                f"  {spec.label:<44s} fwer={metrics['fwer']:.4f} "
                f"disc={metrics['mean_discoveries']:.4f} "
                f"n={metrics['mean_confirmation_samples']:.1f} "
                f"({core_seconds:.0f} core-s)",
                file=sys.stderr,
                flush=True,
            )

    if progress:
        print(
            f"{len(specs)} cells over seeds {seeds.start}..{seeds.stop - 1} "
            f"with {workers} worker(s)",
            file=sys.stderr,
        )
    simulate_many(specs, seeds, workers=workers, on_cell_done=on_cell_done)

    gate_cells: list[dict[str, Any]] = []
    gate_passed = True
    for spec in gate_specs:
        metrics = metrics_by_label[spec.label]
        row: dict[str, Any] = {
            "policy": spec.base,
            "required": spec.base in GATE_POLICIES,
            "reproduced": metrics,
            "archived": archived["cells"].get(spec.base),
        }
        if gate_evaluable and row["archived"] is not None:
            row["comparison"] = compare_gate(row["archived"], metrics)
            if row["required"]:
                gate_passed = gate_passed and row["comparison"]["matched"]
        gate_cells.append(row)

    def arm_cell(spec: PolicySpec, rule: str) -> dict[str, Any]:
        return {
            "label": spec.label,
            "base_policy": spec.base,
            "restarts": spec.restart_label,
            "inconclusive_rule": rule,
            "metrics": metrics_by_label[spec.label],
        }

    restart_cells = [arm_cell(s, "discard_and_restart_same_alpha") for s in restart_specs]
    control_cells = [arm_cell(s, "carry_forward_log_e_value") for s in control_specs]
    elapsed = time.perf_counter() - started
    script = Path(__file__).resolve()
    return {
        "schema": "restart_policy_audit_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": {
            "path": str(script.relative_to(REPO_ROOT)),
            "sha256": sha256_of(script),
        },
        "git": git_state(),
        "environment": environment(),
        "seeds": {"start": seeds.start, "stop": seeds.stop, "count": len(seeds)},
        "world": asdict(LUCKY_NULL),
        "alpha": ALPHA,
        "stream_key": (
            f"sha256('{HASH_PREFIX}|{{seed}}|{{edge}}|{{stream}}|{{index}}')[:8] / 2**64"
        ),
        "restart_streams": "attempt 0 reads 'confirm'; restart k reads 'confirm-rk'",
        "archived_audit": {
            "path": str(archived_path.relative_to(REPO_ROOT)),
            "sha256": sha256_of(archived_path),
            "benchmark_id": archived["benchmark_id"],
            "repetitions": archived["repetitions"],
        },
        "reproduction_gate": {
            "evaluable": gate_evaluable,
            "status": ("passed" if gate_passed else "failed")
            if gate_evaluable
            else "not_evaluable",
            "required_policies": list(GATE_POLICIES),
            "tolerances": GATE_FIELDS,
            "cells": gate_cells,
        },
        "restart_policy": {
            "description": (
                "After an attempt reaches the per-verification cap without crossing, "
                "discard its e-value, open a fresh confirmation stream for the same "
                "edge, restart from E = 1, and retest under the same claim index and "
                "the same allocated alpha; support if any attempt crosses."
            ),
            "wilson_z": Z_99,
            "cells": restart_cells,
        },
        "carry_forward_control": {
            "description": (
                "EvidenceTree's valid continuation: the fresh stream's log e-value is "
                "added to the log e-value the first stream ended with, and the claim "
                "is supported only when that running total crosses the same threshold."
            ),
            "cells": control_cells,
        },
        "run_time_seconds": elapsed,
        "cell_core_seconds": cell_core_seconds,
        "workers": workers,
    }


def print_summary(report: dict[str, Any]) -> None:
    seeds = report["seeds"]
    print(
        f"restart policy audit: {report['world']['name']}, "
        f"seeds {seeds['start']}..{seeds['stop'] - 1}"
    )
    gate = report["reproduction_gate"]
    print(f"\nreproduction gate: {gate['status']}")
    print(f"  {'policy':<16s} {'fwer':>15s} {'mean_disc':>15s} {'mean_n':>21s}  match")
    for cell in gate["cells"]:
        rep = cell["reproduced"]
        arc = cell["archived"]
        if arc is None:
            arc = {
                "fwer": float("nan"),
                "mean_discoveries": float("nan"),
                "mean_confirmation_samples": float("nan"),
            }
        match = cell.get("comparison", {}).get("matched")
        flag = "-" if match is None else ("yes" if match else "NO")
        print(
            f"  {cell['policy']:<16s} "
            f"{arc['fwer']:.4f}/{rep['fwer']:.4f}  "
            f"{arc['mean_discoveries']:.4f}/{rep['mean_discoveries']:.4f}  "
            f"{arc['mean_confirmation_samples']:10.4f}/"
            f"{rep['mean_confirmation_samples']:10.4f}  "
            f"{flag}{'' if cell['required'] else ' (extra)'}"
        )
    print("  (archived/reproduced)")
    print("\nrestart after an inconclusive verification (same claim index, same alpha):")
    print(
        f"  {'policy':<44s} {'fwer':>7s} {'wilson 99%':>18s} "
        f"{'mean_disc':>10s} {'mean_n':>9s} {'on_restart':>10s}"
    )
    for cell in report["restart_policy"]["cells"]:
        _print_arm_row(cell)
    print("\ncarry-forward control (valid continuation):")
    for cell in report["carry_forward_control"]["cells"]:
        _print_arm_row(cell)
    print(
        f"\nrun time: {report['run_time_seconds']:.1f}s with {report['workers']} worker(s)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, default=5000, help="simulate seeds 0..N-1")
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1, help="worker processes"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="JSON report path"
    )
    parser.add_argument(
        "--no-write", action="store_true", help="print only; do not write JSON"
    )
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    report = run_audit(range(args.seeds), workers=max(1, args.workers))
    print_summary(report)
    if not args.no_write:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
        print(f"wrote {args.output}")
    return 0 if report["reproduction_gate"]["status"] != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
