"""Structural checks for ``scripts/restart_policy_audit.py``.

The script is a standalone audit, not a package module, so it is loaded from its
path.  The tests run serially on seeds 0..49; the full 5000-seed reproduction
gate is the script's own job.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "restart_policy_audit.py"
REPORT = (
    Path(__file__).resolve().parents[1]
    / "paper"
    / "data"
    / "restart_policy_audit.json"
)
TABLES = (
    Path(__file__).resolve().parents[1] / "paper" / "tables" / "partial_diagnostics.tex",
    Path(__file__).resolve().parents[1]
    / "paper"
    / "tables"
    / "partial_diagnostics_procedures.tex",
)
SEEDS = range(50)

# Computed once from the frozen harness's hash recipe
# sha256("evidence-tree-v1|{seed}|{edge}|{stream}|{index}")[:8] / 2**64.
KNOWN_UNIFORMS = {
    (0, "0", "confirm", 0): 0.577189151744183,
    (0, "0", "pilot", 0): 0.13027708031350033,
    (7, "1.2.3", "confirm-r1", 5): 0.622063813039817,
    (4999, "7", "confirm", 127): 0.6085257922711338,
}


@pytest.fixture(scope="module")
def audit() -> ModuleType:
    # Imported by name off sys.path rather than from a file spec so that spawned
    # pool workers (which inherit sys.path) can unpickle the chunk function.
    scripts = str(SCRIPT.parent)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module("restart_policy_audit")


@pytest.fixture(scope="module")
def controlled(audit: ModuleType) -> list:
    return audit.simulate(audit.PolicySpec("e_lond_adaptive"), SEEDS, workers=1)


@pytest.fixture(scope="module")
def restarted(audit: ModuleType) -> list:
    return audit.simulate(audit.PolicySpec("e_lond_adaptive", restarts=1), SEEDS, workers=1)


def test_hash_stream_matches_frozen_harness(audit: ModuleType) -> None:
    for (seed, edge, stream, index), expected in KNOWN_UNIFORMS.items():
        assert audit.uniform(seed, edge, stream, index) == expected
    assert audit.edge_id((1, 2, 3)) == "1.2.3"
    assert audit.edge_id(()) == ""
    assert audit.rademacher(0, (0,), "confirm", 0) == 1.0  # u = 0.577 >= 0.5
    assert audit.rademacher(0, (0,), "pilot", 0) == -1.0  # u = 0.130 < 0.5


def test_restart_streams_are_fresh_and_named(audit: ModuleType) -> None:
    world = audit.LUCKY_NULL
    assert audit.confirmation_stream(world, 0) == "confirm"
    assert audit.confirmation_stream(world, 1) == "confirm-r1"
    assert audit.confirmation_stream(world, 3) == "confirm-r3"
    values = [
        tuple(
            audit.rademacher(0, (2,), audit.confirmation_stream(world, k), i)
            for i in range(16)
        )
        for k in range(3)
    ]
    assert len(set(values)) == 3


def test_world_matches_archived_preset(audit: ModuleType) -> None:
    world = audit.LUCKY_NULL
    assert (world.branching, world.depth, world.max_samples) == (8, 5, 128)
    assert (world.pilot_draws, world.episode_budget) == (8, 8192)
    assert audit.ALPHA == 0.05
    for backend in ("adaptive_betting_v1", "grid_mixture_v1"):
        ir = audit.eprocess_ir(backend)
        assert ir.backend == backend
        assert (ir.lower, ir.upper, ir.null_boundary, ir.direction) == (
            -1.0,
            1.0,
            0.0,
            "greater",
        )
    grid = audit.eprocess_ir("grid_mixture_v1").configuration
    assert tuple(grid["fractions"]) == (0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
    assert len(grid["weights"]) == 6 and sum(grid["weights"]) == pytest.approx(1.0)


def test_policy_spec_labels_and_validation(audit: ModuleType) -> None:
    assert audit.PolicySpec("e_lond_adaptive").label == "e_lond_adaptive"
    assert audit.PolicySpec("e_lond_adaptive", 2).label == "e_lond_adaptive+restart(R=2)"
    assert (
        audit.PolicySpec("e_fwer_grid", None).label
        == "e_fwer_grid+restart(R=budget_limited)"
    )
    assert (
        audit.PolicySpec("e_fwer_grid", 1, carry_forward=True).label
        == "e_fwer_grid+carry_forward(R=1)"
    )
    with pytest.raises(ValueError):
        audit.PolicySpec("unknown_policy")
    with pytest.raises(ValueError):
        audit.PolicySpec("e_lond_adaptive", 0, carry_forward=True)
    assert [
        restarts
        for base, restarts in audit.CONTROL_CELLS
        if base == "e_lond_adaptive"
    ] == [1, 2, 3, None]


def _check_metrics(metrics: dict) -> None:
    assert metrics["episodes"] == len(SEEDS)
    assert 0.0 <= metrics["fwer"] <= 1.0
    lower, upper = metrics["fwer_wilson_99"]
    assert 0.0 <= lower <= metrics["fwer"] <= upper <= 1.0
    assert metrics["mean_discoveries"] >= metrics["fwer"]
    assert 0.0 < metrics["mean_confirmation_samples"] <= 8192.0
    assert metrics["supports_on_restart"] >= 0


def test_controlled_policy_structure(audit: ModuleType, controlled: list) -> None:
    assert [episode.seed for episode in controlled] == list(SEEDS)
    metrics = audit.aggregate(controlled)
    _check_metrics(metrics)
    assert metrics["mean_restart_attempts"] == 0.0
    assert metrics["supports_on_restart"] == 0
    for episode in controlled:
        # The archived loop tests the eight root children first; with no
        # support the frontier empties and the episode stops at exactly
        # 8 * 128 draws.
        assert episode.claims_tested >= 8
        assert episode.confirmation_samples <= 8192
        if episode.supports == 0:
            assert episode.claims_tested == 8
            assert episode.confirmation_samples == 8 * 128


def test_restart_policy_inflates_over_controlled(
    audit: ModuleType, controlled: list, restarted: list
) -> None:
    baseline = audit.aggregate(controlled)
    inflated = audit.aggregate(restarted)
    _check_metrics(inflated)
    assert inflated["fwer"] >= baseline["fwer"]
    assert inflated["mean_confirmation_samples"] > baseline["mean_confirmation_samples"]
    assert inflated["mean_restart_attempts"] > 0.0
    # The first attempt is the archived verification, so any seed the controlled
    # policy supports is also supported under the restart policy.
    for before, after in zip(controlled, restarted, strict=True):
        assert after.seed == before.seed
        if before.supports > 0:
            assert after.supports > 0
        assert after.restart_attempts <= after.claims_tested


def test_carry_forward_control_structure(
    audit: ModuleType, controlled: list, restarted: list
) -> None:
    carried = audit.simulate(
        audit.PolicySpec("e_lond_adaptive", restarts=1, carry_forward=True),
        SEEDS,
        workers=1,
    )
    metrics = audit.aggregate(carried)
    _check_metrics(metrics)
    # The first attempt is the archived verification in every arm, so the
    # control continues exactly the claims the restart arm restarts, and it
    # keeps every support the controlled policy found.
    for before, after, via_restart in zip(controlled, carried, restarted, strict=True):
        assert after.seed == before.seed
        if before.supports > 0:
            assert after.supports > 0
        if before.supports == 0 and via_restart.supports == 0:
            assert after.restart_attempts == via_restart.restart_attempts


def test_simulate_is_worker_count_invariant(
    audit: ModuleType, controlled: list, restarted: list
) -> None:
    # A real pool with uneven chunks, and several cells sharing one pool, must
    # reproduce the serial runs seed for seed.
    chunked = audit.simulate(audit.PolicySpec("e_lond_adaptive"), SEEDS, workers=2, chunk=7)
    assert chunked == controlled
    seen: list[str] = []
    both = audit.simulate_many(
        [
            audit.PolicySpec("e_lond_adaptive", restarts=1),
            audit.PolicySpec("e_lond_adaptive"),
        ],
        SEEDS,
        workers=2,
        chunk=7,
        on_cell_done=lambda spec, episodes, seconds: seen.append(spec.label),
    )
    assert both == [restarted, controlled]
    assert seen == ["e_lond_adaptive+restart(R=1)", "e_lond_adaptive"]


def test_gate_comparison(audit: ModuleType) -> None:
    archived = {
        "fwer": 0.017,
        "mean_discoveries": 0.0172,
        "mean_confirmation_samples": 1040.1382,
    }
    same = audit.compare_gate(archived, dict(archived))
    assert same["matched"] and all(row["matched"] for row in same["fields"].values())
    off = audit.compare_gate(archived, {**archived, "fwer": 0.0172})
    assert not off["matched"] and not off["fields"]["fwer"]["matched"]
    assert off["fields"]["mean_discoveries"]["matched"]


def test_wilson_interval(audit: ModuleType) -> None:
    lower, upper = audit.wilson_interval(0, 100)
    assert lower == 0.0 and 0.0 < upper < 0.1
    lower, upper = audit.wilson_interval(100, 100)
    assert 0.9 < lower < 1.0 and upper == pytest.approx(1.0)
    lower, upper = audit.wilson_interval(85, 5000)
    assert lower < 0.017 < upper


def test_paper_table_matches_frozen_report() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    actual_rows = {
        line.strip()
        for table in TABLES
        for line in table.read_text(encoding="utf-8").splitlines()
    }

    base = {
        cell["policy"]: 100 * cell["reproduced"]["fwer"]
        for cell in report["reproduction_gate"]["cells"]
    }

    def cells(section: str) -> dict[str, float]:
        return {
            cell["restarts"]: 100 * cell["metrics"]["fwer"]
            for cell in report[section]["cells"]
            if cell["base_policy"] == "e_lond_adaptive"
        }

    restart = cells("restart_policy")
    retained = cells("carry_forward_control")

    def procedure_row(label: str, rule: str, value: float, *, bold: bool) -> str:
        if bold:
            label = rf"\textbf{{{label}}}"
            rule = rf"\textbf{{{rule}}}"
            result = rf"\textbf{{${value:.2f}$}}"
        else:
            result = f"${value:.2f}$"
        return f"{label} & {rule} & {result} \\\\"

    def retry_row(label: str, values: tuple[float, ...], *, bold: bool) -> str:
        if bold:
            label = rf"\textbf{{{label}}}"
            results = [rf"\textbf{{${value:.2f}$}}" for value in values]
        else:
            results = [f"${value:.2f}$" for value in values]
        return f"{label} & {' & '.join(results)} \\\\"

    expected_rows = {
        procedure_row(
            "Fixed-sample Hoeffding test at every look",
            "No correction",
            base["naive_peek"],
            bold=False,
        ),
        procedure_row(
            "Per-claim adaptive e-process",
            "No correction",
            base["per_claim_e"],
            bold=False,
        ),
        procedure_row(
            "EvidenceTree: grid e-process",
            r"$\alpha$ spending",
            base["e_fwer_grid"],
            bold=True,
        ),
        procedure_row(
            "EvidenceTree: adaptive e-process",
            r"$\alpha$ spending",
            base["e_fwer_adaptive"],
            bold=True,
        ),
        procedure_row(
            "EvidenceTree: adaptive e-process",
            "e-LOND",
            base["e_lond_adaptive"],
            bold=True,
        ),
        retry_row(
            "Discard evidence; restart from $E=1$ (ablation)",
            (
                base["e_lond_adaptive"],
                restart["1"],
                restart["2"],
                restart["3"],
                restart["budget_limited"],
            ),
            bold=False,
        ),
        retry_row(
            "Retain evidence; continue product (EvidenceTree)",
            (
                base["e_lond_adaptive"],
                retained["1"],
                retained["2"],
                retained["3"],
                retained["budget_limited"],
            ),
            bold=True,
        ),
    }
    assert expected_rows <= actual_rows
