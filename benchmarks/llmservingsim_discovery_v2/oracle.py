"""Trusted execution and reduction of the preregistered v2 oracle bank."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ArtifactLevel,
    ExecutionPlan,
    ExperimentOutput,
    ResolvedWorkload,
)
from carbonforge_minilab_host.servingsim.provider_v2 import (
    PinnedSimulatorExecutor,
    WorkloadSpec,
)
from carbonforge_minilab_host.servingsim.schema import (
    ServingPolicyId,
    WorkloadFactors,
    canonical_json,
)

from .design import validate_private_design
from .protocol import digest_json

ORACLE_CELL_SCHEMA_VERSION = "evidencetree.llmservingsim-oracle-cell.v1"
ORACLE_BANK_SCHEMA_VERSION = "evidencetree.llmservingsim-oracle-bank.v1"
_SHA256_CHARACTERS = frozenset("0123456789abcdef")


class OracleExecutor(Protocol):
    simulator_fingerprint: str

    def execute(
        self, plan: ExecutionPlan, cancel_requested: threading.Event
    ) -> ExperimentOutput: ...


def _write_once(path: Path, value: object) -> None:
    encoded = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise FileExistsError(f"different immutable oracle output exists: {path}")
        return
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def oracle_workloads(design: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    validated = validate_private_design(dict(design))
    result: list[dict[str, Any]] = []
    for position, workload in enumerate(validated["oracle"]["target_schedule"]):
        result.append(
            {
                "cell_index": len(result),
                "mode": "target",
                "target_position": position,
                "factorial_round": None,
                "factorial_cell": None,
                "workload": workload,
            }
        )
    for round_index, round_schedule in enumerate(
        validated["oracle"]["factorial_rounds"]
    ):
        for cell_index, workload in enumerate(round_schedule):
            result.append(
                {
                    "cell_index": len(result),
                    "mode": "factorial",
                    "target_position": None,
                    "factorial_round": round_index,
                    "factorial_cell": cell_index,
                    "workload": workload,
                }
            )
    return tuple(result)


def _plan_sha256(simulator_fingerprint: str, cell: Mapping[str, Any]) -> str:
    raw = cell["workload"]
    key = f"oracle-cell-{cell['cell_index']:03d}-{raw['generator_index']}"
    policies = tuple(ServingPolicyId)
    body = {
        "schema_version": "carbonforge.servingsim.instrument.v2",
        "simulator_fingerprint": simulator_fingerprint,
        "private_workload_key": key,
        "policy_ids": [policy.value for policy in policies],
        "artifact_level": ArtifactLevel.SUMMARY.value,
    }
    return hashlib.sha256(canonical_json(body).encode()).hexdigest()


def _execution_plan(executor: OracleExecutor, cell: Mapping[str, Any]) -> ExecutionPlan:
    raw = cell["workload"]
    context = WorkloadFactors.from_dict(raw["context"])
    key = f"oracle-cell-{cell['cell_index']:03d}-{raw['generator_index']}"
    workload = ResolvedWorkload(key, context, None)
    policies = tuple(ServingPolicyId)
    return ExecutionPlan(
        _plan_sha256(executor.simulator_fingerprint, cell),
        executor.simulator_fingerprint,
        workload,
        policies,
        ArtifactLevel.SUMMARY,
    )


def build_oracle_cell_record(
    *,
    design: Mapping[str, Any],
    cell_index: int,
    executor: OracleExecutor,
) -> dict[str, Any]:
    """Run all four policies on one committed oracle workload."""

    validated = validate_private_design(dict(design))
    cells = oracle_workloads(validated)
    if isinstance(cell_index, bool) or not isinstance(cell_index, int) or not (
        0 <= cell_index < len(cells)
    ):
        raise ValueError("oracle cell index is outside the committed schedule")
    cell = cells[cell_index]
    plan = _execution_plan(executor, cell)
    output = executor.execute(plan, threading.Event()).validated_for(plan)
    record: dict[str, Any] = {
        "schema_version": ORACLE_CELL_SCHEMA_VERSION,
        "private_design_sha256": validated["design_sha256"],
        "oracle_schedule_commitment": validated["commitments"][
            "oracle_schedule_commitment"
        ],
        "cell": cell,
        "simulator_fingerprint": executor.simulator_fingerprint,
        "plan_sha256": plan.plan_sha256,
        "policy_runs": [run.to_cache_dict() for run in output.policy_runs],
    }
    record["record_sha256"] = digest_json(record)
    return validate_oracle_cell(record, validated)


def validate_oracle_cell(
    raw: object, design: Mapping[str, Any]
) -> dict[str, Any]:
    validated = validate_private_design(dict(design))
    required = {
        "schema_version",
        "private_design_sha256",
        "oracle_schedule_commitment",
        "cell",
        "simulator_fingerprint",
        "plan_sha256",
        "policy_runs",
        "record_sha256",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("oracle cell record has an invalid shape")
    record = json.loads(canonical_json(raw))
    supplied = record.pop("record_sha256")
    if supplied != digest_json(record):
        raise ValueError("oracle cell record digest mismatch")
    if record["schema_version"] != ORACLE_CELL_SCHEMA_VERSION:
        raise ValueError("oracle cell schema is unsupported")
    if record["private_design_sha256"] != validated["design_sha256"] or record[
        "oracle_schedule_commitment"
    ] != validated["commitments"]["oracle_schedule_commitment"]:
        raise ValueError("oracle cell belongs to another private design")
    cell = record["cell"]
    if not isinstance(cell, dict) or set(cell) != {
        "cell_index",
        "mode",
        "target_position",
        "factorial_round",
        "factorial_cell",
        "workload",
    }:
        raise ValueError("oracle cell descriptor has an invalid shape")
    cells = oracle_workloads(validated)
    index = cell["cell_index"]
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(cells):
        raise ValueError("oracle cell descriptor has an invalid index")
    if cell != cells[index]:
        raise ValueError("oracle cell descriptor differs from the committed schedule")
    if not isinstance(record["policy_runs"], list) or len(record["policy_runs"]) != 4:
        raise ValueError("oracle cell must contain all four policy runs")
    from carbonforge_minilab_host.servingsim.instrument_v2 import PolicyRunOutput

    runs = [PolicyRunOutput.from_dict(item) for item in record["policy_runs"]]
    if tuple(run.policy_id for run in runs) != tuple(ServingPolicyId):
        raise ValueError("oracle cell policy order differs from the fixed grid")
    fingerprint = record["simulator_fingerprint"]
    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(item not in _SHA256_CHARACTERS for item in fingerprint)
    ):
        raise ValueError("oracle cell simulator fingerprint is invalid")
    if record["plan_sha256"] != _plan_sha256(fingerprint, cell):
        raise ValueError("oracle cell plan digest differs from the committed execution")
    record["record_sha256"] = supplied
    return record


def run_oracle_cell(
    *,
    private_design_path: str | Path,
    cell_index: int,
    run_root: str | Path,
    runtime_root: str | Path,
    output: str | Path,
    engine: str = "singularity",
) -> dict[str, Any]:
    design = validate_private_design(
        json.loads(Path(private_design_path).resolve().read_text(encoding="utf-8"))
    )
    cells = oracle_workloads(design)
    if isinstance(cell_index, bool) or not isinstance(cell_index, int) or not (
        0 <= cell_index < len(cells)
    ):
        raise ValueError("oracle cell index is outside the committed schedule")
    root = Path(run_root).resolve()
    anchor_value = os.environ.get("SLURM_TMPDIR") or os.environ.get("RUN_ROOT")
    if not anchor_value:
        raise RuntimeError("SLURM_TMPDIR or RUN_ROOT must authorize oracle scratch")
    anchor = Path(anchor_value).resolve()
    if root == anchor or not root.is_relative_to(anchor):
        raise ValueError("oracle run_root must be a child of configured scratch")
    runtime = Path(runtime_root).resolve()
    destination = Path(output).resolve()
    if not runtime.is_relative_to(root) or not destination.is_relative_to(root):
        raise ValueError("oracle runtime and output must remain below run_root")
    root.mkdir(parents=True, exist_ok=True)
    cell = cells[cell_index]
    raw = cell["workload"]
    context = WorkloadFactors.from_dict(raw["context"])
    key = f"oracle-cell-{cell_index:03d}-{raw['generator_index']}"
    catalog = {
        key: WorkloadSpec(
            key, raw["generator_index"], raw["realization"], context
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
    record = build_oracle_cell_record(
        design=design, cell_index=cell_index, executor=executor
    )
    _write_once(destination, record)
    return record


def reduce_oracle_cells(
    *,
    private_design_path: str | Path,
    cell_paths: Sequence[str | Path],
    output: str | Path,
) -> dict[str, Any]:
    design = validate_private_design(
        json.loads(Path(private_design_path).resolve().read_text(encoding="utf-8"))
    )
    expected = oracle_workloads(design)
    records = [
        validate_oracle_cell(
            json.loads(Path(path).resolve().read_text(encoding="utf-8")), design
        )
        for path in cell_paths
    ]
    by_index = {record["cell"]["cell_index"]: record for record in records}
    if len(by_index) != len(records) or set(by_index) != set(range(len(expected))):
        raise ValueError("oracle reduction requires every committed cell exactly once")
    bank: dict[str, Any] = {
        "schema_version": ORACLE_BANK_SCHEMA_VERSION,
        "private_design_sha256": design["design_sha256"],
        "oracle_schedule_commitment": design["commitments"][
            "oracle_schedule_commitment"
        ],
        "cell_count": len(expected),
        "cells": [by_index[index] for index in range(len(expected))],
    }
    bank["bank_sha256"] = digest_json(bank)
    _write_once(Path(output).resolve(), bank)
    return bank


def validate_oracle_bank(raw: object, design: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version",
        "private_design_sha256",
        "oracle_schedule_commitment",
        "cell_count",
        "cells",
        "bank_sha256",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError("oracle bank has an invalid shape")
    record = json.loads(canonical_json(raw))
    supplied = record.pop("bank_sha256")
    if supplied != digest_json(record):
        raise ValueError("oracle bank digest mismatch")
    if record["schema_version"] != ORACLE_BANK_SCHEMA_VERSION:
        raise ValueError("oracle bank schema is unsupported")
    validated_design = validate_private_design(dict(design))
    cells = record["cells"]
    if not isinstance(cells, list) or record["cell_count"] != len(cells):
        raise ValueError("oracle bank cell count is invalid")
    validated_cells = [validate_oracle_cell(item, validated_design) for item in cells]
    if [item["cell"]["cell_index"] for item in validated_cells] != list(
        range(len(oracle_workloads(validated_design)))
    ):
        raise ValueError("oracle bank cells are incomplete or out of order")
    if record["private_design_sha256"] != validated_design["design_sha256"] or record[
        "oracle_schedule_commitment"
    ] != validated_design["commitments"]["oracle_schedule_commitment"]:
        raise ValueError("oracle bank belongs to another private design")
    record["cells"] = validated_cells
    record["bank_sha256"] = supplied
    return record


__all__ = [
    "ORACLE_BANK_SCHEMA_VERSION",
    "ORACLE_CELL_SCHEMA_VERSION",
    "build_oracle_cell_record",
    "oracle_workloads",
    "reduce_oracle_cells",
    "run_oracle_cell",
    "validate_oracle_bank",
    "validate_oracle_cell",
]
