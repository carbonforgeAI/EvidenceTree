from __future__ import annotations

import copy
import threading
from pathlib import Path

import pytest

from benchmarks.llmservingsim_discovery_v2 import oracle as oracle_module
from benchmarks.llmservingsim_discovery_v2.design import (
    ORACLE_FACTORIAL_ROUNDS,
    ORACLE_TARGET_OBSERVATIONS,
)
from benchmarks.llmservingsim_discovery_v2.oracle import (
    ORACLE_BANK_SCHEMA_VERSION,
    build_oracle_cell_record,
    oracle_workloads,
    reduce_oracle_cells,
    run_oracle_cell,
    validate_oracle_bank,
    validate_oracle_cell,
)
from benchmarks.llmservingsim_discovery_v2.protocol import digest_json
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ExecutionPlan,
    ExperimentOutput,
    PolicyRunOutput,
)
from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    LLMSERVINGSIM_COMMIT,
    LLMSERVINGSIM_TAG,
    PublicRunMeasurements,
    ServingPolicyId,
    canonical_json,
)
from tests.test_llmservingsim_design_v2 import _design


def _measurements(policy: ServingPolicyId) -> PublicRunMeasurements:
    energy = 100.0 + list(ServingPolicyId).index(policy)
    return PublicRunMeasurements(
        total_energy_j=energy * 64,
        simulated_makespan_s=8.0,
        attempted_requests=64,
        completed_requests=64,
        energy_per_completed_request_j=energy,
        p95_latency_ms=100.0,
        p95_ttft_ms=20.0,
        p95_tpot_ms=2.0,
        throughput_requests_per_s=8.0,
    )


class _Executor:
    simulator_fingerprint = "d" * 64

    def __init__(self) -> None:
        self.plans: list[ExecutionPlan] = []

    def execute(
        self, plan: ExecutionPlan, cancel_requested: threading.Event
    ) -> ExperimentOutput:
        assert not cancel_requested.is_set()
        self.plans.append(plan)
        return ExperimentOutput(
            tuple(
                PolicyRunOutput(
                    policy,
                    _measurements(policy),
                    {
                        "llmservingsim_tag": LLMSERVINGSIM_TAG,
                        "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
                        "container_digest": ASTRASIM_CONTAINER_DIGEST,
                        "policy_id": policy.value,
                        "profile_sha256": {"model": "a" * 64},
                    },
                )
                for policy in ServingPolicyId
            )
        )


def _rewrite_digest(record: dict[str, object], field: str) -> None:
    body = {key: value for key, value in record.items() if key != field}
    record[field] = digest_json(body)


def test_oracle_schedule_covers_target_and_factorial_reserves(tmp_path: Path) -> None:
    _, _, design = _design(tmp_path)
    cells = oracle_workloads(design)
    assert len(cells) == ORACLE_TARGET_OBSERVATIONS + ORACLE_FACTORIAL_ROUNDS * 8
    assert [cell["cell_index"] for cell in cells] == list(range(len(cells)))
    assert all(
        cell["mode"] == "target" for cell in cells[:ORACLE_TARGET_OBSERVATIONS]
    )
    assert all(
        cell["mode"] == "factorial" for cell in cells[ORACLE_TARGET_OBSERVATIONS:]
    )
    indices = [cell["workload"]["generator_index"] for cell in cells]
    assert len(indices) == len(set(indices))


def test_oracle_cell_executes_the_fixed_four_policy_plan(tmp_path: Path) -> None:
    _, _, design = _design(tmp_path)
    executor = _Executor()
    record = build_oracle_cell_record(design=design, cell_index=0, executor=executor)
    assert validate_oracle_cell(record, design) == record
    assert len(executor.plans) == 1
    plan = executor.plans[0]
    assert plan.policy_ids == tuple(ServingPolicyId)
    assert plan.workload.private_workload_key.startswith("oracle-cell-000-")
    assert record["simulator_fingerprint"] == executor.simulator_fingerprint


def test_oracle_cell_rejects_rehashed_plan_or_fingerprint_tampering(
    tmp_path: Path,
) -> None:
    _, _, design = _design(tmp_path)
    record = build_oracle_cell_record(
        design=design, cell_index=1, executor=_Executor()
    )
    plan_tampered = copy.deepcopy(record)
    plan_tampered["plan_sha256"] = "0" * 64
    _rewrite_digest(plan_tampered, "record_sha256")
    with pytest.raises(ValueError, match="committed execution"):
        validate_oracle_cell(plan_tampered, design)

    fingerprint_tampered = copy.deepcopy(record)
    fingerprint_tampered["simulator_fingerprint"] = "not-a-digest"
    _rewrite_digest(fingerprint_tampered, "record_sha256")
    with pytest.raises(ValueError, match="fingerprint"):
        validate_oracle_cell(fingerprint_tampered, design)


def test_oracle_reduction_requires_complete_ordered_committed_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    design_path, _, design = _design(tmp_path)
    original_cells = oracle_workloads(design)[:2]
    monkeypatch.setattr(oracle_module, "oracle_workloads", lambda _design: original_cells)
    paths = []
    for index in range(2):
        record = build_oracle_cell_record(
            design=design, cell_index=index, executor=_Executor()
        )
        path = tmp_path / f"cell-{index}.json"
        path.write_text(canonical_json(record) + "\n", encoding="utf-8")
        paths.append(path)
    output = tmp_path / "oracle-bank.json"
    bank = reduce_oracle_cells(
        private_design_path=design_path, cell_paths=reversed(paths), output=output
    )
    assert bank["schema_version"] == ORACLE_BANK_SCHEMA_VERSION
    assert [cell["cell"]["cell_index"] for cell in bank["cells"]] == [0, 1]
    assert validate_oracle_bank(bank, design) == bank

    wrong_schema = copy.deepcopy(bank)
    wrong_schema["schema_version"] = "unsupported"
    _rewrite_digest(wrong_schema, "bank_sha256")
    with pytest.raises(ValueError, match="schema"):
        validate_oracle_bank(wrong_schema, design)

    with pytest.raises(ValueError, match="every committed cell"):
        reduce_oracle_cells(
            private_design_path=design_path,
            cell_paths=paths[:1],
            output=tmp_path / "incomplete.json",
        )


def test_run_oracle_cell_rejects_boolean_index_before_execution(tmp_path: Path) -> None:
    design_path, _, _ = _design(tmp_path)
    with pytest.raises(ValueError, match="index"):
        run_oracle_cell(
            private_design_path=design_path,
            cell_index=True,
            run_root=tmp_path / "oracle-run",
            runtime_root=tmp_path / "oracle-run" / "runtime",
            output=tmp_path / "oracle-run" / "cell.json",
        )
