from __future__ import annotations

import asyncio
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.llmservingsim_discovery.infra.pins import load_pins
from benchmarks.llmservingsim_discovery.infra.workload import Cell
from benchmarks.llmservingsim_mcp_pilot import (
    PILOT_RESULT_VERSION,
    PILOT_STATUS_VERSION,
    PilotRuntime,
    ServingSimPilot,
    build_mcp_server,
    require_scratch_root,
    verify_trace,
)


def _runtime(root: Path) -> PilotRuntime:
    runtime = root / "runtime"
    runtime.mkdir()
    image = runtime / "llmservingsim.sif"
    image.write_bytes(b"test-image")
    source = runtime / "source"
    source.mkdir()
    python_deps = runtime / "python"
    python_deps.mkdir()
    return PilotRuntime(image, source, python_deps)


class _FakeSimulator:
    def __init__(self) -> None:
        self.cells: list[Cell] = []
        self.policy_calls: list[str] = []

    def write_workload(self, path: Path, cell: Cell) -> dict[str, Any]:
        self.cells.append(cell)
        path.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for request_id in range(64):
            records.append(
                {
                    "arrival_time_ns": request_id * 10,
                    "input_tok_ids": [request_id * 10, request_id * 10 + 1],
                    "input_toks": 2,
                    "output_tok_ids": [1000 + request_id * 10, 1001 + request_id * 10],
                    "output_toks": 2,
                }
            )
        path.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8",
        )
        return {
            "request_count": 64,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def run_policy(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["isolate_home"] is True
        policy = kwargs["policy"]
        assert isinstance(policy, dict)
        policy_id = policy["id"]
        self.policy_calls.append(policy_id)
        energy = 6400.0 if "cache_off" in policy_id else 5760.0
        policy_dir = kwargs["work"] / policy_id
        policy_dir.mkdir()
        requests = policy_dir / "requests.csv"
        with requests.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                (
                    "instance id",
                    "request id",
                    "model",
                    "input",
                    "output",
                    "arrival",
                    "end_time",
                    "latency",
                    "queuing_delay",
                    "TTFT",
                    "TPOT",
                    "ITL",
                )
            )
            for request_id in reversed(range(64)):
                arrival = request_id * 10
                writer.writerow(
                    (
                        0,
                        request_id,
                        "test/model",
                        2,
                        2,
                        arrival,
                        arrival + 100,
                        100,
                        5,
                        20,
                        80,
                        json.dumps([80]),
                    )
                )
        power = policy_dir / "power.json"
        power.write_text(
            json.dumps(
                {
                    "schema_version": "evidencetree.llmservingsim-exact-energy.v1",
                    "source": "PowerModel.get_final_energy",
                    "energy_j": energy,
                    "end_time_ns": 1000,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        stdout = policy_dir / "stdout.log"
        stderr = policy_dir / "stderr.log"
        stdout.write_bytes(b"test stdout\n")
        stderr.write_bytes(b"")
        pins = load_pins()
        return {
            "schema_version": "evidencetree.llmservingsim-policy-result.v1",
            "policy": policy,
            "simulator": {
                "tag": pins["llmservingsim"]["tag"],
                "commit": pins["llmservingsim"]["commit"],
                "container_manifest_digest": pins["container"]["manifest_digest"],
            },
            "workload_sha256": kwargs["workload_sha256"],
            "command": ["private", "simulator", "command"],
            "metrics": {
                "completed_requests": 64,
                "total_energy_j": energy,
                "energy_per_request_j": energy / 64,
                "simulated_makespan_s": 8.0,
                "throughput_requests_per_s": 8.0,
                "p95_latency_ms": 100.0,
                "p95_ttft_ms": 20.0,
                "p95_tpot_ms": 2.0,
            },
            "artifacts": {
                "requests.csv": hashlib.sha256(requests.read_bytes()).hexdigest(),
                "power.json": hashlib.sha256(power.read_bytes()).hexdigest(),
                "stdout.log": hashlib.sha256(stdout.read_bytes()).hexdigest(),
                "stderr.log": hashlib.sha256(stderr.read_bytes()).hexdigest(),
            },
        }


def _pilot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ServingSimPilot, _FakeSimulator]:
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    fake = _FakeSimulator()
    pilot = ServingSimPilot(
        run_root=tmp_path / "pilot",
        runtime=_runtime(tmp_path),
        trace_path=tmp_path / "pilot" / "audit" / "trace.jsonl",
        run_policy_fn=fake.run_policy,
        write_workload_fn=fake.write_workload,
        verify_runtime=False,
    )
    return pilot, fake


def test_synchronous_matched_run_returns_native_artifacts_summaries_and_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot, fake = _pilot(tmp_path, monkeypatch)
    status = pilot.lab_status()
    assert status["schema_version"] == PILOT_STATUS_VERSION
    assert status["execution"] == "synchronous_matched_workload"
    assert len(status["policies"]) == 4
    assert status["raw_artifacts"]["native_bytes"] is True
    assert status["raw_artifacts"]["requests_csv"]["time_unit"] == "nanoseconds"

    result = pilot.run_experiment(
        prefix_reuse="high",
        arrival_pattern="bursty",
        request_mix="decode_heavy",
        realization=2,
        policy_ids=[
            "cache_off_batch_conservative",
            "cache_on_batch_conservative",
        ],
    )
    assert result["schema_version"] == PILOT_RESULT_VERSION
    assert set(result) == {
        "schema_version",
        "request_digest",
        "result_digest",
        "elapsed_seconds",
        "raw_workload",
        "measurements",
        "provenance",
    }
    assert [item["policy_id"] for item in result["measurements"]] == [
        "cache_off_batch_conservative",
        "cache_on_batch_conservative",
    ]
    assert all(
        item["summary"]["attempted_requests"] == 64
        for item in result["measurements"]
    )
    assert result["raw_workload"]["kind"] == "workload_jsonl"
    assert result["raw_workload"]["records"] == 64
    assert Path(result["raw_workload"]["path"]).read_bytes() == next(
        (tmp_path / "pilot/work").glob("*/workload.jsonl")
    ).read_bytes()
    for item in result["measurements"]:
        requests = item["raw_artifacts"]["requests"]
        aggregate_energy = item["raw_artifacts"]["aggregate_energy"]
        assert requests["kind"] == "requests_csv"
        assert requests["records"] == 64
        assert aggregate_energy["kind"] == "exact_energy_json"
        assert aggregate_energy["records"] == 1
        assert Path(requests["path"]).is_relative_to(tmp_path / "pilot/public")
    encoded = json.dumps(result, sort_keys=True)
    assert str(tmp_path / "pilot/public") in encoded
    assert "command" not in encoded
    assert "stdout.log" not in encoded
    assert "stderr.log" not in encoded
    assert fake.policy_calls == [
        "cache_off_batch_conservative",
        "cache_on_batch_conservative",
    ]
    assert fake.cells == [Cell(30, "high", "bursty", "decode_heavy", 2)]


def test_exact_retry_uses_scratch_cache_and_trace_remains_canonical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot, fake = _pilot(tmp_path, monkeypatch)
    arguments = {
        "prefix_reuse": "none",
        "arrival_pattern": "sparse",
        "request_mix": "prefill_heavy",
        "realization": 1,
        "policy_ids": ["cache_on_batch_aggressive"],
    }
    first = pilot.run_experiment(**arguments)  # type: ignore[arg-type]
    second = pilot.run_experiment(**arguments)  # type: ignore[arg-type]
    assert second == first
    assert fake.policy_calls == ["cache_on_batch_aggressive"]
    assert len(fake.cells) == 1
    assert list((tmp_path / "pilot/cache").glob("*.json"))
    records = verify_trace(tmp_path / "pilot/audit/trace.jsonl")
    assert [item["method"] for item in records] == [
        "run_experiment",
        "run_experiment",
    ]
    assert records[1]["previous_sha256"] == records[0]["record_sha256"]


def test_cached_result_rejects_a_tampered_public_native_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot, _ = _pilot(tmp_path, monkeypatch)
    arguments = {
        "prefix_reuse": "none",
        "arrival_pattern": "bursty",
        "request_mix": "decode_heavy",
        "realization": 0,
        "policy_ids": ["cache_off_batch_aggressive"],
    }
    result = pilot.run_experiment(**arguments)  # type: ignore[arg-type]
    artifact = Path(result["measurements"][0]["raw_artifacts"]["requests"]["path"])
    artifact.chmod(0o600)
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="descriptor|artifact|CSV"):
        pilot.run_experiment(**arguments)  # type: ignore[arg-type]


def test_invalid_request_fails_before_workload_or_policy_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot, fake = _pilot(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="realization"):
        pilot.run_experiment(
            prefix_reuse="none",
            arrival_pattern="sparse",
            request_mix="prefill_heavy",
            realization=4,
            policy_ids=["cache_off_batch_conservative"],
        )
    with pytest.raises(ValueError, match="duplicates"):
        pilot.run_experiment(
            prefix_reuse="none",
            arrival_pattern="sparse",
            request_mix="prefill_heavy",
            realization=0,
            policy_ids=[
                "cache_off_batch_conservative",
                "cache_off_batch_conservative",
            ],
        )
    assert fake.cells == []
    assert fake.policy_calls == []


def test_session_budgets_hard_cap_model_driven_simulator_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    fake = _FakeSimulator()
    pilot = ServingSimPilot(
        run_root=tmp_path / "pilot",
        runtime=_runtime(tmp_path),
        trace_path=tmp_path / "pilot/trace.jsonl",
        run_policy_fn=fake.run_policy,
        write_workload_fn=fake.write_workload,
        verify_runtime=False,
        max_experiments=3,
        max_policy_evaluations=2,
    )
    status = pilot.lab_status()["session_budget"]
    assert status == {
        "max_experiments": 3,
        "experiments_started": 0,
        "experiments_remaining": 3,
        "max_policy_evaluations": 2,
        "policy_evaluations_started": 0,
        "policy_evaluations_remaining": 2,
    }
    arguments = {
        "prefix_reuse": "high",
        "arrival_pattern": "bursty",
        "request_mix": "decode_heavy",
        "realization": 0,
        "policy_ids": [
            "cache_off_batch_conservative",
            "cache_on_batch_conservative",
        ],
    }
    first = pilot.run_experiment(**arguments)  # type: ignore[arg-type]
    assert pilot.run_experiment(**arguments) == first  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="policy-evaluation budget"):
        pilot.run_experiment(
            prefix_reuse="none",
            arrival_pattern="sparse",
            request_mix="prefill_heavy",
            realization=1,
            policy_ids=["cache_off_batch_conservative"],
        )
    with pytest.raises(RuntimeError, match="experiment budget"):
        pilot.run_experiment(**arguments)  # type: ignore[arg-type]
    assert len(fake.policy_calls) == 2


def test_all_mutable_paths_require_explicit_non_home_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RUN_ROOT", raising=False)
    monkeypatch.delenv("SLURM_TMPDIR", raising=False)
    with pytest.raises(RuntimeError, match="SLURM_TMPDIR or RUN_ROOT"):
        require_scratch_root(tmp_path / "pilot")
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    assert require_scratch_root(tmp_path / "pilot") == (tmp_path / "pilot").resolve()
    with pytest.raises(ValueError, match="HOME"):
        require_scratch_root(Path.home() / "pilot")
    with pytest.raises(ValueError, match="outside"):
        require_scratch_root(Path("/private/var/llmservingsim-pilot"))


def test_fastmcp_surface_has_exactly_two_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mcp.server.fastmcp")
    pilot, _ = _pilot(tmp_path, monkeypatch)
    tools = {item.name: item for item in asyncio.run(build_mcp_server(pilot).list_tools())}
    assert set(tools) == {"lab_status", "run_experiment"}
    schema = tools["run_experiment"].inputSchema
    assert set(schema["required"]) == {
        "prefix_reuse",
        "arrival_pattern",
        "request_mix",
        "realization",
        "policy_ids",
    }


def test_trace_rejects_noncanonical_or_tampered_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot, _ = _pilot(tmp_path, monkeypatch)
    pilot.lab_status()
    path = tmp_path / "pilot/audit/trace.jsonl"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["result"]["requests_per_workload"] = 63
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="canonical|digest"):
        verify_trace(path)
