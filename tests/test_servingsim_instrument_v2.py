from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ArtifactLevel,
    ExperimentMode,
    ExperimentOutput,
    ExperimentRequest,
    ExperimentState,
    FileContentAddressedCache,
    PolicyRunOutput,
    ResolvedWorkload,
    ServingSimInstrumentMCP,
    ServingSimInstrumentService,
)
from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    LLMSERVINGSIM_COMMIT,
    LLMSERVINGSIM_TAG,
    ArrivalPattern,
    PrefixReuse,
    PublicRunMeasurements,
    RequestMix,
    ServingPolicyId,
    WorkloadFactors,
)

CONTEXT = WorkloadFactors(
    PrefixReuse.HIGH,
    ArrivalPattern.BURSTY,
    RequestMix.PREFILL_HEAVY,
)
POLICIES = (
    ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE,
    ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE,
)


def _run(policy_id: ServingPolicyId, *, per_request: bool = False) -> PolicyRunOutput:
    return PolicyRunOutput(
        policy_id,
        PublicRunMeasurements(
            64.0,
            8.0,
            64,
            64,
            1.0,
            10.0,
            2.0,
            0.5,
            8.0,
        ),
        {
            "llmservingsim_tag": LLMSERVINGSIM_TAG,
            "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
            "container_digest": ASTRASIM_CONTAINER_DIGEST,
            "policy_id": policy_id.value,
            "profile_sha256": {"model": "a" * 64},
        },
        (
            {
                "request_id": "request-1",
                "completed": True,
                "input_tokens": 10,
                "output_tokens": 5,
                "latency_ms": 10.0,
                "ttft_ms": 2.0,
                "tpot_ms": 0.5,
            },
        )
        if per_request
        else (),
    )


class _Executor:
    def __init__(self, gate: threading.Event | None = None):
        self.calls = 0
        self.gate = gate

    def execute(self, plan: object, cancel_requested: threading.Event) -> ExperimentOutput:
        self.calls += 1
        if self.gate is not None:
            while not self.gate.wait(0.005):
                if cancel_requested.is_set():
                    return ExperimentOutput(tuple(_run(item) for item in plan.policy_ids))  # type: ignore[attr-defined]
        return ExperimentOutput(
            tuple(
                _run(item, per_request=plan.artifact_level is ArtifactLevel.PER_REQUEST)  # type: ignore[attr-defined]
                for item in plan.policy_ids  # type: ignore[attr-defined]
            )
        )


def _resolver(request: ExperimentRequest, target_index: int) -> ResolvedWorkload:
    if request.mode is ExperimentMode.CONTROLLED:
        assert request.context is not None
        return ResolvedWorkload("controlled-secret-realization-7", request.context, None)
    return ResolvedWorkload(
        f"target-secret-{target_index}",
        CONTEXT,
        f"target-{target_index:04d}",
    )


def _request(
    request_id: str = "request-1",
    *,
    mode: ExperimentMode = ExperimentMode.CONTROLLED,
    artifact_level: ArtifactLevel = ArtifactLevel.SUMMARY,
    dependencies: tuple[str, ...] = (),
) -> ExperimentRequest:
    return ExperimentRequest(
        request_id,
        mode,
        POLICIES,
        CONTEXT if mode is ExperimentMode.CONTROLLED else None,
        artifact_level,
        dependencies,
        "Compare matched policies after inspecting the prior result.",
    )


def _service(
    tmp_path: Path,
    executor: _Executor,
    *,
    experiment_quota: int = 8,
    policy_run_quota: int = 16,
) -> ServingSimInstrumentService:
    return ServingSimInstrumentService(
        episode_id="smoke-00",
        simulator_fingerprint="pinned-test-simulator",
        executor=executor,
        workload_resolver=_resolver,
        cache=FileContentAddressedCache(tmp_path / "scratch-cache"),
        workspace_root=tmp_path / "workspace",
        reference_rows=({"context": "historical", "energy_j": 1.0},),
        experiment_quota=experiment_quota,
        policy_run_quota=policy_run_quota,
    )


def _wait(service: ServingSimInstrumentService, experiment_id: str) -> dict[str, object]:
    for _ in range(500):
        status = service.get_experiment_status(experiment_id)
        if status["state"] in {
            ExperimentState.SUCCEEDED.value,
            ExperimentState.FAILED.value,
            ExperimentState.CANCELLED.value,
        }:
            return status
        time.sleep(0.002)
    raise AssertionError("experiment did not reach a terminal state")


def test_async_lifecycle_idempotency_cache_and_quota(tmp_path: Path) -> None:
    first_executor = _Executor()
    with _service(tmp_path, first_executor) as service:
        accepted = service.start_experiment(_request())
        repeated = service.start_experiment(_request())
        assert repeated["experiment_id"] == accepted["experiment_id"]
        assert service.lab_status()["quotas"] == {
            "experiments": {"total": 8, "used": 1, "remaining": 7},
            "policy_runs": {"total": 16, "used": 2, "remaining": 14},
        }
        final = _wait(service, str(accepted["experiment_id"]))
        assert final["state"] == "succeeded"
        result = service.get_experiment_result(str(accepted["experiment_id"]))
        assert result["source"] == "executed"
        assert result["per_request_available"] is False
        assert len(str(result["result_sha256"])) == 64
        stable_digest = result["result_sha256"]
        second = service.start_experiment(
            _request("request-2", mode=ExperimentMode.TARGET)
        )
        _wait(service, str(second["experiment_id"]))
        assert (
            service.get_experiment_result(str(accepted["experiment_id"]))[
                "result_sha256"
            ]
            == stable_digest
        )
        assert first_executor.calls == 2

    # A fresh episode with the same exact plan may use the provider cache, but
    # acceptance still consumes the same scientific budget.
    second_executor = _Executor()
    with _service(tmp_path, second_executor) as service:
        accepted = service.start_experiment(_request("different-request-id"))
        _wait(service, str(accepted["experiment_id"]))
        result = service.get_experiment_result(str(accepted["experiment_id"]))
        assert result["source"] == "cache"
        assert result["cache_state"] == "hit"
        assert second_executor.calls == 0
        assert result["quota"]["policy_runs"]["used"] == 2  # type: ignore[index]


def test_strict_request_conflicts_dependencies_cancellation_and_redaction(
    tmp_path: Path,
) -> None:
    gate = threading.Event()
    with _service(tmp_path, _Executor(gate)) as service:
        first = service.start_experiment(_request())
        with pytest.raises(Exception, match="different experiment"):
            service.start_experiment(_request(artifact_level=ArtifactLevel.PER_REQUEST))
        with pytest.raises(Exception, match="not a succeeded experiment"):
            service.start_experiment(
                _request("dependent", dependencies=("experiment-0001",))
            )
        cancelled = service.cancel_experiment(str(first["experiment_id"]))
        assert cancelled["state"] in {"cancelling", "cancelled"}
        assert _wait(service, str(first["experiment_id"]))["state"] == "cancelled"
        gate.set()
        visible = json.dumps(service.list_experiments(), sort_keys=True)
        assert "controlled-secret-realization-7" not in visible


def test_dataset_exports_are_write_once_and_confined(tmp_path: Path) -> None:
    with _service(tmp_path, _Executor()) as service:
        accepted = service.start_experiment(
            _request(artifact_level=ArtifactLevel.PER_REQUEST)
        )
        _wait(service, str(accepted["experiment_id"]))
        reference = service.export_reference_dataset("data/reference.jsonl")
        episode = service.export_exploratory_dataset("data/episode.jsonl")
        assert reference["row_count"] == 1
        assert reference["confirmation_evidence"] is False
        assert episode["row_count"] == 4  # 2 summaries + 2 request rows
        assert (tmp_path / "workspace/data/reference.jsonl").is_file()
        assert service.export_reference_dataset("data/reference.jsonl") == reference
        for path in ("../escape.jsonl", "/tmp/escape.jsonl", ".hidden/out.jsonl"):
            with pytest.raises(ValueError):
                service.export_reference_dataset(path)


def test_mcp_facade_returns_structured_errors_and_strict_schema(tmp_path: Path) -> None:
    with _service(
        tmp_path,
        _Executor(),
        experiment_quota=1,
        policy_run_quota=2,
    ) as service:
        mcp = ServingSimInstrumentMCP(service)
        status = mcp.get_lab_status()
        assert status["ok"] is True
        assert status["isolation"]["confirmation_namespace_exposed"] is False  # type: ignore[index]
        raw = _request().to_dict()
        rejected = mcp.start_experiment({**raw, "private_workload_key": "steal"})
        assert rejected["ok"] is False
        assert rejected["error"]["type"] == "ValueError"  # type: ignore[index]
        accepted = mcp.start_experiment(raw)
        assert accepted["ok"] is True
        retry = mcp.start_experiment(raw)
        assert retry["experiment_id"] == accepted["experiment_id"]
        exhausted = mcp.start_experiment(
            {**_request("request-2").to_dict(), "request_id": "request-2"}
        )
        assert exhausted["ok"] is False
        assert exhausted["error"]["type"] == "QuotaExceeded"  # type: ignore[index]


def test_output_rejects_internal_or_malformed_fields() -> None:
    good = _run(POLICIES[0]).to_cache_dict()
    bad_provenance = dict(good["provenance"])  # type: ignore[arg-type]
    bad_provenance["trace_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="forbidden"):
        PolicyRunOutput.from_dict({**good, "provenance": bad_provenance})
    with pytest.raises(ValueError, match="fields must be exactly"):
        ExperimentRequest.from_dict({**_request().to_dict(), "seed": 7})
