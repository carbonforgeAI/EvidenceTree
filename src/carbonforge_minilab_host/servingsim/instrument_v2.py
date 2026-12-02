"""Asynchronous, capability-safe LLMServingSim exploratory instrument.

Version 1 deliberately exposes a frozen response bank.  This module is a
separate Version 2 instrument boundary: a provider-owned executor may satisfy
an exact experiment from a content-addressed cache or run the pinned simulator.
Only sanitized, schema-checked records cross the investigator boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Protocol

from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    LLMSERVINGSIM_COMMIT,
    LLMSERVINGSIM_TAG,
    PublicRunMeasurements,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
    canonical_policies,
)

INSTRUMENT_SCHEMA_VERSION = "carbonforge.servingsim.instrument.v2"
CACHE_SCHEMA_VERSION = "carbonforge.servingsim.instrument-cache.v1"
DATASET_SCHEMA_VERSION = "carbonforge.servingsim.exploratory-dataset.v2"
DEFAULT_EXPERIMENT_QUOTA = 8
DEFAULT_POLICY_RUN_QUOTA = 16

_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_PER_REQUEST_FIELDS = frozenset(
    {
        "request_id",
        "completed",
        "input_tokens",
        "output_tokens",
        "latency_ms",
        "ttft_ms",
        "tpot_ms",
    }
)
_PROVENANCE_FIELDS = frozenset(
    {
        "llmservingsim_tag",
        "llmservingsim_commit",
        "container_digest",
        "policy_id",
        "profile_sha256",
    }
)


class InstrumentError(RuntimeError):
    """Base class for errors safe to expose through the MCP facade."""


class RequestConflict(InstrumentError):
    pass


class QuotaExceeded(InstrumentError):
    pass


class UnknownExperiment(InstrumentError):
    pass


class ExperimentNotReady(InstrumentError):
    pass


class InvalidDependency(InstrumentError):
    pass


class ExperimentMode(str, Enum):
    CONTROLLED = "controlled"
    TARGET = "target"


class ArtifactLevel(str, Enum):
    SUMMARY = "summary"
    PER_REQUEST = "per_request"


class ExperimentState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    CANCELLING = "cancelling"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or _ID_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must match {_ID_RE.pattern}")
    return value


def _exact_dict(value: object, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} fields must be exactly {sorted(fields)}")
    return value


def _text(value: object, name: str, *, maximum: int = 2000) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{name} must be non-empty text of at most {maximum} characters")
    return value


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _safe_relative_path(value: object) -> PurePosixPath:
    text = _text(value, "relative_path", maximum=240)
    path = PurePosixPath(text)
    if path.is_absolute() or path.name in {"", ".", ".."} or ".." in path.parts:
        raise ValueError("relative_path must remain inside the analysis workspace")
    if any(part.startswith(".") for part in path.parts):
        raise ValueError("relative_path cannot contain hidden path components")
    return path


def default_scratch_root(*, run_root: str | Path | None = None) -> Path:
    """Choose provider scratch without silently writing caches under HOME."""

    candidate = os.environ.get("SLURM_TMPDIR") or run_root or os.environ.get("RUN_ROOT")
    if candidate is None:
        raise ValueError("configure SLURM_TMPDIR or RUN_ROOT for simulator scratch")
    return Path(candidate).expanduser().resolve()


@dataclass(frozen=True)
class ExperimentRequest:
    request_id: str
    mode: ExperimentMode
    policy_ids: tuple[ServingPolicyId, ...]
    context: WorkloadFactors | None
    artifact_level: ArtifactLevel
    dependency_experiment_ids: tuple[str, ...]
    rationale: str

    def __post_init__(self) -> None:
        _identifier(self.request_id, "request_id")
        if not isinstance(self.mode, ExperimentMode):
            raise ValueError("mode is not in the public vocabulary")
        policies = tuple(self.policy_ids)
        if not 2 <= len(policies) <= 4 or len(set(policies)) != len(policies):
            raise ValueError("policy_ids must contain two to four unique policies")
        canonical = tuple(policy for policy in ServingPolicyId if policy in policies)
        if policies != canonical:
            raise ValueError("policy_ids must use canonical policy order")
        if self.mode is ExperimentMode.CONTROLLED and self.context is None:
            raise ValueError("controlled mode requires a workload context")
        if self.mode is ExperimentMode.TARGET and self.context is not None:
            raise ValueError("target mode cannot select a workload context")
        dependencies = tuple(self.dependency_experiment_ids)
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("dependency_experiment_ids cannot contain duplicates")
        for item in dependencies:
            _identifier(item, "dependency_experiment_id")
        _text(self.rationale, "rationale")
        object.__setattr__(self, "policy_ids", policies)
        object.__setattr__(self, "dependency_experiment_ids", dependencies)

    @classmethod
    def from_dict(cls, raw: object) -> ExperimentRequest:
        data = _exact_dict(
            raw,
            {
                "request_id",
                "mode",
                "policy_ids",
                "context",
                "artifact_level",
                "dependency_experiment_ids",
                "rationale",
            },
            "experiment request",
        )
        if not isinstance(data["policy_ids"], list):
            raise ValueError("policy_ids must be an array")
        if not isinstance(data["dependency_experiment_ids"], list):
            raise ValueError("dependency_experiment_ids must be an array")
        return cls(
            _identifier(data["request_id"], "request_id"),
            ExperimentMode(data["mode"]),
            tuple(ServingPolicyId(item) for item in data["policy_ids"]),
            None
            if data["context"] is None
            else WorkloadFactors.from_dict(data["context"]),
            ArtifactLevel(data["artifact_level"]),
            tuple(data["dependency_experiment_ids"]),
            _text(data["rationale"], "rationale"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "mode": self.mode.value,
            "policy_ids": [item.value for item in self.policy_ids],
            "context": None if self.context is None else self.context.to_dict(),
            "artifact_level": self.artifact_level.value,
            "dependency_experiment_ids": list(self.dependency_experiment_ids),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class ResolvedWorkload:
    """Provider-only resolution of a public request to one matched workload."""

    private_workload_key: str
    public_context: WorkloadFactors
    target_sample_id: str | None

    def __post_init__(self) -> None:
        _text(self.private_workload_key, "private_workload_key", maximum=512)
        if not isinstance(self.public_context, WorkloadFactors):
            raise ValueError("public_context must use WorkloadFactors")
        if self.target_sample_id is not None:
            _identifier(self.target_sample_id, "target_sample_id")


@dataclass(frozen=True)
class ExecutionPlan:
    plan_sha256: str
    simulator_fingerprint: str
    workload: ResolvedWorkload
    policy_ids: tuple[ServingPolicyId, ...]
    artifact_level: ArtifactLevel


@dataclass(frozen=True)
class PolicyRunOutput:
    policy_id: ServingPolicyId
    measurements: PublicRunMeasurements
    provenance: Mapping[str, object]
    per_request: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, ServingPolicyId):
            raise ValueError("policy_id is not in the public vocabulary")
        if not isinstance(self.measurements, PublicRunMeasurements):
            raise ValueError("measurements must use PublicRunMeasurements")
        provenance = dict(self.provenance)
        if set(provenance) != _PROVENANCE_FIELDS:
            raise ValueError("provenance has missing or forbidden fields")
        if provenance["policy_id"] != self.policy_id.value:
            raise ValueError("provenance policy_id disagrees with result")
        if provenance["llmservingsim_tag"] != LLMSERVINGSIM_TAG:
            raise ValueError("provenance changes the pinned simulator tag")
        if provenance["llmservingsim_commit"] != LLMSERVINGSIM_COMMIT:
            raise ValueError("provenance changes the pinned simulator commit")
        if provenance["container_digest"] != ASTRASIM_CONTAINER_DIGEST:
            raise ValueError("provenance changes the pinned container")
        profiles = provenance["profile_sha256"]
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError("profile_sha256 must be a non-empty object")
        if any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or _SHA256_RE.fullmatch(value) is None
            for key, value in profiles.items()
        ):
            raise ValueError("profile_sha256 contains an invalid digest")
        provenance["profile_sha256"] = dict(sorted(profiles.items()))
        rows: list[Mapping[str, object]] = []
        for raw in self.per_request:
            row = dict(raw)
            if set(row) != _PER_REQUEST_FIELDS:
                raise ValueError("per-request row has missing or forbidden fields")
            request_id = _identifier(row["request_id"], "per-request request_id")
            if not isinstance(row["completed"], bool):
                raise ValueError("per-request completed must be a boolean")
            for name in ("input_tokens", "output_tokens"):
                if (
                    isinstance(row[name], bool)
                    or not isinstance(row[name], int)
                    or row[name] < 0
                ):
                    raise ValueError(f"per-request {name} must be a non-negative integer")
            for name in ("latency_ms", "ttft_ms", "tpot_ms"):
                value = row[name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"per-request {name} must be non-negative")
            row["request_id"] = request_id
            rows.append(MappingProxyType(row))
        if len({row["request_id"] for row in rows}) != len(rows):
            raise ValueError("per-request rows contain duplicate request IDs")
        object.__setattr__(self, "provenance", MappingProxyType(provenance))
        object.__setattr__(self, "per_request", tuple(rows))

    def to_dict(self, *, include_per_request: bool = False) -> dict[str, object]:
        result: dict[str, object] = {
            "policy": next(
                item.to_dict()
                for item in canonical_policies()
                if item.policy_id is self.policy_id
            ),
            "measurements": self.measurements.to_dict(),
            "provenance": dict(self.provenance),
        }
        if include_per_request:
            result["per_request"] = [dict(item) for item in self.per_request]
        return result

    @classmethod
    def from_dict(cls, raw: object) -> PolicyRunOutput:
        data = _exact_dict(
            raw, {"policy_id", "measurements", "provenance", "per_request"}, "policy run"
        )
        if not isinstance(data["per_request"], list):
            raise ValueError("per_request must be an array")
        return cls(
            ServingPolicyId(data["policy_id"]),
            PublicRunMeasurements.from_dict(data["measurements"]),
            data["provenance"],
            tuple(data["per_request"]),
        )

    def to_cache_dict(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id.value,
            "measurements": self.measurements.to_dict(),
            "provenance": dict(self.provenance),
            "per_request": [dict(item) for item in self.per_request],
        }


@dataclass(frozen=True)
class ExperimentOutput:
    policy_runs: tuple[PolicyRunOutput, ...]

    def validated_for(self, plan: ExecutionPlan) -> ExperimentOutput:
        runs = tuple(self.policy_runs)
        if tuple(item.policy_id for item in runs) != plan.policy_ids:
            raise ValueError("executor results do not match the requested policies")
        if plan.artifact_level is ArtifactLevel.PER_REQUEST and any(
            not item.per_request for item in runs
        ):
            raise ValueError("executor omitted requested per-request observations")
        return ExperimentOutput(runs)

    def to_cache_bytes(self) -> bytes:
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "policy_runs": [item.to_cache_dict() for item in self.policy_runs],
        }
        return (canonical_json(payload) + "\n").encode()

    @classmethod
    def from_cache_bytes(cls, payload: bytes) -> ExperimentOutput:
        raw = json.loads(payload)
        data = _exact_dict(raw, {"schema_version", "policy_runs"}, "cache record")
        if data["schema_version"] != CACHE_SCHEMA_VERSION:
            raise ValueError("cache record has an unsupported schema")
        if not isinstance(data["policy_runs"], list):
            raise ValueError("cache policy_runs must be an array")
        canonical = (canonical_json(raw) + "\n").encode()
        if payload != canonical:
            raise ValueError("cache record is not canonical JSON")
        return cls(tuple(PolicyRunOutput.from_dict(item) for item in data["policy_runs"]))


class ExperimentExecutor(Protocol):
    def execute(
        self, plan: ExecutionPlan, cancel_requested: threading.Event
    ) -> ExperimentOutput: ...


class ContentAddressedCache(Protocol):
    def get(self, digest: str) -> bytes | None: ...

    def put(self, digest: str, payload: bytes) -> None: ...


class FileContentAddressedCache:
    """Write-once cache intended for ``$SLURM_TMPDIR`` or configured scratch."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir() or self.root.is_symlink():
            raise ValueError("cache root must be a real directory")

    def _path(self, digest: str) -> Path:
        if _SHA256_RE.fullmatch(digest) is None:
            raise ValueError("cache key must be a SHA-256 digest")
        return self.root / digest[:2] / f"{digest}.json"

    def get(self, digest: str) -> bytes | None:
        path = self._path(digest)
        if not path.exists():
            return None
        if path.is_symlink() or not path.is_file():
            raise ValueError("cache entry is not a regular file")
        return path.read_bytes()

    def put(self, digest: str, payload: bytes) -> None:
        path = self._path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError("content-addressed cache collision")
            return
        temporary = path.parent / f".{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with temporary.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise ValueError("content-addressed cache collision") from None
        finally:
            temporary.unlink(missing_ok=True)


@dataclass
class _ExperimentRecord:
    experiment_id: str
    request: ExperimentRequest
    request_json: str
    plan: ExecutionPlan
    state: ExperimentState
    cache_state: str
    cancel_requested: threading.Event
    future: Future[None] | None = None
    output: ExperimentOutput | None = None
    source: str | None = None
    error: dict[str, str] | None = None


class ServingSimInstrumentService:
    """Provider-owned async experiment queue with strict quotas and idempotency."""

    def __init__(
        self,
        *,
        episode_id: str,
        simulator_fingerprint: str,
        executor: ExperimentExecutor,
        workload_resolver: Callable[[ExperimentRequest, int], ResolvedWorkload],
        cache: ContentAddressedCache,
        workspace_root: str | Path,
        reference_rows: Sequence[Mapping[str, object]] = (),
        experiment_quota: int = DEFAULT_EXPERIMENT_QUOTA,
        policy_run_quota: int = DEFAULT_POLICY_RUN_QUOTA,
    ):
        self.episode_id = _identifier(episode_id, "episode_id")
        self.simulator_fingerprint = _text(
            simulator_fingerprint, "simulator_fingerprint", maximum=512
        )
        if (
            isinstance(experiment_quota, bool)
            or not isinstance(experiment_quota, int)
            or experiment_quota < 1
        ):
            raise ValueError("experiment_quota must be a positive integer")
        if (
            isinstance(policy_run_quota, bool)
            or not isinstance(policy_run_quota, int)
            or policy_run_quota < 2
        ):
            raise ValueError("policy_run_quota must be an integer of at least two")
        self.executor = executor
        self.workload_resolver = workload_resolver
        self.cache = cache
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        if self.workspace_root.is_symlink() or not self.workspace_root.is_dir():
            raise ValueError("workspace_root must be a real directory")
        self.reference_rows = tuple(MappingProxyType(dict(row)) for row in reference_rows)
        self.experiment_quota = experiment_quota
        self.policy_run_quota = policy_run_quota
        self._experiments_used = 0
        self._policy_runs_used = 0
        self._target_draws = 0
        self._sequence = 0
        self._records: list[_ExperimentRecord] = []
        self._by_id: dict[str, _ExperimentRecord] = {}
        self._by_request: dict[str, _ExperimentRecord] = {}
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="servingsim-v2")

    def close(self, *, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)

    def __enter__(self) -> ServingSimInstrumentService:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def lab_status(self) -> dict[str, object]:
        with self._lock:
            return {
                "schema_version": INSTRUMENT_SCHEMA_VERSION,
                "episode_id": self.episode_id,
                "simulator_fingerprint": self.simulator_fingerprint,
                "quotas": self._quota_dict(),
                "experiment_modes": [item.value for item in ExperimentMode],
                "artifact_levels": [item.value for item in ArtifactLevel],
                "policies": [item.to_dict() for item in canonical_policies()],
                "controlled_factor_grid": [
                    item.to_dict() for item in canonical_factor_grid()
                ],
                "reference_dataset": {
                    "available": bool(self.reference_rows),
                    "rows": len(self.reference_rows),
                    "historical_only": True,
                    "confirmation_evidence": False,
                },
                "isolation": {
                    "simulator_internals_hidden": True,
                    "provider_selects_realizations": True,
                    "confirmation_namespace_exposed": False,
                },
            }

    def _quota_dict(self) -> dict[str, dict[str, int]]:
        return {
            "experiments": {
                "total": self.experiment_quota,
                "used": self._experiments_used,
                "remaining": self.experiment_quota - self._experiments_used,
            },
            "policy_runs": {
                "total": self.policy_run_quota,
                "used": self._policy_runs_used,
                "remaining": self.policy_run_quota - self._policy_runs_used,
            },
        }

    def start_experiment(self, request: ExperimentRequest) -> dict[str, object]:
        request_json = canonical_json(request.to_dict())
        with self._lock:
            previous = self._by_request.get(request.request_id)
            if previous is not None:
                if previous.request_json != request_json:
                    raise RequestConflict(
                        "request_id was already used for a different experiment"
                    )
                return self._public_record(previous)
            if self._experiments_used >= self.experiment_quota:
                raise QuotaExceeded("experiment quota is exhausted")
            if self._policy_runs_used + len(request.policy_ids) > self.policy_run_quota:
                raise QuotaExceeded("policy-run quota is exhausted")
            dependencies: list[_ExperimentRecord] = []
            for experiment_id in request.dependency_experiment_ids:
                dependency = self._by_id.get(experiment_id)
                if dependency is None:
                    raise InvalidDependency(f"unknown dependency {experiment_id}")
                if dependency.state is not ExperimentState.SUCCEEDED:
                    raise InvalidDependency(
                        f"dependency {experiment_id} is not a succeeded experiment"
                    )
                dependencies.append(dependency)
            target_index = self._target_draws
            if request.mode is ExperimentMode.TARGET:
                target_index += 1
            workload = self.workload_resolver(request, target_index)
            if request.mode is ExperimentMode.CONTROLLED:
                assert request.context is not None
                if (
                    workload.public_context != request.context
                    or workload.target_sample_id is not None
                ):
                    raise ValueError(
                        "controlled workload resolver changed the public request"
                    )
            elif workload.target_sample_id != f"target-{target_index:04d}":
                raise ValueError(
                    "target workload resolver returned a non-canonical sample ID"
                )
            plan_payload = {
                "schema_version": INSTRUMENT_SCHEMA_VERSION,
                "simulator_fingerprint": self.simulator_fingerprint,
                "private_workload_key": workload.private_workload_key,
                "policy_ids": [item.value for item in request.policy_ids],
                "artifact_level": request.artifact_level.value,
            }
            plan_sha256 = _sha256_bytes(canonical_json(plan_payload).encode())
            plan = ExecutionPlan(
                plan_sha256,
                self.simulator_fingerprint,
                workload,
                request.policy_ids,
                request.artifact_level,
            )
            self._sequence += 1
            if request.mode is ExperimentMode.TARGET:
                self._target_draws = target_index
            record = _ExperimentRecord(
                f"experiment-{self._sequence:04d}",
                request,
                request_json,
                plan,
                ExperimentState.QUEUED,
                "unchecked",
                threading.Event(),
            )
            self._experiments_used += 1
            self._policy_runs_used += len(request.policy_ids)
            self._records.append(record)
            self._by_id[record.experiment_id] = record
            self._by_request[request.request_id] = record
            record.future = self._pool.submit(self._run_record, record)
            return self._public_record(record)

    def _run_record(self, record: _ExperimentRecord) -> None:
        with self._lock:
            if record.cancel_requested.is_set():
                record.state = ExperimentState.CANCELLED
                return
            record.state = ExperimentState.RUNNING
        try:
            payload = self.cache.get(record.plan.plan_sha256)
            if payload is None:
                with self._lock:
                    record.cache_state = "miss"
                output = self.executor.execute(record.plan, record.cancel_requested)
                output = output.validated_for(record.plan)
                if record.cancel_requested.is_set():
                    with self._lock:
                        record.state = ExperimentState.CANCELLED
                    return
                self.cache.put(record.plan.plan_sha256, output.to_cache_bytes())
                source = "executed"
            else:
                output = ExperimentOutput.from_cache_bytes(payload).validated_for(
                    record.plan
                )
                source = "cache"
                with self._lock:
                    record.cache_state = "hit"
            with self._lock:
                if record.cancel_requested.is_set():
                    record.state = ExperimentState.CANCELLED
                    return
                record.output = output
                record.source = source
                record.state = ExperimentState.SUCCEEDED
        # Provider logs may retain more detail; this public summary is bounded.
        except Exception:
            with self._lock:
                record.error = {
                    "type": "ExperimentExecutionFailed",
                    "message": "provider failed to produce a validated experiment result",
                }
                record.state = (
                    ExperimentState.CANCELLED
                    if record.cancel_requested.is_set()
                    else ExperimentState.FAILED
                )

    def _record(self, experiment_id: str) -> _ExperimentRecord:
        record = self._by_id.get(experiment_id)
        if record is None:
            raise UnknownExperiment(f"unknown experiment {experiment_id}")
        return record

    def get_experiment_status(self, experiment_id: str) -> dict[str, object]:
        _identifier(experiment_id, "experiment_id")
        with self._lock:
            return self._public_record(self._record(experiment_id))

    def list_experiments(self) -> list[dict[str, object]]:
        with self._lock:
            return [self._public_record(item) for item in self._records]

    def cancel_experiment(self, experiment_id: str) -> dict[str, object]:
        _identifier(experiment_id, "experiment_id")
        with self._lock:
            record = self._record(experiment_id)
            if record.state in {
                ExperimentState.SUCCEEDED,
                ExperimentState.FAILED,
                ExperimentState.CANCELLED,
            }:
                return self._public_record(record)
            record.cancel_requested.set()
            if record.future is not None and record.future.cancel():
                record.state = ExperimentState.CANCELLED
            elif record.state is ExperimentState.RUNNING:
                record.state = ExperimentState.CANCELLING
            return self._public_record(record)

    def get_experiment_result(self, experiment_id: str) -> dict[str, object]:
        _identifier(experiment_id, "experiment_id")
        with self._lock:
            record = self._record(experiment_id)
            if record.state is not ExperimentState.SUCCEEDED or record.output is None:
                raise ExperimentNotReady(
                    f"experiment {experiment_id} is {record.state.value}, not succeeded"
                )
            public_runs = [item.to_dict() for item in record.output.policy_runs]
            result_body = {
                **self._public_record(record),
                "source": record.source,
                "policy_runs": public_runs,
                "per_request_available": any(
                    bool(item.per_request) for item in record.output.policy_runs
                ),
            }
            result_body["result_sha256"] = _sha256_bytes(
                canonical_json(
                    {
                        "schema_version": INSTRUMENT_SCHEMA_VERSION,
                        "experiment_id": record.experiment_id,
                        "request_id": record.request.request_id,
                        "plan_sha256": record.plan.plan_sha256,
                        "source": record.source,
                        "policy_runs": public_runs,
                    }
                ).encode()
            )
            return result_body

    def _public_record(self, record: _ExperimentRecord) -> dict[str, object]:
        result: dict[str, object] = {
            "schema_version": INSTRUMENT_SCHEMA_VERSION,
            "experiment_id": record.experiment_id,
            "request_id": record.request.request_id,
            "state": record.state.value,
            "plan_sha256": record.plan.plan_sha256,
            "mode": record.request.mode.value,
            "public_context": record.plan.workload.public_context.to_dict(),
            "target_sample_id": record.plan.workload.target_sample_id,
            "policy_ids": [item.value for item in record.request.policy_ids],
            "artifact_level": record.request.artifact_level.value,
            "dependency_experiment_ids": list(
                record.request.dependency_experiment_ids
            ),
            "quota": self._quota_dict(),
            "cache_state": record.cache_state,
        }
        if record.error is not None:
            result["error"] = dict(record.error)
        return result

    def export_reference_dataset(self, relative_path: str) -> dict[str, object]:
        if not self.reference_rows:
            raise InstrumentError("no historical reference dataset is configured")
        return self._export_rows(
            relative_path,
            self.reference_rows,
            dataset_kind="historical_reference",
        )

    def export_exploratory_dataset(self, relative_path: str) -> dict[str, object]:
        with self._lock:
            rows: list[dict[str, object]] = []
            for record in self._records:
                if record.state is not ExperimentState.SUCCEEDED or record.output is None:
                    continue
                for run in record.output.policy_runs:
                    base = {
                        "experiment_id": record.experiment_id,
                        "request_id": record.request.request_id,
                        "mode": record.request.mode.value,
                        **record.plan.workload.public_context.to_dict(),
                        "target_sample_id": record.plan.workload.target_sample_id,
                        "source": record.source,
                        "policy_id": run.policy_id.value,
                        **run.measurements.to_dict(),
                    }
                    rows.append(base)
                    if record.request.artifact_level is ArtifactLevel.PER_REQUEST:
                        for observation in run.per_request:
                            rows.append({**base, "observation": dict(observation)})
        return self._export_rows(relative_path, rows, dataset_kind="episode_exploratory")

    def _export_rows(
        self,
        relative_path: str,
        rows: Sequence[Mapping[str, object]],
        *,
        dataset_kind: str,
    ) -> dict[str, object]:
        relative = _safe_relative_path(relative_path)
        if relative.suffix != ".jsonl":
            raise ValueError("dataset exports must use a .jsonl path")
        lexical_destination = self.workspace_root / Path(*relative.parts)
        lexical_current = self.workspace_root
        for part in relative.parts[:-1]:
            lexical_current = lexical_current / part
            if lexical_current.exists() and lexical_current.is_symlink():
                raise ValueError("dataset export cannot traverse a symlink")
        if lexical_destination.is_symlink():
            raise ValueError("dataset export cannot traverse a symlink")
        destination = lexical_destination.resolve()
        try:
            destination.relative_to(self.workspace_root)
        except ValueError as error:
            raise ValueError("dataset export escapes the workspace") from error
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "dataset_kind": dataset_kind,
            "historical_only": dataset_kind == "historical_reference",
            "confirmation_evidence": False,
        }
        encoded = "".join(
            canonical_json({"metadata": metadata, "row": dict(row)}) + "\n"
            for row in rows
        ).encode()
        if destination.exists():
            if not destination.is_file() or destination.read_bytes() != encoded:
                raise FileExistsError("a different dataset already exists at relative_path")
        else:
            temporary = destination.parent / (
                f".{destination.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                with temporary.open("xb") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        return {
            "schema_version": DATASET_SCHEMA_VERSION,
            "relative_path": relative.as_posix(),
            "sha256": _sha256_bytes(encoded),
            "media_type": "application/x-ndjson",
            "row_count": len(rows),
            "dataset_kind": dataset_kind,
            "confirmation_evidence": False,
        }


class ServingSimInstrumentMCP:
    """Transport-independent eight-tool facade for the Version 2 instrument."""

    def __init__(self, service: ServingSimInstrumentService):
        self.service = service

    @staticmethod
    def _error(error: BaseException) -> dict[str, object]:
        return {
            "ok": False,
            "error": {"type": type(error).__name__, "message": str(error)},
        }

    def _call(self, operation: Callable[[], object]) -> dict[str, object]:
        try:
            result = operation()
            if isinstance(result, dict):
                return {"ok": True, **result}
            return {"ok": True, "experiments": result}
        except (InstrumentError, TypeError, ValueError, OSError) as error:
            return self._error(error)

    def get_lab_status(self) -> dict[str, object]:
        return self._call(self.service.lab_status)

    def start_experiment(self, request: dict[str, object]) -> dict[str, object]:
        return self._call(
            lambda: self.service.start_experiment(ExperimentRequest.from_dict(request))
        )

    def get_experiment_status(self, experiment_id: str) -> dict[str, object]:
        return self._call(lambda: self.service.get_experiment_status(experiment_id))

    def get_experiment_result(self, experiment_id: str) -> dict[str, object]:
        return self._call(lambda: self.service.get_experiment_result(experiment_id))

    def list_experiments(self) -> dict[str, object]:
        return self._call(self.service.list_experiments)

    def cancel_experiment(self, experiment_id: str) -> dict[str, object]:
        return self._call(lambda: self.service.cancel_experiment(experiment_id))

    def export_reference_dataset(self, relative_path: str) -> dict[str, object]:
        return self._call(lambda: self.service.export_reference_dataset(relative_path))

    def export_exploratory_dataset(self, relative_path: str) -> dict[str, object]:
        return self._call(lambda: self.service.export_exploratory_dataset(relative_path))


def build_servingsim_instrument_mcp_server(facade: ServingSimInstrumentMCP) -> Any:
    """Build the optional FastMCP transport without importing it at package load."""

    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError("the MCP extra is not installed") from error

    server = FastMCP(
        "llmservingsim",
        instructions=(
            "Use get_lab_status before experiments. Experiments are asynchronous; "
            "poll status, then read results. Exact retries are idempotent. Quota is "
            "charged when accepted, including cache hits and cancelled work. Exported "
            "data are exploratory and never confirmation evidence."
        ),
        log_level="WARNING",
    )
    read_only = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    mutation = ToolAnnotations(
        readOnlyHint=False, destructiveHint=True, openWorldHint=False
    )
    for function, title, tool_annotations in (
        (facade.get_lab_status, "Get LLMServingSim lab capabilities", read_only),
        (facade.start_experiment, "Start a matched simulator experiment", mutation),
        (facade.get_experiment_status, "Get simulator experiment status", read_only),
        (facade.get_experiment_result, "Get completed simulator results", read_only),
        (facade.list_experiments, "List episode experiments", read_only),
        (facade.cancel_experiment, "Cancel a simulator experiment", mutation),
        (facade.export_reference_dataset, "Export historical exploratory data", mutation),
        (facade.export_exploratory_dataset, "Export episode exploratory data", mutation),
    ):
        server.tool(
            title=title,
            annotations=tool_annotations,
            structured_output=True,
        )(function)
    return server
