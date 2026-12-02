"""Two-tool synchronous MCP facade over the pinned LLMServingSim runner.

This is intentionally a small lab-in-the-loop pilot.  It has no EvidenceTree,
claim language, hidden world, preregistration, or confirmation service.  Every
accepted experiment writes one deterministic 64-request workload and evaluates
the caller-selected canonical policies on that same workload.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

from benchmarks.llmservingsim_discovery.infra.pins import (
    load_pins,
    verify_git_checkout,
    verify_local_config,
    verify_upstream_checkout,
)
from benchmarks.llmservingsim_discovery.infra.workload import Cell
from carbonforge_minilab_host.servingsim.schema import (
    ArrivalPattern,
    PrefixReuse,
    PublicRunMeasurements,
    RequestMix,
    ServingPolicy,
    ServingPolicyId,
    canonical_json,
    canonical_policies,
)

PILOT_STATUS_VERSION = "evidencetree.llmservingsim-mcp-pilot-status.v2"
PILOT_REQUEST_VERSION = "evidencetree.llmservingsim-mcp-pilot-request.v1"
PILOT_RESULT_VERSION = "evidencetree.llmservingsim-mcp-pilot-result.v2"
PILOT_TRACE_VERSION = "evidencetree.llmservingsim-mcp-pilot-trace.v1"
PILOT_ARTIFACT_VERSION = "evidencetree.llmservingsim-mcp-artifact.v1"
REQUESTS_PER_WORKLOAD = 64
REALIZATION_MIN = 0
REALIZATION_MAX = 3

_WORKLOAD_FIELDS = (
    "arrival_time_ns",
    "input_tok_ids",
    "input_toks",
    "output_tok_ids",
    "output_toks",
)
_REQUEST_COLUMNS = (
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
_ENERGY_FIELDS = ("schema_version", "source", "energy_j", "end_time_ns")
_ARTIFACT_FIELDS = {
    "schema_version",
    "kind",
    "media_type",
    "path",
    "relative_path",
    "sha256",
    "size_bytes",
    "records",
    "native",
}
_ARTIFACT_SPECS = {
    "workload_jsonl": ("application/x-ndjson", ".jsonl", REQUESTS_PER_WORKLOAD),
    "requests_csv": ("text/csv", ".csv", REQUESTS_PER_WORKLOAD),
    "exact_energy_json": ("application/json", ".json", 1),
}

PrefixReuseName: TypeAlias = Literal["none", "high"]
ArrivalPatternName: TypeAlias = Literal["sparse", "bursty"]
RequestMixName: TypeAlias = Literal["prefill_heavy", "decode_heavy"]
PolicyName: TypeAlias = Literal[
    "cache_off_batch_conservative",
    "cache_on_batch_conservative",
    "cache_off_batch_aggressive",
    "cache_on_batch_aggressive",
]
RunPolicy: TypeAlias = Callable[..., dict[str, Any]]
WriteWorkload: TypeAlias = Callable[[Path, Cell], dict[str, Any]]

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_TRACE_FIELDS = {
    "schema_version",
    "sequence",
    "previous_sha256",
    "method",
    "params",
    "result",
    "record_sha256",
}
_ZERO_DIGEST = "0" * 64


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _exact(raw: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != fields:
        raise ValueError(f"{label} fields must be exactly {sorted(fields)}")
    return dict(raw)


def _finite_nonnegative(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return result


def _inside(path: Path, root: Path, label: str) -> Path:
    lexical = path
    if not lexical.is_absolute() or lexical.is_symlink():
        raise ValueError(f"{label} must be an absolute nonsymlink path")
    resolved = lexical.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"{label} must be a child of run_root")
    return resolved


def require_scratch_root(raw: str | Path) -> Path:
    """Authorize mutable state only below explicit Slurm or RUN_ROOT scratch."""

    lexical = Path(raw)
    if not lexical.is_absolute() or str(raw).startswith("~") or lexical.is_symlink():
        raise ValueError("run_root must be an absolute nonsymlink scratch path")
    root = lexical.resolve()
    home = Path.home().resolve()
    if root == Path("/") or root == home or root.is_relative_to(home):
        raise ValueError("run_root cannot use HOME or a broad filesystem root")
    anchors: list[Path] = []
    for name in ("SLURM_TMPDIR", "RUN_ROOT"):
        value = os.environ.get(name)
        if not value:
            continue
        candidate = Path(value)
        if not candidate.is_absolute() or str(value).startswith("~"):
            raise ValueError(f"{name} must be an absolute scratch path")
        anchor = candidate.resolve()
        if anchor == Path("/") or anchor == home or anchor.is_relative_to(home):
            raise ValueError(f"{name} cannot authorize HOME or filesystem root")
        anchors.append(anchor)
    if not anchors:
        raise RuntimeError("set SLURM_TMPDIR or RUN_ROOT before starting the pilot")
    if not any(root == anchor or root.is_relative_to(anchor) for anchor in anchors):
        raise ValueError("run_root is outside explicit SLURM_TMPDIR/RUN_ROOT scratch")
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("run_root must be a real directory")
    return root


def _regular_file(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if path.is_symlink() or not resolved.is_file():
        raise FileNotFoundError(f"{label} is missing or not a regular file")
    return resolved


def _real_directory(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if path.is_symlink() or not resolved.is_dir():
        raise FileNotFoundError(f"{label} is missing or not a real directory")
    return resolved


def _positive_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _validate_workload_file(path: Path) -> int:
    source = _regular_file(path, "native workload JSONL")
    lines = source.read_text(encoding="utf-8").splitlines()
    if len(lines) != REQUESTS_PER_WORKLOAD:
        raise ValueError("native workload must contain exactly 64 JSONL records")
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid workload JSON at request {index}") from error
        data = _exact(record, set(_WORKLOAD_FIELDS), "native workload record")
        arrival = data["arrival_time_ns"]
        if isinstance(arrival, bool) or not isinstance(arrival, int) or arrival < 0:
            raise ValueError("native workload arrival_time_ns must be nonnegative")
        for count_field, tokens_field in (
            ("input_toks", "input_tok_ids"),
            ("output_toks", "output_tok_ids"),
        ):
            count = _positive_integer(data[count_field], count_field)
            tokens = data[tokens_field]
            if (
                not isinstance(tokens, list)
                or len(tokens) != count
                or any(
                    isinstance(token, bool) or not isinstance(token, int) or token < 0
                    for token in tokens
                )
            ):
                raise ValueError(f"native workload {tokens_field} is malformed")
    return len(lines)


def _validate_requests_file(path: Path) -> int:
    source = _regular_file(path, "native request CSV")
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _REQUEST_COLUMNS:
            raise ValueError("native request CSV columns changed")
        rows = list(reader)
    if len(rows) != REQUESTS_PER_WORKLOAD:
        raise ValueError("native request CSV must contain exactly 64 rows")
    identifiers: set[tuple[int, int]] = set()
    for row in rows:
        try:
            instance_id = int(row["instance id"])
            request_id = int(row["request id"])
            input_tokens = int(row["input"])
            output_tokens = int(row["output"])
            arrival = int(row["arrival"])
            end_time = int(row["end_time"])
            latency = int(row["latency"])
            queueing_delay = int(row["queuing_delay"])
            ttft = int(row["TTFT"])
            tpot = int(row["TPOT"])
            inter_token_latencies = json.loads(row["ITL"])
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("native request CSV contains an invalid value") from error
        identifier = (instance_id, request_id)
        if (
            instance_id < 0
            or request_id < 0
            or identifier in identifiers
            or input_tokens < 1
            or output_tokens < 1
            or any(
                value < 0
                for value in (arrival, end_time, latency, queueing_delay, ttft, tpot)
            )
            or end_time - arrival != latency
            or not row["model"]
            or not isinstance(inter_token_latencies, list)
            or len(inter_token_latencies) != output_tokens - 1
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in inter_token_latencies
            )
        ):
            raise ValueError("native request CSV is internally inconsistent")
        identifiers.add(identifier)
    return len(rows)


def _validate_energy_file(path: Path) -> int:
    source = _regular_file(path, "native exact-energy JSON")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("native exact-energy JSON is invalid") from error
    record = _exact(data, set(_ENERGY_FIELDS), "native exact-energy record")
    if record["schema_version"] != "evidencetree.llmservingsim-exact-energy.v1":
        raise ValueError("native exact-energy schema changed")
    if record["source"] != "PowerModel.get_final_energy":
        raise ValueError("native exact-energy source changed")
    energy = _finite_nonnegative(record["energy_j"], "native energy_j")
    end_time = record["end_time_ns"]
    if (
        energy <= 0
        or isinstance(end_time, bool)
        or not isinstance(end_time, int)
        or end_time < 1
    ):
        raise ValueError("native exact-energy record is internally inconsistent")
    return 1


def _validate_native_file(path: Path, kind: str) -> int:
    if kind == "workload_jsonl":
        return _validate_workload_file(path)
    if kind == "requests_csv":
        return _validate_requests_file(path)
    if kind == "exact_energy_json":
        return _validate_energy_file(path)
    raise ValueError(f"unsupported public artifact kind: {kind}")


def _publish_native_artifact(
    source: Path,
    *,
    kind: str,
    public_root: Path,
) -> dict[str, Any]:
    media_type, suffix, expected_records = _ARTIFACT_SPECS[kind]
    records = _validate_native_file(source, kind)
    if records != expected_records:
        raise ValueError(f"unexpected record count for {kind}")
    digest = _file_sha256(source)
    relative = Path(kind) / f"{digest}{suffix}"
    destination = public_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (
            destination.is_symlink()
            or not destination.is_file()
            or _file_sha256(destination) != digest
        ):
            raise FileExistsError(f"different immutable artifact exists: {destination}")
    else:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{digest}.", dir=destination.parent
        )
        temporary = Path(temporary_name)
        try:
            os.fchmod(descriptor, 0o400)
            with os.fdopen(descriptor, "wb") as output, source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output)
                output.flush()
                os.fsync(output.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if destination.is_symlink() or _file_sha256(destination) != digest:
                    raise
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "schema_version": PILOT_ARTIFACT_VERSION,
        "kind": kind,
        "media_type": media_type,
        "path": str(destination.resolve()),
        "relative_path": relative.as_posix(),
        "sha256": digest,
        "size_bytes": destination.stat().st_size,
        "records": records,
        "native": True,
    }


def _validate_artifact(
    raw: object,
    *,
    kind: str,
    public_root: Path,
) -> dict[str, Any]:
    data = _exact(raw, _ARTIFACT_FIELDS, f"{kind} artifact descriptor")
    media_type, suffix, expected_records = _ARTIFACT_SPECS[kind]
    if (
        data["schema_version"] != PILOT_ARTIFACT_VERSION
        or data["kind"] != kind
        or data["media_type"] != media_type
        or data["native"] is not True
    ):
        raise ValueError(f"{kind} artifact descriptor is incompatible")
    digest = _sha256(data["sha256"], f"{kind} artifact sha256")
    expected_relative = Path(kind) / f"{digest}{suffix}"
    if data["relative_path"] != expected_relative.as_posix():
        raise ValueError(f"{kind} artifact relative path is not content-addressed")
    path = Path(data["path"])
    expected_path = (public_root / expected_relative).resolve()
    if path != expected_path or path.is_symlink() or not path.is_file():
        raise ValueError(f"{kind} artifact path is outside the public artifact root")
    size = data["size_bytes"]
    records = data["records"]
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or size < 1
        or size != path.stat().st_size
        or records != expected_records
        or _file_sha256(path) != digest
        or _validate_native_file(path, kind) != records
    ):
        raise ValueError(f"{kind} artifact descriptor does not match its file")
    return data


@dataclass(frozen=True)
class PilotRuntime:
    """Read-only paths for one already-staged pinned simulator runtime."""

    image: Path
    source: Path
    python_deps: Path
    engine: str = "singularity"

    def __post_init__(self) -> None:
        if self.engine not in {"singularity", "apptainer"}:
            raise ValueError("engine must be singularity or apptainer")
        object.__setattr__(self, "image", _regular_file(self.image, "runtime image"))
        object.__setattr__(
            self, "source", _real_directory(self.source, "simulator source")
        )
        object.__setattr__(
            self,
            "python_deps",
            _real_directory(self.python_deps, "simulator Python dependencies"),
        )

    @classmethod
    def staged(cls, root: str | Path, *, engine: str = "singularity") -> PilotRuntime:
        staged = Path(root)
        if not staged.is_absolute():
            raise ValueError("runtime_root must be absolute")
        return cls(
            image=staged / "llmservingsim.sif",
            source=staged / "source",
            python_deps=staged / "python",
            engine=engine,
        )


def _canonical_policy(policy_id: ServingPolicyId) -> tuple[ServingPolicy, dict[str, Any]]:
    policy = next(item for item in canonical_policies() if item.policy_id is policy_id)
    return policy, {
        "id": policy.policy_id.value,
        "prefix_caching": policy.prefix_caching,
        "max_num_seqs": policy.max_num_seqs,
        "max_num_batched_tokens": policy.max_num_batched_tokens,
        "chunked_prefill": policy.chunked_prefill,
    }


def _workload_index(
    prefix_reuse: PrefixReuse,
    arrival_pattern: ArrivalPattern,
    request_mix: RequestMix,
    realization: int,
) -> int:
    prefix_index = tuple(PrefixReuse).index(prefix_reuse)
    arrival_index = tuple(ArrivalPattern).index(arrival_pattern)
    mix_index = tuple(RequestMix).index(request_mix)
    return (((prefix_index * 2) + arrival_index) * 2 + mix_index) * 4 + realization


def _policy_ids(raw: object) -> tuple[ServingPolicyId, ...]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 4:
        raise ValueError("policy_ids must contain one to four canonical policy IDs")
    try:
        values = tuple(ServingPolicyId(item) for item in raw)
    except (TypeError, ValueError):
        raise ValueError("policy_ids contains a noncanonical policy ID") from None
    if len(set(values)) != len(values):
        raise ValueError("policy_ids cannot contain duplicates")
    return values


def _request(
    *,
    prefix_reuse: object,
    arrival_pattern: object,
    request_mix: object,
    realization: object,
    policy_ids: object,
) -> tuple[dict[str, Any], Cell, tuple[ServingPolicyId, ...]]:
    try:
        prefix = PrefixReuse(prefix_reuse)
        arrivals = ArrivalPattern(arrival_pattern)
        mix = RequestMix(request_mix)
    except (TypeError, ValueError):
        raise ValueError("workload factors must use the fixed public vocabulary") from None
    if (
        isinstance(realization, bool)
        or not isinstance(realization, int)
        or not REALIZATION_MIN <= realization <= REALIZATION_MAX
    ):
        raise ValueError(
            f"realization must be an integer in [{REALIZATION_MIN}, {REALIZATION_MAX}]"
        )
    policies = _policy_ids(policy_ids)
    index = _workload_index(prefix, arrivals, mix, realization)
    cell = Cell(index, prefix.value, arrivals.value, mix.value, realization)
    request = {
        "schema_version": PILOT_REQUEST_VERSION,
        "prefix_reuse": prefix.value,
        "arrival_pattern": arrivals.value,
        "request_mix": mix.value,
        "realization": realization,
        "workload_index": index,
        "policy_ids": [item.value for item in policies],
    }
    return request, cell, policies


def _measurements(metrics: object) -> dict[str, Any]:
    data = _exact(
        metrics,
        {
            "completed_requests",
            "total_energy_j",
            "energy_per_request_j",
            "simulated_makespan_s",
            "throughput_requests_per_s",
            "p95_latency_ms",
            "p95_ttft_ms",
            "p95_tpot_ms",
        },
        "simulator metrics",
    )
    completed = data["completed_requests"]
    if (
        isinstance(completed, bool)
        or not isinstance(completed, int)
        or completed != REQUESTS_PER_WORKLOAD
    ):
        raise ValueError("simulator must complete all 64 matched requests")
    total_energy = _finite_nonnegative(data["total_energy_j"], "total_energy_j")
    energy_per_request = _finite_nonnegative(
        data["energy_per_request_j"], "energy_per_request_j"
    )
    if total_energy <= 0 or energy_per_request <= 0 or not math.isclose(
        energy_per_request,
        total_energy / completed,
        rel_tol=1e-10,
        abs_tol=1e-12,
    ):
        raise ValueError("energy summary is nonpositive or internally inconsistent")
    measurements = PublicRunMeasurements(
        total_energy_j=total_energy,
        simulated_makespan_s=_finite_nonnegative(
            data["simulated_makespan_s"], "simulated_makespan_s"
        ),
        attempted_requests=REQUESTS_PER_WORKLOAD,
        completed_requests=completed,
        energy_per_completed_request_j=energy_per_request,
        p95_latency_ms=_finite_nonnegative(data["p95_latency_ms"], "p95_latency_ms"),
        p95_ttft_ms=_finite_nonnegative(data["p95_ttft_ms"], "p95_ttft_ms"),
        p95_tpot_ms=_finite_nonnegative(data["p95_tpot_ms"], "p95_tpot_ms"),
        throughput_requests_per_s=_finite_nonnegative(
            data["throughput_requests_per_s"], "throughput_requests_per_s"
        ),
    )
    if (
        measurements.simulated_makespan_s <= 0
        or measurements.throughput_requests_per_s <= 0
    ):
        raise ValueError("simulator timing and throughput must be positive")
    return measurements.to_dict()


def _validated_policy_result(
    raw: object,
    *,
    policy_id: ServingPolicyId,
    expected_policy: Mapping[str, Any],
    workload_sha256: str,
    pins: Mapping[str, Any],
    work: Path,
    public_root: Path,
) -> dict[str, Any]:
    data = _exact(
        raw,
        {
            "schema_version",
            "policy",
            "simulator",
            "workload_sha256",
            "command",
            "metrics",
            "artifacts",
        },
        "pinned run_policy result",
    )
    if data["schema_version"] != "evidencetree.llmservingsim-policy-result.v1":
        raise ValueError("pinned run_policy result schema is unsupported")
    if data["policy"] != dict(expected_policy):
        raise ValueError("pinned run_policy result changed the selected policy")
    if data["workload_sha256"] != workload_sha256:
        raise ValueError("pinned run_policy result changed the matched workload")
    expected_simulator = {
        "tag": pins["llmservingsim"]["tag"],
        "commit": pins["llmservingsim"]["commit"],
        "container_manifest_digest": pins["container"]["manifest_digest"],
    }
    if data["simulator"] != expected_simulator:
        raise ValueError("pinned run_policy provenance differs from checked-in pins")
    if not isinstance(data["command"], list):
        raise ValueError("pinned run_policy private audit fields are malformed")
    private_artifacts = _exact(
        data["artifacts"],
        {"requests.csv", "power.json", "stdout.log", "stderr.log"},
        "pinned run_policy artifact hashes",
    )
    requests_path = work / policy_id.value / "requests.csv"
    energy_path = work / policy_id.value / "power.json"
    if (
        _file_sha256(requests_path)
        != _sha256(private_artifacts["requests.csv"], "requests.csv sha256")
        or _file_sha256(energy_path)
        != _sha256(private_artifacts["power.json"], "power.json sha256")
    ):
        raise ValueError("native policy artifacts differ from the pinned result")
    return {
        "policy_id": policy_id.value,
        "summary": _measurements(data["metrics"]),
        "raw_artifacts": {
            "requests": _publish_native_artifact(
                requests_path, kind="requests_csv", public_root=public_root
            ),
            "aggregate_energy": _publish_native_artifact(
                energy_path, kind="exact_energy_json", public_root=public_root
            ),
        },
    }


def _write_once(path: Path, value: object) -> None:
    payload = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"different immutable cache entry exists: {path}")
        return
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _validate_result(
    raw: object,
    *,
    request_digest: str,
    policy_ids: tuple[ServingPolicyId, ...],
    pins: Mapping[str, Any],
    public_root: Path,
) -> dict[str, Any]:
    data = _exact(
        raw,
        {
            "schema_version",
            "request_digest",
            "result_digest",
            "elapsed_seconds",
            "raw_workload",
            "measurements",
            "provenance",
        },
        "pilot result",
    )
    supplied = _sha256(data.pop("result_digest"), "result_digest")
    if supplied != _digest(data):
        raise ValueError("pilot result digest mismatch")
    if data["schema_version"] != PILOT_RESULT_VERSION:
        raise ValueError("pilot result schema is unsupported")
    if data["request_digest"] != request_digest:
        raise ValueError("cached pilot result belongs to another request")
    elapsed = _finite_nonnegative(data["elapsed_seconds"], "elapsed_seconds")
    raw_workload = _validate_artifact(
        data["raw_workload"], kind="workload_jsonl", public_root=public_root
    )
    if not isinstance(data["measurements"], list):
        raise ValueError("pilot measurements must be an array")
    measurements: list[dict[str, Any]] = []
    for raw_measurement in data["measurements"]:
        item = _exact(
            raw_measurement,
            {"policy_id", "summary", "raw_artifacts"},
            "pilot measurement",
        )
        policy_id = ServingPolicyId(item["policy_id"])
        summary = PublicRunMeasurements.from_dict(item["summary"])
        if summary.attempted_requests != REQUESTS_PER_WORKLOAD:
            raise ValueError("pilot measurement does not describe 64 attempted requests")
        artifacts = _exact(
            item["raw_artifacts"],
            {"requests", "aggregate_energy"},
            "pilot measurement raw artifacts",
        )
        measurements.append(
            {
                "policy_id": policy_id.value,
                "summary": summary.to_dict(),
                "raw_artifacts": {
                    "requests": _validate_artifact(
                        artifacts["requests"],
                        kind="requests_csv",
                        public_root=public_root,
                    ),
                    "aggregate_energy": _validate_artifact(
                        artifacts["aggregate_energy"],
                        kind="exact_energy_json",
                        public_root=public_root,
                    ),
                },
            }
        )
    if [item["policy_id"] for item in measurements] != [
        item.value for item in policy_ids
    ]:
        raise ValueError("pilot result policy order differs from its request")
    provenance = _exact(
        data["provenance"],
        {
            "llmservingsim_tag",
            "llmservingsim_commit",
            "container_manifest_digest",
            "workload_sha256",
        },
        "pilot provenance",
    )
    expected = {
        "llmservingsim_tag": pins["llmservingsim"]["tag"],
        "llmservingsim_commit": pins["llmservingsim"]["commit"],
        "container_manifest_digest": pins["container"]["manifest_digest"],
        "workload_sha256": provenance["workload_sha256"],
    }
    if provenance != expected:
        raise ValueError("pilot result provenance differs from the checked-in pins")
    _sha256(provenance["workload_sha256"], "workload_sha256")
    return {
        **data,
        "elapsed_seconds": elapsed,
        "raw_workload": raw_workload,
        "measurements": measurements,
        "provenance": provenance,
        "result_digest": supplied,
    }


def verify_trace(path: str | Path) -> tuple[dict[str, Any], ...]:
    """Verify the canonical, append-only local tool trace and its hash chain."""

    trace = Path(path).resolve()
    if trace.is_symlink() or not trace.is_file():
        raise ValueError("pilot trace must be a regular file")
    payload = trace.read_bytes()
    if not payload or not payload.endswith(b"\n"):
        raise ValueError("pilot trace must be nonempty newline-terminated JSONL")
    records: list[dict[str, Any]] = []
    head = _ZERO_DIGEST
    for sequence, line in enumerate(payload.splitlines(), 1):
        raw = json.loads(line)
        record = _exact(raw, _TRACE_FIELDS, "pilot trace record")
        if (canonical_json(record) + "\n").encode() != line + b"\n":
            raise ValueError("pilot trace is not canonical JSONL")
        if record["schema_version"] != PILOT_TRACE_VERSION:
            raise ValueError("pilot trace schema is unsupported")
        if record["sequence"] != sequence or record["previous_sha256"] != head:
            raise ValueError("pilot trace sequence or hash-chain predecessor is invalid")
        if record["method"] not in {"lab_status", "run_experiment"}:
            raise ValueError("pilot trace contains an unexposed method")
        if not isinstance(record["params"], dict) or not isinstance(
            record["result"], dict
        ):
            raise ValueError("pilot trace params and result must be objects")
        observed = _sha256(record["record_sha256"], "trace record sha256")
        body = {key: value for key, value in record.items() if key != "record_sha256"}
        if observed != _digest(body):
            raise ValueError("pilot trace record digest mismatch")
        head = observed
        records.append(record)
    return tuple(records)


class ServingSimPilot:
    """Injectable synchronous handler behind the two-tool FastMCP surface."""

    def __init__(
        self,
        *,
        run_root: str | Path,
        runtime: PilotRuntime,
        trace_path: str | Path | None = None,
        run_policy_fn: RunPolicy | None = None,
        write_workload_fn: WriteWorkload | None = None,
        verify_runtime: bool = True,
        max_experiments: int | None = None,
        max_policy_evaluations: int | None = None,
    ) -> None:
        for name, value in (
            ("max_experiments", max_experiments),
            ("max_policy_evaluations", max_policy_evaluations),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer when set")
        self.run_root = require_scratch_root(run_root)
        self.runtime = runtime
        self.max_experiments = max_experiments
        self.max_policy_evaluations = max_policy_evaluations
        self.work_root = self.run_root / "work"
        self.cache_root = self.run_root / "cache"
        self.public_root = self.run_root / "public"
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.public_root.mkdir(parents=True, exist_ok=True)
        requested_trace = (
            self.run_root / "trace.jsonl"
            if trace_path is None
            else Path(trace_path)
        )
        self.trace_path = _inside(requested_trace, self.run_root, "trace_path")
        self._pins = load_pins()
        if verify_runtime:
            if shutil.which(runtime.engine) is None:
                raise FileNotFoundError(
                    f"simulator engine is unavailable: {runtime.engine}"
                )
            verify_git_checkout(runtime.source, self._pins)
            verify_upstream_checkout(runtime.source, self._pins)
            verify_local_config(self._pins)
        if run_policy_fn is None:
            from benchmarks.llmservingsim_discovery.infra.simulator import run_policy

            run_policy_fn = run_policy
        if write_workload_fn is None:
            from benchmarks.llmservingsim_discovery.infra.workload import write_workload

            write_workload_fn = write_workload
        self._run_policy = run_policy_fn
        self._write_workload = write_workload_fn
        self._lock = threading.RLock()
        if self.trace_path.exists():
            records = verify_trace(self.trace_path)
            self._trace_sequence = len(records)
            self._trace_head = records[-1]["record_sha256"]
        else:
            records = ()
            self._trace_sequence = 0
            self._trace_head = _ZERO_DIGEST
        run_records = [record for record in records if record["method"] == "run_experiment"]
        self._experiments_started = len(run_records)
        unique_requests: set[str] = set()
        self._policy_evaluations_started = 0
        for record in run_records:
            request_digest = _digest(record["params"])
            if request_digest not in unique_requests:
                unique_requests.add(request_digest)
                self._policy_evaluations_started += len(record["params"]["policy_ids"])

    def _append_trace(
        self,
        method: Literal["lab_status", "run_experiment"],
        params: object,
        result: object,
    ) -> None:
        body = {
            "schema_version": PILOT_TRACE_VERSION,
            "sequence": self._trace_sequence + 1,
            "previous_sha256": self._trace_head,
            "method": method,
            "params": params,
            "result": result,
        }
        digest = _digest(body)
        record = {**body, "record_sha256": digest}
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("ab") as output:
            output.write((canonical_json(record) + "\n").encode())
            output.flush()
            os.fsync(output.fileno())
        self._trace_sequence += 1
        self._trace_head = digest

    def _status(self) -> dict[str, Any]:
        policies = []
        for policy in canonical_policies():
            policies.append(
                {
                    "policy_id": policy.policy_id.value,
                    "prefix_caching": policy.prefix_caching,
                    "max_num_seqs": policy.max_num_seqs,
                    "max_num_batched_tokens": policy.max_num_batched_tokens,
                    "chunked_prefill": policy.chunked_prefill,
                }
            )
        return {
            "schema_version": PILOT_STATUS_VERSION,
            "execution": "synchronous_matched_workload",
            "requests_per_workload": REQUESTS_PER_WORKLOAD,
            "workload_factors": {
                "prefix_reuse": [item.value for item in PrefixReuse],
                "arrival_pattern": [item.value for item in ArrivalPattern],
                "request_mix": [item.value for item in RequestMix],
                "realization": {"minimum": REALIZATION_MIN, "maximum": REALIZATION_MAX},
            },
            "policies": policies,
            "raw_artifacts": {
                "root": str(self.public_root),
                "content_addressed": True,
                "native_bytes": True,
                "workload_jsonl": {
                    "fields": list(_WORKLOAD_FIELDS),
                    "semantics": (
                        "Exact simulator input; JSONL line index is the request id. "
                        "Synthetic token IDs are included so prefix overlap can be "
                        "measured independently."
                    ),
                },
                "requests_csv": {
                    "columns": list(_REQUEST_COLUMNS),
                    "time_unit": "nanoseconds",
                    "semantics": (
                        "Exact simulator output in completion order. Join policies by "
                        "(instance id, request id), never by row position. The output "
                        "column is generated-token count and ITL is a JSON integer array."
                    ),
                },
                "exact_energy_json": {
                    "fields": list(_ENERGY_FIELDS),
                    "energy_unit": "joules",
                    "semantics": (
                        "Exact aggregate policy-run energy; not per-request energy."
                    ),
                },
            },
            "session_budget": {
                "max_experiments": self.max_experiments,
                "experiments_started": self._experiments_started,
                "experiments_remaining": (
                    None
                    if self.max_experiments is None
                    else self.max_experiments - self._experiments_started
                ),
                "max_policy_evaluations": self.max_policy_evaluations,
                "policy_evaluations_started": self._policy_evaluations_started,
                "policy_evaluations_remaining": (
                    None
                    if self.max_policy_evaluations is None
                    else self.max_policy_evaluations
                    - self._policy_evaluations_started
                ),
            },
            "provenance": {
                "llmservingsim_tag": self._pins["llmservingsim"]["tag"],
                "llmservingsim_commit": self._pins["llmservingsim"]["commit"],
                "container_manifest_digest": self._pins["container"][
                    "manifest_digest"
                ],
            },
        }

    def lab_status(self) -> dict[str, Any]:
        """Return the fixed factors, policy vocabulary, and simulator pins."""

        with self._lock:
            result = self._status()
            self._append_trace("lab_status", {}, result)
            return result

    def trace_records(self) -> tuple[dict[str, Any], ...]:
        """Return the strictly verified public trace accumulated so far."""

        with self._lock:
            if not self.trace_path.is_file():
                return ()
            return verify_trace(self.trace_path)

    def run_experiment(
        self,
        prefix_reuse: PrefixReuseName,
        arrival_pattern: ArrivalPatternName,
        request_mix: RequestMixName,
        realization: int,
        policy_ids: list[PolicyName],
    ) -> dict[str, Any]:
        """Synchronously run 1--4 policies on one caller-selected matched workload."""

        request, cell, policies = _request(
            prefix_reuse=prefix_reuse,
            arrival_pattern=arrival_pattern,
            request_mix=request_mix,
            realization=realization,
            policy_ids=policy_ids,
        )
        request_digest = _digest(request)
        with self._lock:
            if (
                self.max_experiments is not None
                and self._experiments_started >= self.max_experiments
            ):
                raise RuntimeError("MCP pilot experiment budget is exhausted")
            self._experiments_started += 1
            cache_path = self.cache_root / f"{request_digest}.json"
            if cache_path.exists():
                if cache_path.is_symlink() or not cache_path.is_file():
                    raise ValueError("pilot cache entry must be a regular file")
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                result = _validate_result(
                    cached,
                    request_digest=request_digest,
                    policy_ids=policies,
                    pins=self._pins,
                    public_root=self.public_root,
                )
            else:
                if (
                    self.max_policy_evaluations is not None
                    and self._policy_evaluations_started + len(policies)
                    > self.max_policy_evaluations
                ):
                    raise RuntimeError("MCP pilot policy-evaluation budget is exhausted")
                self._policy_evaluations_started += len(policies)
                work = Path(
                    tempfile.mkdtemp(prefix=f"{request_digest[:16]}-", dir=self.work_root)
                )
                started = time.perf_counter()
                manifest = self._write_workload(work / "workload.jsonl", cell)
                if not isinstance(manifest, Mapping):
                    raise ValueError("workload writer must return a manifest object")
                workload_sha256 = _sha256(
                    manifest.get("sha256"), "workload manifest sha256"
                )
                request_count = manifest.get("request_count")
                if (
                    isinstance(request_count, bool)
                    or not isinstance(request_count, int)
                    or request_count != REQUESTS_PER_WORKLOAD
                ):
                    raise ValueError("workload writer must produce exactly 64 requests")
                workload_path = work / "workload.jsonl"
                if _file_sha256(workload_path) != workload_sha256:
                    raise ValueError("native workload differs from its manifest digest")
                raw_workload = _publish_native_artifact(
                    workload_path,
                    kind="workload_jsonl",
                    public_root=self.public_root,
                )
                measurements: list[dict[str, Any]] = []
                for policy_id in policies:
                    _, policy = _canonical_policy(policy_id)
                    raw = self._run_policy(
                        engine=self.runtime.engine,
                        image=self.runtime.image,
                        source=self.runtime.source,
                        work=work,
                        python_deps=self.runtime.python_deps,
                        policy=policy,
                        workload_sha256=workload_sha256,
                        isolate_home=True,
                    )
                    measurements.append(
                        _validated_policy_result(
                            raw,
                            policy_id=policy_id,
                            expected_policy=policy,
                            workload_sha256=workload_sha256,
                            pins=self._pins,
                            work=work,
                            public_root=self.public_root,
                        )
                    )
                body: dict[str, Any] = {
                    "schema_version": PILOT_RESULT_VERSION,
                    "request_digest": request_digest,
                    "elapsed_seconds": time.perf_counter() - started,
                    "raw_workload": raw_workload,
                    "measurements": measurements,
                    "provenance": {
                        "llmservingsim_tag": self._pins["llmservingsim"]["tag"],
                        "llmservingsim_commit": self._pins["llmservingsim"]["commit"],
                        "container_manifest_digest": self._pins["container"][
                            "manifest_digest"
                        ],
                        "workload_sha256": workload_sha256,
                    },
                }
                result = {**body, "result_digest": _digest(body)}
                result = _validate_result(
                    result,
                    request_digest=request_digest,
                    policy_ids=policies,
                    pins=self._pins,
                    public_root=self.public_root,
                )
                _write_once(cache_path, result)
            self._append_trace("run_experiment", request, result)
            return result


def build_mcp_server(facade: ServingSimPilot) -> Any:
    """Build a FastMCP server exposing exactly the two pilot tools."""

    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "the MCP extra is required; run with `uv run --extra mcp`"
        ) from error
    server = FastMCP(
        "llmservingsim_mcp_pilot",
        instructions=(
            "Call lab_status to inspect the fixed vocabulary, then use run_experiment. "
            "Each experiment is synchronous and evaluates all selected policies on one "
            "matched 64-request workload. Results include summary conveniences plus "
            "content-addressed, byte-for-byte native workload, request, and aggregate "
            "energy artifacts for independent local analysis."
        ),
        log_level="WARNING",
    )
    read_only = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    mutation = ToolAnnotations(
        readOnlyHint=False, destructiveHint=True, openWorldHint=False
    )
    server.tool(
        title="Get live LLMServingSim lab status",
        annotations=read_only,
        structured_output=True,
    )(facade.lab_status)
    server.tool(
        title="Run one matched LLMServingSim experiment",
        annotations=mutation,
        structured_output=True,
    )(facade.run_experiment)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve the minimal live LLMServingSim pilot over MCP stdio"
    )
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument(
        "--engine", choices=("singularity", "apptainer"), default="singularity"
    )
    parser.add_argument("--max-experiments", type=int)
    parser.add_argument("--max-policy-evaluations", type=int)
    arguments = parser.parse_args(argv)
    runtime = PilotRuntime.staged(arguments.runtime_root, engine=arguments.engine)
    facade = ServingSimPilot(
        run_root=arguments.run_root,
        runtime=runtime,
        trace_path=arguments.trace,
        max_experiments=arguments.max_experiments,
        max_policy_evaluations=arguments.max_policy_evaluations,
    )
    build_mcp_server(facade).run(transport="stdio")
    return 0


__all__ = [
    "PILOT_ARTIFACT_VERSION",
    "PILOT_REQUEST_VERSION",
    "PILOT_RESULT_VERSION",
    "PILOT_STATUS_VERSION",
    "PILOT_TRACE_VERSION",
    "PilotRuntime",
    "ServingSimPilot",
    "build_mcp_server",
    "main",
    "require_scratch_root",
    "verify_trace",
]
