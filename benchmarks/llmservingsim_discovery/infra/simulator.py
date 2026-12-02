"""Construct, run, and summarize one pinned LLMServingSim policy."""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .pins import INFRA_ROOT, load_pins, sha256_file
from .secret_safety import assert_secret_absent, safe_subprocess_environment


def simulator_arguments(policy: dict[str, Any]) -> list[str]:
    required = {
        "id",
        "prefix_caching",
        "max_num_seqs",
        "max_num_batched_tokens",
        "chunked_prefill",
    }
    if set(policy) != required:
        raise ValueError(f"policy fields must be exactly {sorted(required)}")
    policy_id = policy["id"]
    if not isinstance(policy_id, str) or re.fullmatch(
        r"[a-z][a-z0-9_]*", policy_id
    ) is None:
        raise ValueError("policy id must be one lowercase path-safe name")
    if not isinstance(policy["prefix_caching"], bool) or not isinstance(
        policy["chunked_prefill"], bool
    ):
        raise ValueError("policy cache and chunked-prefill values must be booleans")
    for key in ("max_num_seqs", "max_num_batched_tokens"):
        if (
            isinstance(policy[key], bool)
            or not isinstance(policy[key], int)
            or policy[key] < 1
        ):
            raise ValueError(f"policy {key} must be a positive integer")
    cache_flag = (
        "--enable-prefix-caching"
        if policy["prefix_caching"]
        else "--no-enable-prefix-caching"
    )
    chunk_flag = (
        "--enable-chunked-prefill"
        if policy["chunked_prefill"]
        else "--no-enable-chunked-prefill"
    )
    return [
        "--cluster-config",
        "evidencetree-infra/configs/single_node_power_instance.json",
        "--dataset",
        "bank-work/workload.jsonl",
        "--output",
        # v1.1.0 runs from /workspace/astra-sim and unconditionally prepends
        # ``../`` in Scheduler.save_output.  A repository-relative argument
        # therefore resolves inside the task-local /workspace/bank-work bind.
        f"bank-work/{policy_id}/requests.csv",
        "--num-reqs",
        "64",
        "--max-num-seqs",
        str(policy["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(policy["max_num_batched_tokens"]),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--request-routing-policy",
        "LOAD",
        "--expert-routing-policy",
        "BALANCED",
        "--enable-block-copy",
        cache_flag,
        chunk_flag,
        "--log-level",
        "WARNING",
    ]


def container_command(
    *,
    engine: str,
    image: Path,
    source: Path,
    work: Path,
    python_deps: Path,
    policy: dict[str, Any],
    isolate_home: bool = False,
) -> list[str]:
    arguments = simulator_arguments(policy)
    command = [
        engine,
        "exec",
        "--cleanenv",
    ]
    if isolate_home:
        command.append("--no-home")
    # A task-local staged copy of the infra directory keeps network
    # filesystems out of the container entirely; an NFS read stalling inside
    # the container leaves the process in uninterruptible sleep, where no
    # timeout can reach it.
    infra_bind = Path(
        os.environ.get("EVIDENCETREE_CONTAINER_INFRA") or INFRA_ROOT
    )
    return [
        *command,
        "--pwd",
        "/workspace",
        "--bind",
        f"{source.resolve()}:/workspace",
        "--bind",
        f"{work.resolve()}:/workspace/bank-work",
        "--bind",
        f"{infra_bind.resolve()}:/workspace/evidencetree-infra:ro",
        "--bind",
        f"{python_deps.resolve()}:/runtime/python:ro",
        "--env",
        "PYTHONPATH=/runtime/python:/workspace",
        str(image.resolve()),
        "python3",
        "/workspace/evidencetree-infra/exact_power_runner.py",
        "--repo-root",
        "/workspace",
        "--power-json",
        f"/workspace/bank-work/{policy['id']}/power.json",
        "--",
        *arguments,
    ]


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot take a quantile of an empty sequence")
    ordered = sorted(values)
    # Protocol definition: nearest-rank percentile, shared with RawRunReceipt.
    # For p in (0, 1], rank is ceil(p*n), using one-based indexing.
    if not 0 < probability <= 1:
        raise ValueError("quantile probability must be in (0, 1]")
    return ordered[math.ceil(probability * len(ordered)) - 1]


def summarize_requests(csv_path: Path, energy_path: Path) -> dict[str, Any]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("simulator request CSV is empty")
    required = {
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
    }
    if not required.issubset(rows[0]):
        missing = sorted(required - rows[0].keys())
        raise ValueError(f"simulator request CSV lacks columns {missing}")
    request_ids = [(row["instance id"], row["request id"]) for row in rows]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("simulator request CSV contains duplicate request IDs")

    def numbers(field: str) -> list[float]:
        try:
            values = [float(row[field]) for row in rows]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid {field} value in simulator request CSV") from error
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError(f"non-finite or negative {field} value in request CSV")
        return values

    arrivals = numbers("arrival")
    ends = numbers("end_time")
    latencies = numbers("latency")
    ttft = numbers("TTFT")
    tpot = numbers("TPOT")
    power = json.loads(energy_path.read_text(encoding="utf-8"))
    if power.get("schema_version") != "evidencetree.llmservingsim-exact-energy.v1":
        raise ValueError("exact-energy JSON has the wrong schema")
    energy_j = float(power["energy_j"])
    if not math.isfinite(energy_j) or energy_j <= 0:
        raise ValueError("exact-energy JSON has an invalid energy_j")
    elapsed_ns = max(ends) - min(arrivals)
    if elapsed_ns <= 0:
        raise ValueError("simulated interval is not positive")
    count = len(rows)
    return {
        "completed_requests": count,
        "total_energy_j": energy_j,
        "energy_per_request_j": energy_j / count,
        "simulated_makespan_s": elapsed_ns / 1_000_000_000,
        "throughput_requests_per_s": count / (elapsed_ns / 1_000_000_000),
        "p95_latency_ms": _quantile(latencies, 0.95) / 1_000_000,
        "p95_ttft_ms": _quantile(ttft, 0.95) / 1_000_000,
        "p95_tpot_ms": _quantile(tpot, 0.95) / 1_000_000,
    }


SIMULATOR_RUN_TIMEOUT_SECONDS = 420


def run_policy(
    *,
    engine: str,
    image: Path,
    source: Path,
    work: Path,
    python_deps: Path,
    policy: dict[str, Any],
    workload_sha256: str,
    isolate_home: bool = False,
) -> dict[str, Any]:
    # Validate the complete policy before using its ID to create a host path.
    simulator_arguments(policy)
    policy_dir = work / policy["id"]
    policy_dir.mkdir(parents=True, exist_ok=False)
    command = container_command(
        engine=engine,
        image=image,
        source=source,
        work=work,
        python_deps=python_deps,
        policy=policy,
        isolate_home=isolate_home,
    )
    assert_secret_absent(command, ())
    stdout_path = policy_dir / "stdout.log"
    stderr_path = policy_dir / "stderr.log"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        environment = safe_subprocess_environment()
        if isolate_home:
            environment.pop("HOME", None)
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env=environment,
        )
        try:
            returncode = process.wait(timeout=SIMULATOR_RUN_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            # A hung container must fail the call cleanly instead of blocking
            # the facade forever. A child stuck in uninterruptible sleep can
            # survive SIGKILL, so the reap itself is bounded and the process
            # is abandoned to the job cgroup rather than awaited.
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=30)
            shutil.rmtree(policy_dir, ignore_errors=True)
            raise RuntimeError(
                "LLMServingSim run exceeded "
                f"{SIMULATOR_RUN_TIMEOUT_SECONDS} seconds and was killed; "
                "the run left no result and may be retried"
            ) from None
        completed = subprocess.CompletedProcess(command, returncode)
    if completed.returncode != 0:
        tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(
            f"LLMServingSim failed with exit {completed.returncode}:\n{tail}"
        )
    requests = policy_dir / "requests.csv"
    power = policy_dir / "power.json"
    if not requests.is_file() or not power.is_file():
        raise RuntimeError("simulator completed without requests.csv or exact power.json")
    metrics = summarize_requests(requests, power)
    pins = load_pins()
    result = {
        "schema_version": "evidencetree.llmservingsim-policy-result.v1",
        "policy": policy,
        "simulator": {
            "tag": pins["llmservingsim"]["tag"],
            "commit": pins["llmservingsim"]["commit"],
            "container_manifest_digest": pins["container"]["manifest_digest"],
        },
        "workload_sha256": workload_sha256,
        "command": simulator_arguments(policy),
        "metrics": metrics,
        "artifacts": {
            "requests.csv": sha256_file(requests),
            "power.json": sha256_file(power),
            "stdout.log": sha256_file(stdout_path),
            "stderr.log": sha256_file(stderr_path),
        },
    }
    result_path = policy_dir / "result.json"
    result_path.write_text(
        json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return result
