"""Matched-seed sweep over datasets and arms; appends ``<logdir>/episodes.jsonl``.

Every (dataset, arm) cell runs the same seed range on identical seed streams.
The first ``--traced`` seeds of each verifiable arm additionally run through
the EvidenceTree service, pass a strict replay audit, and must reproduce the
memory-lane claim ledger record for record. The sweep is resumable: episodes
already present in ``episodes.jsonl`` are skipped. Ground truth is joined
afterwards by ``report.py`` from the oracle matrix.

Usage:
    python sweep.py --seeds 25 --logdir runs/pilot
    python sweep.py --seeds 150 --datasets iris --logdir runs/full
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from . import demo, mlp
except ImportError:  # direct script execution
    import demo
    import mlp

from evidence_tree.events import utc_now, write_json_atomic
from evidence_tree.replay import verify_run

HERE = Path(__file__).resolve().parent


def episode_key(dataset: str, arm: str, seed: int) -> str:
    return f"{dataset}/{arm}/{seed}"


def _memory_matches(traced: demo.EpisodeResult, memory: demo.EpisodeResult) -> bool:
    if len(traced.claims) != len(memory.claims) or traced.path != memory.path:
        return False
    for a, b in zip(traced.claims, memory.claims, strict=True):
        if (a.incumbent, a.candidate, a.observations, a.supported) != (
            b.incumbent,
            b.candidate,
            b.observations,
            b.supported,
        ):
            return False
        if not math.isclose(a.log_e_value, b.log_e_value, rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


def run_one(dataset: str, arm: str, seed: int, traced_dir: Path | None) -> dict[str, Any]:
    memory = demo.run_episode(dataset, arm, seed)
    payload = memory.to_dict()
    payload["lane"] = "memory"
    if traced_dir is not None:
        traced = demo.run_episode(dataset, arm, seed, logdir=traced_dir)
        audit = verify_run(Path(traced.run_dir))
        payload["lane"] = "traced"
        payload["run_id"] = traced.run_id
        payload["run_dir"] = str(Path(traced.run_dir).relative_to(HERE))
        payload["replay_verified"] = bool(audit.get("verified"))
        payload["replay_events"] = audit.get("events")
        payload["memory_match"] = _memory_matches(traced, memory)
        payload["seconds_traced"] = traced.seconds
    return payload


def _task(args: tuple[str, str, int, str | None]) -> dict[str, Any]:
    dataset, arm, seed, traced_dir = args
    return run_one(dataset, arm, seed, Path(traced_dir) if traced_dir else None)


def git_state() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(run("git", "status", "--porcelain", "--", "examples/hpo_mlp", "src")),
    }


def run_sweep(
    seeds: int,
    datasets: list[str],
    arms: list[str],
    logdir: Path,
    traced: int,
    workers: int,
    first_seed: int = 1,
) -> dict[str, Any]:
    logdir.mkdir(parents=True, exist_ok=True)
    episodes_path = logdir / "episodes.jsonl"
    done: set[str] = set()
    if episodes_path.exists():
        # A preempted worker can leave a truncated last line; keep only complete rows.
        kept = []
        for line in episodes_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            kept.append(line)
            done.add(episode_key(row["dataset"], row["arm"], row["seed"]))
        episodes_path.write_text("".join(f"{line}\n" for line in kept))
    tasks = []
    for dataset in datasets:
        for arm in arms:
            for seed in range(first_seed, first_seed + seeds):
                if episode_key(dataset, arm, seed) in done:
                    continue
                is_traced = demo.ARMS[arm].verifiable and seed - first_seed < traced
                traced_dir = str(logdir / "traced") if is_traced else None
                tasks.append((dataset, arm, seed, traced_dir))
    manifest = {
        "created_utc": utc_now(),
        "seeds": seeds,
        "first_seed": first_seed,
        "datasets": datasets,
        "arms": arms,
        "traced": traced,
        "workers": workers,
        "constants": {
            name: getattr(demo, name)
            for name in (
                "ALPHA",
                "DELTA",
                "BOUNDS",
                "TRAINING_BUDGET",
                "CAP",
                "PILOT_DRAWS",
                "TOP_K",
                "MAX_CLAIMS",
                "MIN_CLAIM_CAP",
                "SHA_N",
                "SHA_R0",
                "SHA_ETA",
                "SHA_EXPLORE_SHARE",
            )
        },
        "git": git_state(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "pending_tasks": len(tasks),
        "resumed_episodes": len(done),
    }
    write_json_atomic(logdir / "sweep_manifest.json", manifest)
    print(
        f"{len(tasks)} episodes to run ({len(done)} already done), {workers} workers",
        flush=True,
    )
    started = time.perf_counter()
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool, episodes_path.open("a") as out:
        futures = [pool.submit(_task, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            out.write(json.dumps(row, sort_keys=True) + "\n")
            out.flush()
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                elapsed = time.perf_counter() - started
                rate = elapsed / completed
                print(
                    f"{completed}/{len(tasks)} episodes, {elapsed:.0f}s elapsed, "
                    f"~{rate * (len(tasks) - completed) / 60:.0f} min remaining",
                    flush=True,
                )
    manifest["finished_utc"] = utc_now()
    manifest["seconds"] = time.perf_counter() - started
    write_json_atomic(logdir / "sweep_manifest.json", manifest)
    return manifest


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--datasets", nargs="+", choices=mlp.DATASETS, default=["iris"])
    parser.add_argument(
        "--arms", nargs="+", choices=sorted(demo.ARMS), default=sorted(demo.ARMS)
    )
    parser.add_argument("--traced", type=int, default=3)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--logdir", type=Path, default=HERE / "runs" / "pilot")
    return parser


if __name__ == "__main__":
    args = make_parser().parse_args()
    result = run_sweep(
        args.seeds,
        args.datasets,
        args.arms,
        args.logdir,
        args.traced,
        args.workers,
        args.first_seed,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "constants"}, indent=2))
    sys.exit(0)
