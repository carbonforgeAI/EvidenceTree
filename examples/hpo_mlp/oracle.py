"""Ground-truth oracle: the (configuration x seed) validation-accuracy matrix.

Truth never enters the policy. It is computed after a sweep on a seed
namespace disjoint from every pilot and confirmation stream, and it estimates
exactly the estimand each claim declares: for a pair, the mean over seeds of
``clip(accuracy(candidate, s) - accuracy(incumbent, s))``. Because one
evaluation of a configuration under a seed is shared by every pair that
contains it, the whole grid costs ``SPACE_SIZE x seeds`` trainings rather than
one pool per pair.

Usage:
    python oracle.py --dataset iris --seeds 500 --workers 7
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from . import mlp, provider, space
except ImportError:  # direct script execution
    import mlp
    import provider
    import space

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE / "runs"


def oracle_seeds(dataset: str, count: int) -> np.ndarray:
    return np.array(
        [
            provider.observation_seed(provider.ORACLE_NAMESPACE, 0, dataset, "oracle", s)
            for s in range(count)
        ],
        dtype=np.uint64,
    )


def oracle_path(dataset: str, directory: Path = DEFAULT_DIR) -> Path:
    return directory / f"oracle-{dataset}.npz"


def _row(args: tuple[str, int, tuple[int, ...]]) -> tuple[int, list[float]]:
    dataset_name, code, seeds = args
    dataset = mlp.load(dataset_name)
    return code, [mlp.accuracy(dataset, code, int(seed)) for seed in seeds]


def compute(dataset: str, seeds: int, workers: int, *, verbose: bool = True) -> dict:
    seed_values = oracle_seeds(dataset, seeds)
    matrix = np.full((space.SPACE_SIZE, seeds), np.nan, dtype=np.float32)
    tasks = [
        (dataset, code, tuple(int(s) for s in seed_values))
        for code in range(space.SPACE_SIZE)
    ]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (code, row) in enumerate(pool.map(_row, tasks, chunksize=4), start=1):
            matrix[code] = row
            if verbose and done % 100 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"{dataset}: {done}/{space.SPACE_SIZE} configs, {elapsed:.0f}s",
                    flush=True,
                )
    return {
        "dataset": dataset,
        "namespace": provider.ORACLE_NAMESPACE,
        "seeds": seed_values,
        "accuracy": matrix,
        "seconds": np.float64(time.perf_counter() - started),
    }


@dataclass(frozen=True)
class Oracle:
    dataset: str
    seeds: np.ndarray
    accuracy: np.ndarray  # (SPACE_SIZE, seeds)

    @classmethod
    def load(cls, dataset: str, directory: Path = DEFAULT_DIR) -> Oracle:
        with np.load(oracle_path(dataset, directory)) as raw:
            return cls(
                str(raw["dataset"]), raw["seeds"], raw["accuracy"].astype(np.float64)
            )

    @property
    def draws(self) -> int:
        return int(self.accuracy.shape[1])

    def marginal(self, code: int) -> float:
        return float(self.accuracy[code].mean())

    def marginal_se(self, code: int) -> float:
        return float(self.accuracy[code].std(ddof=1) / math.sqrt(self.draws))

    def best_marginal(self) -> tuple[int, float]:
        means = self.accuracy.mean(axis=1)
        code = int(means.argmax())
        return code, float(means[code])

    def pair(self, incumbent: int, candidate: int) -> dict[str, float]:
        """The claimed estimand and its uncertainty for one improvement claim."""

        raw = self.accuracy[candidate] - self.accuracy[incumbent]
        clipped = np.clip(raw, *provider.BOUNDS)
        n = clipped.size
        return {
            "gap": float(clipped.mean()),
            "gap_se": float(clipped.std(ddof=1) / math.sqrt(n)),
            "unclipped_gap": float(raw.mean()),
            "clip_rate": float((np.abs(raw) > provider.BOUNDS[1]).mean()),
            "observation_sd": float(clipped.std(ddof=1)),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=mlp.DATASETS, required=True)
    parser.add_argument("--seeds", type=int, default=500)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    target = oracle_path(args.dataset, args.directory)
    if target.exists() and not args.force:
        print(f"{target} exists; use --force to recompute")
        return 0
    payload = compute(args.dataset, args.seeds, args.workers)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    print(f"wrote {target} in {float(payload['seconds']):.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
