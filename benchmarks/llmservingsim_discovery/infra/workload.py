"""Deterministic workload blocks for the paired simulator bank."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pins import load_campaign, sha256_file


@dataclass(frozen=True)
class Cell:
    index: int
    prefix_reuse: str
    arrivals: str
    request_mix: str
    realization: int

    @property
    def cell_id(self) -> str:
        return f"cell-{self.index:02d}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "cell_id": self.cell_id,
            "prefix_reuse": self.prefix_reuse,
            "arrivals": self.arrivals,
            "request_mix": self.request_mix,
            "realization": self.realization,
        }


def cells(campaign: dict[str, Any] | None = None) -> Iterator[Cell]:
    """Yield the 32 cells in the stable Slurm-array order.

    Realization varies fastest, followed by request mix, arrivals, and prefix
    reuse.  The explicit order makes ``SLURM_ARRAY_TASK_ID`` part of the frozen
    protocol rather than an incidental implementation detail.
    """

    campaign = campaign or load_campaign()
    factors = campaign["bank"]["factors"]
    index = 0
    for prefix_reuse in factors["prefix_reuse"]:
        for arrivals in factors["arrivals"]:
            for request_mix in factors["request_mix"]:
                for realization in factors["realization"]:
                    yield Cell(index, prefix_reuse, arrivals, request_mix, realization)
                    index += 1


def cell_for_index(index: int, campaign: dict[str, Any] | None = None) -> Cell:
    available = list(cells(campaign))
    if isinstance(index, bool) or not 0 <= index < len(available):
        raise ValueError(f"cell index must be in [0, {len(available) - 1}]")
    return available[index]


def _arrival_times(cell: Cell, count: int, rng: random.Random) -> list[int]:
    if cell.arrivals == "sparse":
        # Mean 0.20 s between arrivals. Exponential gaps avoid a perfectly
        # periodic workload while keeping every realization deterministic.
        current = 0.0
        values: list[int] = []
        for _ in range(count):
            current += rng.expovariate(5.0)
            values.append(round(current * 1_000_000_000))
        return values
    if cell.arrivals == "bursty":
        # Eight-request bursts separated by 0.20 s, with sub-millisecond jitter
        # inside a burst. This deliberately creates batching pressure.
        values = []
        for request_id in range(count):
            burst, position = divmod(request_id, 8)
            seconds = burst * 0.20 + position * 0.00035 + rng.random() * 0.00005
            values.append(round(seconds * 1_000_000_000))
        return values
    raise ValueError(f"unknown arrivals factor: {cell.arrivals}")


def _lengths(cell: Cell, rng: random.Random) -> tuple[int, int]:
    if cell.request_mix == "prefill_heavy":
        return rng.choice((768, 1024, 1280)), rng.choice((64, 96, 128))
    if cell.request_mix == "decode_heavy":
        return rng.choice((128, 192, 256)), rng.choice((384, 512, 640))
    raise ValueError(f"unknown request-mix factor: {cell.request_mix}")


def records_for_cell(
    cell: Cell, campaign: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    campaign = campaign or load_campaign()
    count = int(campaign["bank"]["requests_per_workload"])
    rng = random.Random(0xE71D_0000 + cell.index)
    arrivals = _arrival_times(cell, count, rng)
    # Token IDs need not come from a tokenizer; LLMServingSim uses them only for
    # equality-based prefix hashing. Keep shared and private namespaces apart.
    # Long enough to realize the declared 75% reuse even for the largest
    # prefill-heavy request (1,280 tokens).
    shared_prefix = list(range(1, 2049))
    records: list[dict[str, Any]] = []
    for request_id, arrival in enumerate(arrivals):
        input_toks, output_toks = _lengths(cell, rng)
        if cell.prefix_reuse == "high":
            prefix_len = int(math.floor(input_toks * 0.75 / 16) * 16)
            private_len = input_toks - prefix_len
            private_start = 1_000_000 + cell.index * 1_000_000 + request_id * 10_000
            input_ids = shared_prefix[:prefix_len] + list(
                range(private_start, private_start + private_len)
            )
        elif cell.prefix_reuse == "none":
            private_start = 100_000_000 + cell.index * 1_000_000 + request_id * 10_000
            input_ids = list(range(private_start, private_start + input_toks))
        else:
            raise ValueError(f"unknown prefix-reuse factor: {cell.prefix_reuse}")
        output_start = 900_000_000 + cell.index * 1_000_000 + request_id * 10_000
        output_ids = list(range(output_start, output_start + output_toks))
        if len(input_ids) != input_toks or len(output_ids) != output_toks:
            raise AssertionError("workload token arrays do not match declared lengths")
        records.append(
            {
                "input_toks": input_toks,
                "output_toks": output_toks,
                "arrival_time_ns": arrival,
                "input_tok_ids": input_ids,
                "output_tok_ids": output_ids,
            }
        )
    return records


def write_workload(path: Path, cell: Cell) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = records_for_cell(cell)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return {
        "schema_version": "evidencetree.llmservingsim-workload.v1",
        "cell": cell.to_dict(),
        "request_count": len(records),
        "sha256": sha256_file(path),
    }
