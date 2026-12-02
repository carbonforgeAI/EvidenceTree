"""Usage aggregation must match the shape the call-audit writer produces.

``_aggregate_usage`` once read token fields from the top of each call-audit
record's ``usage`` value, but the writer stores a wrapper there (pricing
metadata, nominal cost, and a nested ``usage`` object holding the token counts).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)


def _synthetic_record(
    *, turn_index: int, tokens: dict[str, int], cost_usd: float
) -> dict[str, Any]:
    """Return a call-audit record with the writer's ``usage`` wrapper shape."""

    return {
        "schema_version": "evidencetree.llmservingsim-two-turn-model-call.v1",
        "sequence": turn_index,
        "turn_index": turn_index,
        "model": "example-model",
        "reasoning_effort": "medium",
        "return_code": 0,
        "usage": {
            "schema_version": "evidencetree.llmservingsim-model-usage.v1",
            "model": "example-model",
            "codex_turns": 1,
            "estimate_not_billing_enforcement": True,
            "nominal_estimated_api_cost_usd": cost_usd,
            "pricing": {
                "currency": "USD",
                "unit": "per_million_tokens",
                "uncached_input_tokens": 1.0,
                "cached_input_tokens": 0.1,
                "output_tokens_including_reasoning": 8.0,
                "reasoning_tokens_double_charged": False,
            },
            "usage": dict(tokens),
        },
    }


RECORDS = [
    _synthetic_record(
        turn_index=1,
        tokens={
            "input_tokens": 120_000,
            "cached_input_tokens": 100_000,
            "output_tokens": 3_000,
            "reasoning_output_tokens": 700,
        },
        cost_usd=0.054,
    ),
    _synthetic_record(
        turn_index=2,
        tokens={
            "input_tokens": 80_000,
            "cached_input_tokens": 60_000,
            "output_tokens": 2_000,
            "reasoning_output_tokens": 400,
        },
        cost_usd=0.042,
    ),
]


def _load_runner() -> types.ModuleType:
    path = (
        REPOSITORY_ROOT / "slurm" / "llmservingsim_mcp_pilot" / "run_two_turn_fallback.py"
    )
    spec = importlib.util.spec_from_file_location("two_turn_runner_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_aggregate_usage_reads_the_writer_wrapper_shape() -> None:
    runner = _load_runner()
    records = RECORDS
    assert len(records) == 2
    for record in records:
        wrapper = record["usage"]
        assert set(wrapper["usage"]) == set(TOKEN_FIELDS)
    aggregated = runner._aggregate_usage(records)
    expected_tokens = {
        field: sum(int(record["usage"]["usage"][field]) for record in records)
        for field in TOKEN_FIELDS
    }
    assert aggregated["usage"] == expected_tokens
    assert aggregated["codex_turns"] == 2
    expected_cost = sum(
        float(record["usage"]["nominal_estimated_api_cost_usd"]) for record in records
    )
    assert abs(aggregated["nominal_estimated_api_cost_usd"] - expected_cost) < 1e-9
    assert aggregated["usage"]["input_tokens"] > 0
