"""Audited Codex usage and a clearly labeled API-cost estimate."""

from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from .storage import file_sha256

MODEL = "gpt-5.6-terra"
CONTEXT_WINDOW_TOKENS = 196_608
AUTO_COMPACT_LIMIT_TOKENS = 163_840
LONG_CONTEXT_SURCHARGE_THRESHOLD_TOKENS = 272_000
PRICING_VERIFIED_AT_UTC = "2026-08-24T00:00:00+00:00"
PRICING_SOURCE_URL = "https://developers.openai.com/api/docs/models/gpt-5.6-terra"
PRICE_PER_MILLION_USD = {
    "uncached_input_tokens": Decimal("2.00"),
    "cached_input_tokens": Decimal("0.20"),
    "output_tokens_including_reasoning": Decimal("12.00"),
}
NOMINAL_ESTIMATE_CAVEAT = (
    "the preregistered 196608-token context window and 163840-token compaction "
    "limit stay below the greater-than-272000-token per-request surcharge, but "
    "turn.completed does not expose cache writes; the base-rate estimate can "
    "therefore understate cache-write charges"
)
USAGE_SCHEMA_VERSION = "evidencetree.llmservingsim-model-usage.v1"
_TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)


def _usage(raw: object) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        raise ValueError("completed Codex turn lacks a usage object")
    result: dict[str, int] = {}
    for field in _TOKEN_FIELDS:
        value = raw.get(field, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Codex usage {field} must be a nonnegative integer")
        result[field] = value
    if result["cached_input_tokens"] > result["input_tokens"]:
        raise ValueError("cached input tokens cannot exceed total input tokens")
    if result["reasoning_output_tokens"] > result["output_tokens"]:
        raise ValueError("reasoning tokens cannot exceed total output tokens")
    return result


def nominal_estimated_cost_usd(usage: Mapping[str, int]) -> float:
    """Apply base rates without double-charging cached or reasoning tokens."""

    values = _usage(usage)
    uncached = values["input_tokens"] - values["cached_input_tokens"]
    numerator = (
        Decimal(uncached) * PRICE_PER_MILLION_USD["uncached_input_tokens"]
        + Decimal(values["cached_input_tokens"])
        * PRICE_PER_MILLION_USD["cached_input_tokens"]
        + Decimal(values["output_tokens"])
        * PRICE_PER_MILLION_USD["output_tokens_including_reasoning"]
    )
    return float(numerator / Decimal(1_000_000))


def build_usage_record(
    usage: Mapping[str, int], *, codex_transcript_sha256: str
) -> dict[str, Any]:
    """Build the canonical one-turn record from already parsed token counts."""

    values = _usage(usage)
    record = {
        "schema_version": USAGE_SCHEMA_VERSION,
        "model": MODEL,
        "codex_turns": 1,
        "context_policy": {
            "context_window_tokens": CONTEXT_WINDOW_TOKENS,
            "auto_compact_limit_tokens": AUTO_COMPACT_LIMIT_TOKENS,
            "below_long_context_surcharge_threshold": True,
        },
        "usage": values,
        "pricing": {
            "currency": "USD",
            "unit": "per_million_tokens",
            "uncached_input_tokens": 2.0,
            "cached_input_tokens": 0.2,
            "output_tokens_including_reasoning": 12.0,
            "reasoning_tokens_double_charged": False,
            "long_context_threshold_tokens_per_request": (
                LONG_CONTEXT_SURCHARGE_THRESHOLD_TOKENS
            ),
            "long_context_input_multiplier": 2.0,
            "long_context_output_multiplier": 1.5,
            "cache_write_input_multiplier": 1.25,
            "source_url": PRICING_SOURCE_URL,
            "verified_at_utc": PRICING_VERIFIED_AT_UTC,
        },
        "nominal_estimated_api_cost_usd": nominal_estimated_cost_usd(values),
        "nominal_estimate_caveat": NOMINAL_ESTIMATE_CAVEAT,
        "estimate_not_billing_enforcement": True,
        "authorization_ledger_policy": (
            "the separate ledger authorizes a launch and conservatively settles the "
            "full reservation; it does not observe or enforce provider billing"
        ),
        "codex_transcript_sha256": codex_transcript_sha256,
    }
    return validate_usage_record(record)


def parse_codex_usage(path: str | Path) -> dict[str, Any]:
    """Require exactly one completed Codex turn in one episode transcript."""

    transcript = Path(path).resolve()
    completed: list[dict[str, int]] = []
    for line_number, line in enumerate(
        transcript.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Codex transcript line {line_number} is not JSON"
            ) from error
        if not isinstance(event, dict):
            raise ValueError("Codex transcript events must be JSON objects")
        event_type = event.get("type") or event.get("method")
        if event_type not in {"turn.completed", "turn/completed"}:
            continue
        raw_usage = event.get("usage")
        params = event.get("params")
        if raw_usage is None and isinstance(params, Mapping):
            raw_usage = params.get("usage")
        completed.append(_usage(raw_usage))
    if len(completed) != 1:
        raise ValueError(
            "each episode must contain exactly one completed Codex model turn"
        )
    usage = completed[0]
    return build_usage_record(
        usage, codex_transcript_sha256=file_sha256(transcript)
    )


def validate_usage_record(raw: object) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("model usage record must be an object")
    expected = {
        "schema_version",
        "model",
        "codex_turns",
        "context_policy",
        "usage",
        "pricing",
        "nominal_estimated_api_cost_usd",
        "nominal_estimate_caveat",
        "estimate_not_billing_enforcement",
        "authorization_ledger_policy",
        "codex_transcript_sha256",
    }
    if (
        set(raw) != expected
        or raw["schema_version"] != USAGE_SCHEMA_VERSION
        or raw["model"] != MODEL
        or raw["codex_turns"] != 1
        or raw["context_policy"]
        != {
            "context_window_tokens": CONTEXT_WINDOW_TOKENS,
            "auto_compact_limit_tokens": AUTO_COMPACT_LIMIT_TOKENS,
            "below_long_context_surcharge_threshold": True,
        }
        or raw["estimate_not_billing_enforcement"] is not True
        or raw["nominal_estimate_caveat"] != NOMINAL_ESTIMATE_CAVEAT
    ):
        raise ValueError("model usage record has an invalid shape or fixed policy")
    usage = _usage(raw["usage"])
    expected_pricing = {
        "currency": "USD",
        "unit": "per_million_tokens",
        "uncached_input_tokens": 2.0,
        "cached_input_tokens": 0.2,
        "output_tokens_including_reasoning": 12.0,
        "reasoning_tokens_double_charged": False,
        "long_context_threshold_tokens_per_request": (
            LONG_CONTEXT_SURCHARGE_THRESHOLD_TOKENS
        ),
        "long_context_input_multiplier": 2.0,
        "long_context_output_multiplier": 1.5,
        "cache_write_input_multiplier": 1.25,
        "source_url": PRICING_SOURCE_URL,
        "verified_at_utc": PRICING_VERIFIED_AT_UTC,
    }
    if raw["pricing"] != expected_pricing:
        raise ValueError("model usage record changes the frozen price estimate")
    if raw["nominal_estimated_api_cost_usd"] != nominal_estimated_cost_usd(usage):
        raise ValueError("model usage record cost does not recompute")
    digest = raw["codex_transcript_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("model usage record lacks its source transcript digest")
    return raw
