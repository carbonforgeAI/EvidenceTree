"""Verify the one minimal authenticated Codex call made before bank generation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .budget import load_verified_ledger
from .pins import sha256_file

SCHEMA_VERSION = "evidencetree.servingsim-authenticated-probe.v1"
SENTINEL = "EVIDENCETREE_AUTH_PROBE_OK"


def _final_message(output: str) -> str | None:
    messages = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if (
            event.get("type") == "item.completed"
            and isinstance(item, dict)
            and item.get("type") == "agent_message"
            and isinstance(item.get("text"), str)
        ):
            messages.append(item["text"])
    return messages[-1] if messages else None


def finalize(log_path: Path, output_path: Path) -> dict[str, Any]:
    log = json.loads(log_path.read_text(encoding="utf-8"))
    if log.get("schema_version") != "evidencetree.codex-job-log.v1":
        raise ValueError("authenticated Codex probe log has an invalid schema")
    if log.get("stage") != "smoke" or log.get("episode_id") != (
        "authenticated-compute-probe"
    ):
        raise ValueError("authenticated Codex probe used the wrong budget admission")
    if log.get("return_code") != 0:
        raise RuntimeError("authenticated Codex probe failed")
    final_message = _final_message(str(log.get("output_redacted", "")))
    if final_message != SENTINEL:
        raise ValueError("authenticated Codex probe lacks the exact final sentinel")
    report = {
        "schema_version": SCHEMA_VERSION,
        "model": "gpt-5.6-terra",
        "reasoning_effort": "high",
        "codex_log_sha256": sha256_file(log_path),
        "passed": True,
    }
    if output_path.exists():
        if json.loads(output_path.read_text(encoding="utf-8")) != report:
            raise ValueError("existing authenticated-probe marker differs")
        return report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(report, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
    return report


def verify(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if set(report) != {
        "schema_version",
        "model",
        "reasoning_effort",
        "codex_log_sha256",
        "passed",
    }:
        raise ValueError("authenticated-probe marker has an invalid shape")
    if report != {
        **report,
        "schema_version": SCHEMA_VERSION,
        "model": "gpt-5.6-terra",
        "reasoning_effort": "high",
        "passed": True,
    }:
        raise ValueError("authenticated-probe marker has invalid fixed fields")
    digest = report["codex_log_sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("authenticated-probe marker lacks a log digest")
    return report


def recover(
    *, log_path: Path, ledger_path: Path, output_path: Path
) -> dict[str, Any]:
    """Finalize a completed paid probe without admitting a second model call."""

    ledger = load_verified_ledger(ledger_path)
    allocation = ledger["stages"]["smoke"]["allocations"].get(
        "authenticated-compute-probe"
    )
    if allocation != {
        "reserved_usd": "0.25",
        "settled_usd": "0.25",
        "state": "settled",
    }:
        raise RuntimeError("authenticated probe recovery requires its settled allocation")
    return finalize(log_path, output_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("finalize")
    create.add_argument("--log", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    check = subparsers.add_parser("verify")
    check.add_argument("--attestation", type=Path, required=True)
    recovery = subparsers.add_parser("recover")
    recovery.add_argument("--log", type=Path, required=True)
    recovery.add_argument("--ledger", type=Path, required=True)
    recovery.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "finalize":
        result = finalize(args.log.resolve(), args.output.resolve())
    elif args.command == "recover":
        result = recover(
            log_path=args.log.resolve(),
            ledger_path=args.ledger.resolve(),
            output_path=args.output.resolve(),
        )
    else:
        result = verify(args.attestation.resolve())
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
