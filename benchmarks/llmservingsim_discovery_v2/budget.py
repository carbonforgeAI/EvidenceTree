"""Locked $8 smoke + $24 full authorization ledger for v2 model calls."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .protocol import validate_operational_gate

LEDGER_SCHEMA_VERSION = "evidencetree.codex-authorization-ledger.v2"
STAGE_LIMITS = {"smoke": Decimal("8"), "full": Decimal("24")}
EPISODE_RESERVATION_USD = Decimal("2")


def _money(value: str | Decimal) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"invalid USD amount: {value!r}") from error
    if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -5:
        raise ValueError("USD amounts must be nonnegative with at most five decimals")
    return amount


def _render(value: Decimal) -> str:
    return format(value, "f")


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    lock = path.with_suffix(path.suffix + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _write_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, sort_keys=True, separators=(",", ":"))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def initial_ledger() -> dict[str, Any]:
    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "episode_reservation_usd": _render(EPISODE_RESERVATION_USD),
        "stages": {
            stage: {
                "limit_usd": _render(limit),
                "locked": stage == "full",
                "allocations": {},
                "authorized_usd": "0",
                "settled_usd": "0",
                "admission_count": 0,
                "smoke_gate_authorization": None if stage == "full" else "not_applicable",
            }
            for stage, limit in STAGE_LIMITS.items()
        },
    }


def _recompute(ledger: dict[str, Any]) -> None:
    for stage in ledger["stages"].values():
        allocations = stage["allocations"].values()
        stage["authorized_usd"] = _render(
            sum((_money(item["reserved_usd"]) for item in allocations), Decimal())
        )
        stage["settled_usd"] = _render(
            sum(
                (
                    _money(item["settled_usd"])
                    for item in allocations
                    if item["settled_usd"] is not None
                ),
                Decimal(),
            )
        )
        stage["admission_count"] = len(stage["allocations"])


def load_verified_ledger(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("v2 authorization ledger has not been initialized")
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if ledger.get("schema_version") != LEDGER_SCHEMA_VERSION:
        raise ValueError("v2 authorization ledger has an incompatible schema")
    if ledger.get("episode_reservation_usd") != _render(EPISODE_RESERVATION_USD):
        raise ValueError("v2 authorization ledger changes the episode reservation")
    for stage_name, limit in STAGE_LIMITS.items():
        stage = ledger.get("stages", {}).get(stage_name)
        if not isinstance(stage, dict) or set(stage) != {
            "limit_usd",
            "locked",
            "allocations",
            "authorized_usd",
            "settled_usd",
            "admission_count",
            "smoke_gate_authorization",
        }:
            raise ValueError(f"v2 ledger lacks a valid {stage_name} stage")
        if stage["limit_usd"] != _render(limit) or not isinstance(
            stage["locked"], bool
        ):
            raise ValueError(f"v2 ledger changes the {stage_name} authorization")
        if not isinstance(stage["allocations"], dict):
            raise ValueError("v2 ledger allocations must be an object")
        for episode_id, allocation in stage["allocations"].items():
            if not isinstance(episode_id, str) or not isinstance(allocation, dict):
                raise ValueError("v2 ledger allocation is malformed")
            if set(allocation) != {"reserved_usd", "settled_usd", "state"}:
                raise ValueError("v2 ledger allocation has an invalid shape")
            reserved = _money(allocation["reserved_usd"])
            if reserved != EPISODE_RESERVATION_USD:
                raise ValueError("v2 episode reservation must remain exactly $2")
            if allocation["state"] == "settled":
                if allocation["settled_usd"] is None or _money(
                    allocation["settled_usd"]
                ) > reserved:
                    raise ValueError("v2 settlement is invalid")
            elif allocation["state"] != "reserved" or allocation["settled_usd"] is not None:
                raise ValueError("v2 allocation state is invalid")
    copy = json.loads(json.dumps(ledger))
    _recompute(copy)
    for stage_name, stage in ledger["stages"].items():
        for field in ("authorized_usd", "settled_usd", "admission_count"):
            if stage[field] != copy["stages"][stage_name][field]:
                raise ValueError(f"v2 ledger has invalid {stage_name} accounting")
        if _money(stage["authorized_usd"]) > _money(stage["limit_usd"]):
            raise ValueError(f"v2 ledger exceeds its {stage_name} limit")
    full = ledger["stages"]["full"]
    if full["locked"] is False:
        authorization = full["smoke_gate_authorization"]
        if not isinstance(authorization, dict) or authorization.get("passed") is not True:
            raise ValueError("unlocked v2 full budget lacks a passing smoke gate")
    return ledger


def init_ledger(path: Path) -> dict[str, Any]:
    expected = initial_ledger()
    with _locked(path):
        if path.exists():
            observed = load_verified_ledger(path)
            if observed != expected and not observed["stages"]["smoke"]["allocations"]:
                raise ValueError("existing empty v2 ledger differs from the frozen budget")
            return observed
        _write_atomic(path, expected)
        return expected


def reserve(path: Path, stage: str, episode_id: str, amount: str) -> dict[str, Any]:
    requested = _money(amount)
    if requested != EPISODE_RESERVATION_USD:
        raise ValueError("every v2 episode reserves exactly $2")
    if stage not in STAGE_LIMITS or not episode_id or len(episode_id) > 128:
        raise ValueError("invalid v2 stage or episode ID")
    with _locked(path):
        ledger = load_verified_ledger(path)
        stage_record = ledger["stages"][stage]
        if stage_record["locked"]:
            raise RuntimeError(f"{stage} campaign budget is still locked")
        if episode_id in stage_record["allocations"]:
            raise RuntimeError(
                "episode was already admitted; paid attempts are never retried"
            )
        if _money(stage_record["authorized_usd"]) + requested > _money(
            stage_record["limit_usd"]
        ):
            raise RuntimeError(f"{stage} v2 authorization budget is exhausted")
        allocation = {
            "reserved_usd": _render(requested),
            "settled_usd": None,
            "state": "reserved",
        }
        stage_record["allocations"][episode_id] = allocation
        _recompute(ledger)
        _write_atomic(path, ledger)
        return allocation


def settle(
    path: Path, stage: str, episode_id: str, *, spent: str | None = None
) -> dict[str, Any]:
    with _locked(path):
        ledger = load_verified_ledger(path)
        allocation = ledger["stages"][stage]["allocations"].get(episode_id)
        if allocation is None:
            raise ValueError("v2 episode has no authorization reservation")
        charged = (
            _money(allocation["reserved_usd"]) if spent is None else _money(spent)
        )
        if charged > _money(allocation["reserved_usd"]):
            raise ValueError("v2 settlement exceeds its reservation")
        if allocation["state"] == "settled":
            if _money(allocation["settled_usd"]) != charged:
                raise ValueError("v2 episode was already settled differently")
            return allocation
        allocation.update({"settled_usd": _render(charged), "state": "settled"})
        _recompute(ledger)
        _write_atomic(path, ledger)
        return allocation


def unlock_full(path: Path, gate_path: Path) -> dict[str, Any]:
    gate = validate_operational_gate(
        json.loads(gate_path.resolve().read_text(encoding="utf-8"))
    )
    if gate["passed"] is not True:
        raise RuntimeError("v2 full budget requires a passing operational gate")
    with _locked(path):
        ledger = load_verified_ledger(path)
        full = ledger["stages"]["full"]
        authorization = {
            "passed": True,
            "gate_sha256": gate["gate_sha256"],
        }
        if full["locked"] is False:
            if full["smoke_gate_authorization"] != authorization:
                raise ValueError("v2 full budget was unlocked by a different gate")
            return ledger
        full["locked"] = False
        full["smoke_gate_authorization"] = authorization
        _write_atomic(path, ledger)
        return ledger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmservingsim-v2-budget")
    parser.add_argument("--ledger", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    reserve_command = commands.add_parser("reserve")
    reserve_command.add_argument("--stage", choices=("smoke", "full"), required=True)
    reserve_command.add_argument("--episode-id", required=True)
    reserve_command.add_argument("--amount-usd", required=True)
    settle_command = commands.add_parser("settle")
    settle_command.add_argument("--stage", choices=("smoke", "full"), required=True)
    settle_command.add_argument("--episode-id", required=True)
    settle_command.add_argument("--spent-usd")
    unlock_command = commands.add_parser("unlock-full")
    unlock_command.add_argument("--gate", type=Path, required=True)
    commands.add_parser("status")
    args = parser.parse_args(argv)
    if args.command == "init":
        result = init_ledger(args.ledger)
    elif args.command == "reserve":
        result = reserve(
            args.ledger, args.stage, args.episode_id, args.amount_usd
        )
    elif args.command == "settle":
        result = settle(
            args.ledger,
            args.stage,
            args.episode_id,
            spent=args.spent_usd,
        )
    elif args.command == "unlock-full":
        result = unlock_full(args.ledger, args.gate)
    else:
        result = load_verified_ledger(args.ledger)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
