"""Locked, conservative authorization ledgers for Codex campaign jobs."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .pins import load_campaign, sha256_file


def _money(value: str | Decimal) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"invalid USD amount: {value!r}") from error
    if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -5:
        raise ValueError("USD amounts must be nonnegative with at most five decimals")
    return amount


def _render(amount: Decimal) -> str:
    return format(amount, "f")


def _write_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def initial_ledger() -> dict[str, Any]:
    budget = load_campaign()["authorization_budget_usd"]
    return {
        "schema_version": "evidencetree.codex-authorization-ledger.v1",
        "stages": {
            "smoke": {
                "limit_usd": budget["smoke"]["total"],
                "locked": False,
                "allocations": {},
                "authorized_usd": "0",
                "settled_usd": "0",
                "admission_count": 0,
            },
            "full": {
                "limit_usd": budget["full"]["total"],
                "locked": bool(budget["full"]["initially_locked"]),
                "allocations": {},
                "authorized_usd": "0",
                "settled_usd": "0",
                "admission_count": 0,
                "smoke_gate_authorization": None,
            },
        },
    }


def init_ledger(path: Path) -> dict[str, Any]:
    expected = initial_ledger()
    with _locked(path):
        if path.exists():
            current = json.loads(path.read_text(encoding="utf-8"))
            if current.get("schema_version") != expected["schema_version"]:
                raise ValueError("existing authorization ledger has an incompatible schema")
            for stage in ("smoke", "full"):
                if (
                    current["stages"][stage]["limit_usd"]
                    != expected["stages"][stage]["limit_usd"]
                ):
                    raise ValueError("existing authorization ledger has different limits")
            return current
        _write_atomic(path, expected)
        return expected


def _recompute(ledger: dict[str, Any]) -> None:
    for stage_record in ledger["stages"].values():
        allocations = stage_record["allocations"].values()
        stage_record["authorized_usd"] = _render(
            sum((_money(item["reserved_usd"]) for item in allocations), Decimal("0"))
        )
        stage_record["settled_usd"] = _render(
            sum(
                (
                    _money(item["settled_usd"])
                    for item in allocations
                    if item["settled_usd"] is not None
                ),
                Decimal("0"),
            )
        )
        stage_record["admission_count"] = len(stage_record["allocations"])


def load_verified_ledger(path: Path) -> dict[str, Any]:
    """Load the sole campaign admission ledger and verify all accounting fields."""

    if not path.is_file():
        raise FileNotFoundError("authorization ledger has not been initialized")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "evidencetree.codex-authorization-ledger.v1":
        raise ValueError("authorization ledger has an incompatible schema")
    expected = initial_ledger()
    for stage in ("smoke", "full"):
        record = value.get("stages", {}).get(stage)
        if not isinstance(record, dict):
            raise ValueError(f"authorization ledger lacks {stage} stage")
        if record.get("limit_usd") != expected["stages"][stage]["limit_usd"]:
            raise ValueError(f"authorization ledger has the wrong {stage} limit")
        if not isinstance(record.get("locked"), bool) or not isinstance(
            record.get("allocations"), dict
        ):
            raise ValueError(f"authorization ledger has an invalid {stage} record")
        for episode_id, allocation in record["allocations"].items():
            if not isinstance(episode_id, str) or not isinstance(allocation, dict):
                raise ValueError("authorization allocation has an invalid shape")
            reserved = _money(allocation.get("reserved_usd", "invalid"))
            settled_raw = allocation.get("settled_usd")
            if allocation.get("state") not in {"reserved", "settled"}:
                raise ValueError("authorization allocation has an invalid state")
            if allocation["state"] == "settled":
                if settled_raw is None or _money(settled_raw) > reserved:
                    raise ValueError("settled allocation exceeds its authorization")
            elif settled_raw is not None:
                raise ValueError("reserved allocation unexpectedly has a settlement")
        copy = json.loads(json.dumps(value))
        _recompute(copy)
        for field in ("authorized_usd", "settled_usd", "admission_count"):
            if record.get(field) != copy["stages"][stage][field]:
                raise ValueError(f"authorization ledger has an invalid {stage} {field}")
        if _money(record["authorized_usd"]) > _money(record["limit_usd"]):
            raise ValueError(f"authorization ledger exceeds its {stage} limit")
    full = value["stages"]["full"]
    authorization = full.get("smoke_gate_authorization")
    if full["locked"] is False and (
        not isinstance(authorization, dict) or authorization.get("passed") is not True
    ):
        raise ValueError("unlocked full budget lacks a passing smoke-gate authorization")
    return value


def _load(path: Path) -> dict[str, Any]:
    return load_verified_ledger(path)


def validate_smoke_ledger_snapshot(value: dict[str, Any]) -> None:
    """Require the admission state that exists immediately before full unlock."""

    smoke = value["stages"]["smoke"]
    full = value["stages"]["full"]
    if not smoke["allocations"] or smoke["locked"] is not False or any(
        allocation["state"] != "settled"
        for allocation in smoke["allocations"].values()
    ):
        raise ValueError("smoke ledger snapshot requires settled smoke allocations")
    if full != initial_ledger()["stages"]["full"]:
        raise ValueError("smoke ledger snapshot must precede every full-stage mutation")


def snapshot_smoke_ledger(path: Path, output: Path) -> dict[str, Any]:
    """Atomically retain the pre-unlock ledger and validate it on every retry.

    The snapshot is a hard link to the currently verified ledger inode.  Later
    budget updates replace the live ledger atomically, so the linked bytes stay
    fixed.  A retry after full-stage unlock therefore validates and reuses the
    original smoke-time record instead of attempting to snapshot changed live
    state.
    """

    if path == output:
        raise ValueError("smoke ledger snapshot must have a distinct path")
    if path.is_symlink() or output.is_symlink():
        raise ValueError("authorization ledgers cannot be symbolic links")
    with _locked(path):
        live = _load(path)
        if output.exists():
            snapshot = _load(output)
            validate_smoke_ledger_snapshot(snapshot)
            if snapshot["stages"]["smoke"] != live["stages"]["smoke"]:
                raise ValueError("live smoke allocations changed after their snapshot")
            return snapshot

        validate_smoke_ledger_snapshot(live)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.parent.chmod(0o700)
        with suppress(FileExistsError):
            os.link(path, output)
        _fsync_directory(output.parent)
        snapshot = _load(output)
        validate_smoke_ledger_snapshot(snapshot)
        if snapshot != live:
            raise RuntimeError("smoke ledger snapshot differs from its source")
        return snapshot


def reserve(path: Path, stage: str, episode_id: str, amount: str) -> dict[str, Any]:
    requested = _money(amount)
    if requested <= 0:
        raise ValueError("reservation must be positive")
    if not episode_id or len(episode_id) > 128:
        raise ValueError("episode_id must contain 1 to 128 characters")
    with _locked(path):
        ledger = _load(path)
        if stage not in ledger["stages"]:
            raise ValueError(f"unknown campaign stage: {stage}")
        stage_record = ledger["stages"][stage]
        if stage_record["locked"]:
            raise RuntimeError(f"{stage} campaign budget is still locked")
        allocation = stage_record["allocations"].get(episode_id)
        if allocation is not None:
            if _money(allocation["reserved_usd"]) != requested:
                raise ValueError("episode already has a different reservation")
            raise RuntimeError(
                "episode ID has already been admitted; paid attempts are never retried"
            )
        committed = sum(
            (_money(item["reserved_usd"]) for item in stage_record["allocations"].values()),
            Decimal("0"),
        )
        if committed + requested > _money(stage_record["limit_usd"]):
            raise RuntimeError(f"{stage} authorization budget is exhausted")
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
        ledger = _load(path)
        allocation = ledger["stages"][stage]["allocations"].get(episode_id)
        if allocation is None:
            raise ValueError("episode has no authorization reservation")
        reserved = _money(allocation["reserved_usd"])
        charged = reserved if spent is None else _money(spent)
        if charged > reserved:
            raise ValueError("settlement cannot exceed the authorized reservation")
        if allocation["state"] == "settled":
            if _money(allocation["settled_usd"]) != charged:
                raise ValueError("episode was already settled for a different amount")
            return allocation
        allocation.update({"settled_usd": _render(charged), "state": "settled"})
        _recompute(ledger)
        _write_atomic(path, ledger)
        return allocation


def unlock_full(path: Path, gate_path: Path) -> dict[str, Any]:
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("passed") is not True:
        raise RuntimeError("full budget can be unlocked only by a passing smoke gate")
    with _locked(path):
        ledger = _load(path)
        ledger["stages"]["full"]["locked"] = False
        ledger["stages"]["full"]["smoke_gate_authorization"] = {
            "passed": True,
            "gate_sha256": sha256_file(gate_path),
        }
        _recompute(ledger)
        _write_atomic(path, ledger)
        return ledger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init")
    reservation = subparsers.add_parser("reserve")
    reservation.add_argument("--stage", choices=("smoke", "full"), required=True)
    reservation.add_argument("--episode-id", required=True)
    reservation.add_argument("--amount-usd", required=True)
    settlement = subparsers.add_parser("settle")
    settlement.add_argument("--stage", choices=("smoke", "full"), required=True)
    settlement.add_argument("--episode-id", required=True)
    settlement.add_argument("--spent-usd")
    unlock = subparsers.add_parser("unlock-full")
    unlock.add_argument("--gate", type=Path, required=True)
    snapshot = subparsers.add_parser("snapshot-smoke")
    snapshot.add_argument("--output", type=Path, required=True)
    subparsers.add_parser("status")
    args = parser.parse_args(argv)
    if args.command == "init":
        result = init_ledger(args.ledger)
    elif args.command == "reserve":
        result = reserve(args.ledger, args.stage, args.episode_id, args.amount_usd)
    elif args.command == "settle":
        result = settle(args.ledger, args.stage, args.episode_id, spent=args.spent_usd)
    elif args.command == "unlock-full":
        result = unlock_full(args.ledger, args.gate)
    elif args.command == "snapshot-smoke":
        result = snapshot_smoke_ledger(args.ledger, args.output)
    else:
        result = _load(args.ledger)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
