"""Append-only schema-v5 verification-ledger events."""

from __future__ import annotations

import errno
import json
import os
import tempfile
import uuid
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evidence_tree.models import _copy_json

SCHEMA_VERSION = 5
EVENT_TYPES = {
    "run_started",
    "verification_prepared",
    "verification_activated",
    "observation_recorded",
    "verification_closed",
    "run_finished",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def make_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class Event:
    schema_version: int
    run_id: str
    event_id: str
    sequence: int
    timestamp_utc: str
    type: str
    payload: dict[str, Any]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Event:
        required = {
            "schema_version",
            "run_id",
            "event_id",
            "sequence",
            "timestamp_utc",
            "type",
            "payload",
        }
        missing = sorted(required - set(raw))
        unknown = sorted(set(raw) - required)
        if missing:
            raise ValueError("event is missing fields: " + ", ".join(missing))
        if unknown:
            raise ValueError("event has unknown fields: " + ", ".join(unknown))
        if (
            isinstance(raw["schema_version"], bool)
            or not isinstance(raw["schema_version"], int)
            or raw["schema_version"] != SCHEMA_VERSION
        ):
            raise ValueError("unsupported event schema_version")
        if (
            isinstance(raw["sequence"], bool)
            or not isinstance(raw["sequence"], int)
            or raw["sequence"] < 1
        ):
            raise ValueError("event sequence must be a positive integer")
        for key in ("run_id", "event_id", "timestamp_utc", "type"):
            if not isinstance(raw[key], str) or not raw[key]:
                raise ValueError(f"event {key} must be a nonempty string")
        if not isinstance(raw["payload"], dict):
            raise ValueError("event payload must be an object")
        return cls(
            schema_version=raw["schema_version"],
            run_id=raw["run_id"],
            event_id=raw["event_id"],
            sequence=raw["sequence"],
            timestamp_utc=raw["timestamp_utc"],
            type=raw["type"],
            payload=_copy_json(raw["payload"], "event.payload"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "event_id": self.event_id,
            "sequence": self.sequence,
            "timestamp_utc": self.timestamp_utc,
            "type": self.type,
            "payload": self.payload,
        }


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            with suppress(FileNotFoundError):
                temporary.unlink()


def _fsync_directory(path: Path) -> None:
    """Persist a directory entry on platforms that support directory fsync."""

    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error.errno in {errno.EINVAL, errno.ENOTSUP}:
            return
        raise
    try:
        try:
            os.fsync(descriptor)
        except OSError as error:
            if error.errno not in {errno.EINVAL, errno.ENOTSUP}:
                raise
    finally:
        os.close(descriptor)


def _acquire_advisory_lock(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release_advisory_lock(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class RunLease:
    """Exclusive lease for reconstructing and writing one run."""

    def __init__(self, run_dir: Path, *, create: bool = True) -> None:
        self.run_dir = Path(run_dir).resolve()
        lock_path = self.run_dir / ".event-writer.lock"
        if create:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            mode = "a+b"
        else:
            if not self.run_dir.is_dir():
                raise FileNotFoundError(f"missing run directory: {self.run_dir}")
            if not lock_path.is_file():
                raise FileNotFoundError(f"missing run lease: {lock_path}")
            mode = "r+b"
        self._handle = lock_path.open(mode)
        try:
            _acquire_advisory_lock(self._handle)
        except OSError as error:
            self._handle.close()
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RuntimeError("run has an active writer") from None
            raise

    @property
    def closed(self) -> bool:
        return self._handle.closed

    def close(self) -> None:
        if not self._handle.closed:
            try:
                _release_advisory_lock(self._handle)
            finally:
                self._handle.close()


class EventWriter:
    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        next_sequence: int = 1,
        *,
        lease: RunLease | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.run_id = run_id
        self.next_sequence = next_sequence
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._lease = RunLease(self.run_dir) if lease is None else lease
        if self._lease.closed or self._lease.run_dir != self.run_dir:
            self._lease.close()
            raise ValueError("event writer lease does not match its run directory")
        self._failed = False
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.path = self.run_dir / f"events-{stamp}-{uuid.uuid4().hex[:8]}.jsonl"
        try:
            self._handle = self.path.open("a", encoding="utf-8")
            _fsync_directory(self.run_dir)
        except Exception:
            self._lease.close()
            raise

    def __enter__(self) -> EventWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def failed(self) -> bool:
        return self._failed

    def append(self, event_type: str, payload: dict[str, Any]) -> Event:
        if self._failed:
            raise RuntimeError("event writer failed; recover and resume the run")
        if self._handle.closed:
            raise RuntimeError("event writer is closed")
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {event_type}")
        detached_payload = _copy_json(payload, "event.payload")
        event = Event(
            schema_version=SCHEMA_VERSION,
            run_id=self.run_id,
            event_id=str(uuid.uuid4()),
            sequence=self.next_sequence,
            timestamp_utc=utc_now(),
            type=event_type,
            payload=detached_payload,
        )
        line = json.dumps(
            event.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        # BaseException: an asynchronous interrupt landing inside the write,
        # sync, or sequence increment leaves the durable ledger and this
        # writer's view possibly divergent, so the writer must fail closed.
        try:
            self._handle.write(line + "\n")
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self.next_sequence += 1
        except BaseException:
            self._failed = True
            with suppress(Exception):
                self.close()
            raise
        return event

    def poison(self) -> None:
        """Fail the writer because memory may lag the durable ledger.

        Called when a state transition was interrupted after its event was
        durably appended: replay after ``EvidenceTree.resume`` is then the
        only consistent way forward, and a retried call must not append a
        contradictory second event.
        """

        self._failed = True

    def close(self) -> None:
        try:
            if not self._handle.closed:
                self._handle.close()
        finally:
            self._lease.close()


def _read_event_file(path: Path, *, strict: bool) -> Iterable[Event]:
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            loaded = json.loads(line)
            if not isinstance(loaded, dict):
                raise ValueError("event is not an object")
            yield Event.from_dict(loaded)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            incomplete_tail = index == len(lines) - 1 and not line.endswith((b"\n", b"\r"))
            if strict or not incomplete_tail:
                raise ValueError(f"invalid event at {path}:{index + 1}") from None


def read_events(run_dir: Path, *, strict: bool = False) -> list[Event]:
    events: list[Event] = []
    for path in sorted(run_dir.glob("events-*.jsonl")):
        events.extend(_read_event_file(path, strict=strict))
    return sorted(events, key=lambda event: event.sequence)


def recover_incomplete_tail(run_dir: Path, *, lease: RunLease | None = None) -> None:
    """Repair only a crash-truncated final JSONL record under the writer lock."""

    run_dir = Path(run_dir).resolve()
    owned_lease = lease is None
    resolved_lease = RunLease(run_dir) if lease is None else lease
    if resolved_lease.closed or resolved_lease.run_dir != run_dir:
        if owned_lease:
            resolved_lease.close()
        raise ValueError("recovery lease does not match its run directory")
    try:
        paths = tuple(run_dir.glob("events-*.jsonl"))
        unterminated: list[tuple[Path, bytes, int | None]] = []
        for candidate in paths:
            raw = candidate.read_bytes()
            if raw and not raw.endswith((b"\n", b"\r")):
                tail = raw[raw.rfind(b"\n") + 1 :]
                try:
                    loaded = json.loads(tail)
                    if not isinstance(loaded, dict):
                        raise ValueError("event is not an object")
                    sequence: int | None = Event.from_dict(loaded).sequence
                except (json.JSONDecodeError, TypeError, ValueError):
                    sequence = None
                unterminated.append((candidate, raw, sequence))
        if not unterminated:
            return
        incomplete = [candidate for candidate in unterminated if candidate[2] is None]
        if len(incomplete) > 1:
            raise ValueError("run has multiple incomplete event segments")
        if incomplete:
            if len(unterminated) != 1:
                raise ValueError("run has an ambiguous incomplete event segment")
            path, raw, _ = incomplete[0]
        else:
            highest = max(candidate[2] for candidate in unterminated)
            newest = [candidate for candidate in unterminated if candidate[2] == highest]
            if len(newest) != 1:
                raise ValueError("run has ambiguous final event sequence")
            path, raw, _ = newest[0]
        tail_start = raw.rfind(b"\n") + 1
        tail = raw[tail_start:]
        try:
            loaded = json.loads(tail)
            if not isinstance(loaded, dict):
                raise ValueError("event is not an object")
            Event.from_dict(loaded)
            repaired = raw + b"\n"
        except (json.JSONDecodeError, TypeError, ValueError):
            repaired = raw[:tail_start]
        with path.open("r+b") as handle:
            handle.seek(0)
            handle.write(repaired)
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if owned_lease:
            resolved_lease.close()
