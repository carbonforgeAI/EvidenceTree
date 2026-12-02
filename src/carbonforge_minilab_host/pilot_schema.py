"""Public request and receipt schemas for the M1 pilot laboratory."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from carbonforge_minilab_host.public_schema import (
    OBSERVABLE_SPECS,
    PILOT_API_SCHEMA_VERSION,
    PILOT_MAX_REPETITIONS_PER_CALL,
    PILOT_RECEIPT_FIELDS,
    Configuration,
)

_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")


@dataclass(frozen=True)
class PilotExperimentRequest:
    request_id: str
    configurations: tuple[Configuration, ...]
    repetitions: int
    randomized_order: bool = True

    def __post_init__(self) -> None:
        if _REQUEST_ID_RE.fullmatch(self.request_id) is None:
            raise ValueError(
                "request_id must contain 1-128 ASCII letters, digits, '.', '_', or '-'"
            )
        configurations = tuple(self.configurations)
        if not configurations or len(configurations) > 24:
            raise ValueError("configurations must contain between 1 and 24 entries")
        if any(not isinstance(item, Configuration) for item in configurations):
            raise ValueError("configurations contains an invalid configuration")
        if (
            isinstance(self.repetitions, bool)
            or not isinstance(self.repetitions, int)
            or self.repetitions not in range(1, PILOT_MAX_REPETITIONS_PER_CALL + 1)
        ):
            raise ValueError(
                f"repetitions must lie in [1, {PILOT_MAX_REPETITIONS_PER_CALL}]"
            )
        if self.randomized_order is not True:
            raise ValueError("Version 0 requires randomized_order=true")
        object.__setattr__(self, "configurations", configurations)

    @property
    def budget_units(self) -> int:
        return len(self.configurations) * self.repetitions

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": PILOT_API_SCHEMA_VERSION,
            "request_id": self.request_id,
            "configurations": [item.to_dict() for item in self.configurations],
            "repetitions": self.repetitions,
            "randomized_order": self.randomized_order,
        }

    @classmethod
    def from_dict(cls, raw: object) -> PilotExperimentRequest:
        data = _exact(
            raw,
            {
                "schema_version",
                "request_id",
                "configurations",
                "repetitions",
                "randomized_order",
            },
            "pilot experiment request",
        )
        if data["schema_version"] != PILOT_API_SCHEMA_VERSION:
            raise ValueError("unsupported pilot request schema_version")
        if not isinstance(data["request_id"], str):
            raise ValueError("request_id must be a string")
        if not isinstance(data["configurations"], list):
            raise ValueError("configurations must be a JSON array")
        return cls(
            request_id=data["request_id"],
            configurations=tuple(
                Configuration.from_dict(item) for item in data["configurations"]
            ),
            repetitions=data["repetitions"],  # type: ignore[arg-type]
            randomized_order=data["randomized_order"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PilotSessionReceipt:
    experiment_id: str
    world_commitment: str
    configuration: Configuration
    repetition: int
    randomized_order_position: int
    pilot_budget_counter: int
    observations: Mapping[str, float]
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.experiment_id:
            raise ValueError("experiment_id must be nonempty")
        if not re.fullmatch(r"[0-9a-f]{64}", self.world_commitment):
            raise ValueError("world_commitment must be a lowercase SHA-256 digest")
        for name, value in (
            ("repetition", self.repetition),
            ("randomized_order_position", self.randomized_order_position),
            ("pilot_budget_counter", self.pilot_budget_counter),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        expected = set(OBSERVABLE_SPECS)
        if set(self.observations) != expected or set(self.units) != expected:
            raise ValueError(
                "receipt observations and units must use the public vocabulary"
            )
        observations = {}
        units = {}
        for name, spec in OBSERVABLE_SPECS.items():
            value = self.observations[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"observation {name!r} must be a finite number")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(f"observation {name!r} must be finite and nonnegative")
            if self.units[name] != spec.unit:
                raise ValueError(f"unit for {name!r} does not match the public schema")
            observations[name] = numeric
            units[name] = spec.unit
        object.__setattr__(self, "observations", MappingProxyType(observations))
        object.__setattr__(self, "units", MappingProxyType(units))

    def to_dict(self) -> dict[str, object]:
        result = {
            "schema_version": PILOT_API_SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "world_commitment": self.world_commitment,
            "configuration": self.configuration.to_dict(),
            "repetition": self.repetition,
            "randomized_order_position": self.randomized_order_position,
            "pilot_budget_counter": self.pilot_budget_counter,
            "observations": dict(self.observations),
            "units": dict(self.units),
        }
        if tuple(result) != PILOT_RECEIPT_FIELDS:
            raise AssertionError("pilot receipt fields diverged from the frozen M0 schema")
        return result

    @classmethod
    def from_dict(cls, raw: object) -> PilotSessionReceipt:
        data = _exact(raw, set(PILOT_RECEIPT_FIELDS), "pilot session receipt")
        if data["schema_version"] != PILOT_API_SCHEMA_VERSION:
            raise ValueError("unsupported pilot receipt schema_version")
        if not isinstance(data["experiment_id"], str):
            raise ValueError("experiment_id must be a string")
        if not isinstance(data["world_commitment"], str):
            raise ValueError("world_commitment must be a string")
        if not isinstance(data["observations"], dict) or not isinstance(
            data["units"], dict
        ):
            raise ValueError("observations and units must be JSON objects")
        return cls(
            experiment_id=data["experiment_id"],
            world_commitment=data["world_commitment"],
            configuration=Configuration.from_dict(data["configuration"]),
            repetition=data["repetition"],  # type: ignore[arg-type]
            randomized_order_position=data["randomized_order_position"],  # type: ignore[arg-type]
            pilot_budget_counter=data["pilot_budget_counter"],  # type: ignore[arg-type]
            observations=data["observations"],
            units=data["units"],
        )


@dataclass(frozen=True)
class PilotExperimentReceipt:
    request_id: str
    experiment_id: str
    world_commitment: str
    budget_start: int
    budget_end: int
    budget_total: int
    sessions: tuple[PilotSessionReceipt, ...]

    def __post_init__(self) -> None:
        if _REQUEST_ID_RE.fullmatch(self.request_id) is None:
            raise ValueError("receipt request_id is invalid")
        if not self.experiment_id:
            raise ValueError("receipt experiment_id must be nonempty")
        if re.fullmatch(r"[0-9a-f]{64}", self.world_commitment) is None:
            raise ValueError("receipt world_commitment must be a SHA-256 digest")
        for name, value, minimum in (
            ("budget_start", self.budget_start, 0),
            ("budget_end", self.budget_end, 1),
            ("budget_total", self.budget_total, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        sessions = tuple(self.sessions)
        if not sessions:
            raise ValueError("experiment receipt must contain sessions")
        if self.budget_start < 0 or self.budget_end <= self.budget_start:
            raise ValueError("experiment budget interval is invalid")
        if self.budget_end > self.budget_total:
            raise ValueError("experiment exceeds total pilot budget")
        if self.budget_end - self.budget_start != len(sessions):
            raise ValueError("budget interval does not match session count")
        if any(item.experiment_id != self.experiment_id for item in sessions):
            raise ValueError("session experiment IDs do not match their parent")
        if any(item.world_commitment != self.world_commitment for item in sessions):
            raise ValueError("session commitments do not match their parent")
        expected_counters = tuple(range(self.budget_start + 1, self.budget_end + 1))
        if tuple(item.pilot_budget_counter for item in sessions) != expected_counters:
            raise ValueError("session budget counters are not contiguous")
        object.__setattr__(self, "sessions", sessions)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": PILOT_API_SCHEMA_VERSION,
            "request_id": self.request_id,
            "experiment_id": self.experiment_id,
            "world_commitment": self.world_commitment,
            "budget": {
                "start": self.budget_start,
                "end": self.budget_end,
                "total": self.budget_total,
                "remaining": self.budget_total - self.budget_end,
            },
            "sessions": [item.to_dict() for item in self.sessions],
        }

    @classmethod
    def from_dict(cls, raw: object) -> PilotExperimentReceipt:
        data = _exact(
            raw,
            {
                "schema_version",
                "request_id",
                "experiment_id",
                "world_commitment",
                "budget",
                "sessions",
            },
            "pilot experiment receipt",
        )
        if data["schema_version"] != PILOT_API_SCHEMA_VERSION:
            raise ValueError("unsupported pilot receipt schema_version")
        budget = _exact(
            data["budget"], {"start", "end", "total", "remaining"}, "receipt budget"
        )
        budget_start = _integer(budget["start"], "budget.start", minimum=0)
        budget_end = _integer(budget["end"], "budget.end")
        budget_total = _integer(budget["total"], "budget.total")
        budget_remaining = _integer(budget["remaining"], "budget.remaining", minimum=0)
        if budget_remaining != budget_total - budget_end:
            raise ValueError("receipt budget remaining is inconsistent")
        if not isinstance(data["sessions"], list):
            raise ValueError("sessions must be a JSON array")
        return cls(
            request_id=_text(data["request_id"], "request_id"),
            experiment_id=_text(data["experiment_id"], "experiment_id"),
            world_commitment=_text(data["world_commitment"], "world_commitment"),
            budget_start=budget_start,
            budget_end=budget_end,
            budget_total=budget_total,
            sessions=tuple(
                PilotSessionReceipt.from_dict(item) for item in data["sessions"]
            ),
        )


def _exact(raw: object, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = sorted(fields - set(raw))
    unknown = sorted(set(raw) - fields)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unknown:
            details.append("unknown fields: " + ", ".join(unknown))
        raise ValueError(f"{name} has " + "; ".join(details))
    return dict(raw)


def _text(raw: object, path: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{path} must be a nonempty string")
    return raw


def _integer(raw: object, path: str, *, minimum: int = 1) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum:
        raise ValueError(f"{path} must be an integer of at least {minimum}")
    return raw
