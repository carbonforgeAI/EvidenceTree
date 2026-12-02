"""Provider-facing contracts for protected confirmation resources.

The investigator never supplies confirmatory values to EvidenceTree.  A trusted
host registers providers, each provider atomically reserves one frozen resource,
and EvidenceTree calls ``stream`` only after activation.

This Python interface enforces protocol order.  Capability isolation is a
deployment property: a genuinely gated provider must run behind credentials or
a process boundary unavailable to the investigator.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from evidence_tree.ir import (
    IR_VERSION,
    CanonicalIR,
    Claim,
    FrozenJSON,
    MeasurementContract,
    VerificationProtocol,
    _exact,
    _freeze_object,
    _number,
    _text,
    _thaw,
    _version,
)

DeclaredAccessMode = Literal["attested", "gated"]


@dataclass(frozen=True)
class ConfirmationPlan(CanonicalIR):
    """The provider-owned declaration for one one-shot resource."""

    provider_id: str
    provider_version: str
    resource_id: str
    declared_access_mode: DeclaredAccessMode
    measurement_contract: MeasurementContract
    protocol: VerificationProtocol
    metadata: Mapping[str, FrozenJSON] = field(default_factory=dict)
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in ("provider_id", "provider_version", "resource_id"):
            _text(getattr(self, name), f"confirmation_plan.{name}")
        if self.declared_access_mode not in ("attested", "gated"):
            raise ValueError(
                "confirmation_plan.declared_access_mode must be 'attested' or 'gated'"
            )
        if not isinstance(self.measurement_contract, MeasurementContract):
            raise ValueError("confirmation plan requires a MeasurementContract")
        if not isinstance(self.protocol, VerificationProtocol):
            raise ValueError("confirmation plan requires a VerificationProtocol")
        if self.protocol.measurement_contract_id != self.measurement_contract.contract_id:
            raise ValueError("confirmation protocol does not bind its measurement contract")
        object.__setattr__(
            self,
            "metadata",
            _freeze_object(self.metadata, "confirmation_plan.metadata"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "provider_id": self.provider_id,
            "provider_version": self.provider_version,
            "resource_id": self.resource_id,
            "declared_access_mode": self.declared_access_mode,
            "measurement_contract": self.measurement_contract.to_dict(),
            "protocol": self.protocol.to_dict(),
            "metadata": _thaw(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: object) -> ConfirmationPlan:
        data = _exact(
            raw,
            "confirmation plan",
            {
                "ir_version",
                "provider_id",
                "provider_version",
                "resource_id",
                "declared_access_mode",
                "measurement_contract",
                "protocol",
                "metadata",
            },
        )
        _version(data["ir_version"], "confirmation plan")
        if not isinstance(data["metadata"], dict):
            raise ValueError("confirmation_plan.metadata must be a JSON object")
        return cls(
            provider_id=_text(data["provider_id"], "confirmation_plan.provider_id"),
            provider_version=_text(
                data["provider_version"], "confirmation_plan.provider_version"
            ),
            resource_id=_text(data["resource_id"], "confirmation_plan.resource_id"),
            declared_access_mode=data["declared_access_mode"],
            measurement_contract=MeasurementContract.from_dict(
                data["measurement_contract"]
            ),
            protocol=VerificationProtocol.from_dict(data["protocol"]),
            metadata=data["metadata"],
        )


@dataclass(frozen=True)
class ResourceBinding(CanonicalIR):
    """Stable binding stored by both the service and provider.

    This record is not a bearer credential.  A gated deployment must also
    authenticate the service-to-provider channel.
    """

    run_id: str
    verification_id: str
    provider_id: str
    resource_id: str
    plan_digest: str
    compilation_digest: str

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "verification_id",
            "provider_id",
            "resource_id",
            "plan_digest",
            "compilation_digest",
        ):
            value = _text(getattr(self, name), f"resource_binding.{name}")
            if name.endswith("digest") and (
                len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"resource_binding.{name} must be a SHA-256 digest")

    def to_dict(self) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "verification_id": self.verification_id,
            "provider_id": self.provider_id,
            "resource_id": self.resource_id,
            "plan_digest": self.plan_digest,
            "compilation_digest": self.compilation_digest,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ResourceBinding:
        fields = {
            "run_id",
            "verification_id",
            "provider_id",
            "resource_id",
            "plan_digest",
            "compilation_digest",
        }
        data = _exact(raw, "resource binding", fields)
        return cls(**{key: _text(data[key], f"resource_binding.{key}") for key in fields})


@dataclass(frozen=True)
class ConfirmationObservation(CanonicalIR):
    """One provider-authored scalar update."""

    position: int
    observation_id: str
    value: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.position, bool)
            or not isinstance(self.position, int)
            or self.position < 1
        ):
            raise ValueError("confirmation_observation.position must be positive")
        _text(self.observation_id, "confirmation_observation.observation_id")
        object.__setattr__(
            self, "value", _number(self.value, "confirmation_observation.value")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "observation_id": self.observation_id,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ConfirmationObservation:
        data = _exact(
            raw,
            "confirmation observation",
            {"position", "observation_id", "value"},
        )
        return cls(
            position=data["position"],
            observation_id=_text(
                data["observation_id"], "confirmation_observation.observation_id"
            ),
            value=_number(data["value"], "confirmation_observation.value"),
        )


class ConfirmationProvider(Protocol):
    """Trusted adapter for one protected, one-shot confirmation resource.

    ``prepare`` must not inspect confirmatory outcomes and must be deterministic
    for a given claim. ``reserve`` must atomically and persistently bind the
    one-shot resource, and be idempotent only for the same binding. ``stream``
    must be idempotent for a repeated binding: prior positions, IDs, and values
    must remain unchanged.
    """

    provider_id: str
    resource_id: str

    def prepare(self, claim: Claim) -> ConfirmationPlan: ...

    def reserve(self, binding: ResourceBinding) -> None: ...

    def stream(self, binding: ResourceBinding) -> Iterable[ConfirmationObservation]: ...
