"""Dependency-free typed intermediate representations for verification.

These frozen values describe a scientific claim, a provider-attested measurement
contract, and the exact statistical program produced by the compiler.  They do
not allocate alpha, open data, or certify that external scientific assumptions
are true.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

IR_VERSION = 2
COMPILER_VERSION = "2"

FrozenJSON: TypeAlias = (
    None | str | bool | int | float | tuple["FrozenJSON", ...] | Mapping[str, "FrozenJSON"]
)
Direction: TypeAlias = Literal["greater", "less"]
EstimandKind: TypeAlias = Literal["mean", "probability"]
ObservationKind: TypeAlias = Literal[
    "bounded_scalar",
    "bernoulli",
    "unbounded_scalar",
    "count_with_exposure",
    "time_to_event",
]


def _freeze(value: Any, path: str) -> FrozenJSON:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{path}[{index}]") for index, item in enumerate(value))
    if isinstance(value, Mapping):
        result: dict[str, FrozenJSON] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            result[key] = _freeze(item, f"{path}.{key}")
        return MappingProxyType(result)
    raise ValueError(f"{path} must contain only JSON values")


def _freeze_object(
    value: Mapping[str, Any] | None,
    path: str,
    *,
    required: bool = False,
) -> Mapping[str, FrozenJSON]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a JSON object")
    frozen = _freeze(value, path)
    assert isinstance(frozen, Mapping)
    if required and not frozen:
        raise ValueError(f"{path} cannot be empty")
    return frozen


def _thaw(value: FrozenJSON) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _exact(
    raw: object,
    name: str,
    fields: set[str],
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = sorted(fields - set(raw))
    unknown = sorted(set(raw) - fields)
    if missing or unknown:
        parts = []
        if missing:
            parts.append("missing fields: " + ", ".join(missing))
        if unknown:
            parts.append("unknown fields: " + ", ".join(unknown))
        raise ValueError(f"{name} has " + "; ".join(parts))
    return dict(raw)


def _version(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} ir_version must be an integer")
    if value != IR_VERSION:
        raise ValueError(f"unsupported {name} ir_version: {value}")
    return value


def _text(value: object, path: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a nonempty string")
    return value


def _number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{path} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{path} must be a finite number")
    # Canonicalize IEEE-754 negative zero: json.dumps renders -0.0 as "-0.0",
    # which would split one hypothesis into two canonical digests and thus two
    # multiplicity units differing only in a sign bit.
    if result == 0.0:
        return 0.0
    return result


def _positive_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path} must be a positive integer")
    return value


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def canonical_digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


class CanonicalIR:
    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


@dataclass(frozen=True)
class OneSidedHypothesis(CanonicalIR):
    direction: Direction
    null_boundary: float
    kind: Literal["one_sided"] = field(default="one_sided", init=False)

    def __post_init__(self) -> None:
        if self.direction not in ("greater", "less"):
            raise ValueError("hypothesis direction must be 'greater' or 'less'")
        object.__setattr__(
            self, "null_boundary", _number(self.null_boundary, "null_boundary")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "direction": self.direction,
            "null_boundary": self.null_boundary,
        }

    @classmethod
    def from_dict(cls, raw: object) -> OneSidedHypothesis:
        data = _exact(raw, "one-sided hypothesis", {"kind", "direction", "null_boundary"})
        if data["kind"] != "one_sided":
            raise ValueError("unsupported one-sided hypothesis identity")
        return cls(
            direction=data["direction"],
            null_boundary=_number(data["null_boundary"], "null_boundary"),
        )


@dataclass(frozen=True)
class EquivalenceHypothesis(CanonicalIR):
    lower: float
    upper: float
    kind: Literal["equivalence"] = field(default="equivalence", init=False)

    def __post_init__(self) -> None:
        lower = _number(self.lower, "equivalence lower")
        upper = _number(self.upper, "equivalence upper")
        if lower >= upper:
            raise ValueError("equivalence interval must be strictly increasing")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "lower": self.lower, "upper": self.upper}

    @classmethod
    def from_dict(cls, raw: object) -> EquivalenceHypothesis:
        data = _exact(raw, "equivalence hypothesis", {"kind", "lower", "upper"})
        if data["kind"] != "equivalence":
            raise ValueError("unsupported equivalence hypothesis identity")
        return cls(
            lower=_number(data["lower"], "equivalence lower"),
            upper=_number(data["upper"], "equivalence upper"),
        )


Hypothesis: TypeAlias = OneSidedHypothesis | EquivalenceHypothesis


def hypothesis_from_dict(raw: object) -> Hypothesis:
    if not isinstance(raw, dict):
        raise ValueError("hypothesis must be a JSON object")
    if raw.get("kind") == "one_sided":
        return OneSidedHypothesis.from_dict(raw)
    if raw.get("kind") == "equivalence":
        return EquivalenceHypothesis.from_dict(raw)
    raise ValueError(f"unsupported hypothesis kind: {raw.get('kind')!r}")


@dataclass(frozen=True)
class Claim(CanonicalIR):
    statement: str
    population: str
    endpoint: str
    estimand: EstimandKind
    hypothesis: Hypothesis
    metadata: Mapping[str, FrozenJSON] = field(default_factory=dict)
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        _text(self.statement, "claim.statement")
        _text(self.population, "claim.population")
        _text(self.endpoint, "claim.endpoint")
        if self.estimand not in ("mean", "probability"):
            raise ValueError("claim.estimand must be 'mean' or 'probability'")
        if not isinstance(self.hypothesis, (OneSidedHypothesis, EquivalenceHypothesis)):
            raise ValueError("claim.hypothesis has an unsupported type")
        object.__setattr__(
            self, "metadata", _freeze_object(self.metadata, "claim.metadata")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "statement": self.statement,
            "population": self.population,
            "endpoint": self.endpoint,
            "estimand": self.estimand,
            "hypothesis": self.hypothesis.to_dict(),
            "metadata": _thaw(self.metadata),
        }

    def scientific_digest(self) -> str:
        """Digest of the scientific content only, excluding free-form metadata.

        Replications of one claim must share one multiplicity unit even when
        each preparation carries different annotations (for example a Git
        checkpoint bound by an MCP host), so family identity excludes
        ``metadata``.
        """

        content = self.to_dict()
        del content["metadata"]
        return canonical_digest(content)

    @classmethod
    def from_dict(cls, raw: object) -> Claim:
        fields = {
            "ir_version",
            "statement",
            "population",
            "endpoint",
            "estimand",
            "hypothesis",
            "metadata",
        }
        data = _exact(raw, "claim", fields)
        _version(data["ir_version"], "claim")
        if not isinstance(data["metadata"], dict):
            raise ValueError("claim.metadata must be a JSON object")
        return cls(
            statement=_text(data["statement"], "claim.statement"),
            population=_text(data["population"], "claim.population"),
            endpoint=_text(data["endpoint"], "claim.endpoint"),
            estimand=data["estimand"],
            hypothesis=hypothesis_from_dict(data["hypothesis"]),
            metadata=data["metadata"],
        )


@dataclass(frozen=True)
class ObservationModel(CanonicalIR):
    kind: ObservationKind
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        recognized = {
            "bounded_scalar",
            "bernoulli",
            "unbounded_scalar",
            "count_with_exposure",
            "time_to_event",
        }
        if self.kind not in recognized:
            raise ValueError(f"unrecognized observation kind: {self.kind}")
        if self.kind == "bounded_scalar":
            lower = _number(self.lower, "observation.lower")
            upper = _number(self.upper, "observation.upper")
            if lower >= upper:
                raise ValueError("observation bounds must be strictly increasing")
            object.__setattr__(self, "lower", lower)
            object.__setattr__(self, "upper", upper)
        elif self.lower is not None or self.upper is not None:
            raise ValueError(f"{self.kind} observations do not accept bounds")

    @property
    def bounds(self) -> tuple[float, float] | None:
        if self.kind == "bounded_scalar":
            assert self.lower is not None and self.upper is not None
            return self.lower, self.upper
        if self.kind == "bernoulli":
            return 0.0, 1.0
        return None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"kind": self.kind}
        if self.kind == "bounded_scalar":
            result.update({"lower": self.lower, "upper": self.upper})
        return result

    @classmethod
    def from_dict(cls, raw: object) -> ObservationModel:
        if not isinstance(raw, dict):
            raise ValueError("observation model must be a JSON object")
        fields = (
            {"kind", "lower", "upper"} if raw.get("kind") == "bounded_scalar" else {"kind"}
        )
        data = _exact(raw, "observation model", fields)
        return cls(kind=data["kind"], lower=data.get("lower"), upper=data.get("upper"))


@dataclass(frozen=True)
class MeasurementContract(CanonicalIR):
    contract_id: str
    endpoint: str
    experimental_unit: str
    observation: ObservationModel
    measurement: str
    support_justification: str
    conditional_null_assumption: str
    metadata: Mapping[str, FrozenJSON] = field(default_factory=dict)
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in (
            "contract_id",
            "endpoint",
            "experimental_unit",
            "measurement",
            "support_justification",
            "conditional_null_assumption",
        ):
            _text(getattr(self, name), f"measurement_contract.{name}")
        if not isinstance(self.observation, ObservationModel):
            raise ValueError("measurement_contract.observation must be ObservationModel")
        object.__setattr__(
            self, "metadata", _freeze_object(self.metadata, "measurement_contract.metadata")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "contract_id": self.contract_id,
            "endpoint": self.endpoint,
            "experimental_unit": self.experimental_unit,
            "observation": self.observation.to_dict(),
            "measurement": self.measurement,
            "support_justification": self.support_justification,
            "conditional_null_assumption": self.conditional_null_assumption,
            "metadata": _thaw(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: object) -> MeasurementContract:
        fields = {
            "ir_version",
            "contract_id",
            "endpoint",
            "experimental_unit",
            "observation",
            "measurement",
            "support_justification",
            "conditional_null_assumption",
            "metadata",
        }
        data = _exact(raw, "measurement contract", fields)
        _version(data["ir_version"], "measurement contract")
        if not isinstance(data["metadata"], dict):
            raise ValueError("measurement_contract.metadata must be a JSON object")
        return cls(
            contract_id=_text(data["contract_id"], "measurement_contract.contract_id"),
            endpoint=_text(data["endpoint"], "measurement_contract.endpoint"),
            experimental_unit=_text(
                data["experimental_unit"], "measurement_contract.experimental_unit"
            ),
            observation=ObservationModel.from_dict(data["observation"]),
            measurement=_text(data["measurement"], "measurement_contract.measurement"),
            support_justification=_text(
                data["support_justification"], "measurement_contract.support_justification"
            ),
            conditional_null_assumption=_text(
                data["conditional_null_assumption"],
                "measurement_contract.conditional_null_assumption",
            ),
            metadata=data["metadata"],
        )


@dataclass(frozen=True)
class VerificationProtocol(CanonicalIR):
    design_id: str
    method: str
    comparison: str
    measurement_contract_id: str
    experimental_allocation: Mapping[str, FrozenJSON]
    information_boundary: str
    maximum_observations: int
    metadata: Mapping[str, FrozenJSON] = field(default_factory=dict)
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in (
            "design_id",
            "method",
            "comparison",
            "measurement_contract_id",
            "information_boundary",
        ):
            _text(getattr(self, name), f"protocol.{name}")
        _positive_int(self.maximum_observations, "protocol.maximum_observations")
        object.__setattr__(
            self,
            "experimental_allocation",
            _freeze_object(
                self.experimental_allocation,
                "protocol.experimental_allocation",
                required=True,
            ),
        )
        object.__setattr__(
            self, "metadata", _freeze_object(self.metadata, "protocol.metadata")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "design_id": self.design_id,
            "method": self.method,
            "comparison": self.comparison,
            "measurement_contract_id": self.measurement_contract_id,
            "experimental_allocation": _thaw(self.experimental_allocation),
            "information_boundary": self.information_boundary,
            "maximum_observations": self.maximum_observations,
            "metadata": _thaw(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: object) -> VerificationProtocol:
        fields = {
            "ir_version",
            "design_id",
            "method",
            "comparison",
            "measurement_contract_id",
            "experimental_allocation",
            "information_boundary",
            "maximum_observations",
            "metadata",
        }
        data = _exact(raw, "verification protocol", fields)
        _version(data["ir_version"], "verification protocol")
        if not isinstance(data["experimental_allocation"], dict) or not isinstance(
            data["metadata"], dict
        ):
            raise ValueError("protocol allocation and metadata must be JSON objects")
        return cls(
            design_id=_text(data["design_id"], "protocol.design_id"),
            method=_text(data["method"], "protocol.method"),
            comparison=_text(data["comparison"], "protocol.comparison"),
            measurement_contract_id=_text(
                data["measurement_contract_id"], "protocol.measurement_contract_id"
            ),
            experimental_allocation=data["experimental_allocation"],
            information_boundary=_text(
                data["information_boundary"], "protocol.information_boundary"
            ),
            maximum_observations=_positive_int(
                data["maximum_observations"], "protocol.maximum_observations"
            ),
            metadata=data["metadata"],
        )


@dataclass(frozen=True)
class CompileRequest(CanonicalIR):
    claim: Claim
    measurement_contract: MeasurementContract
    protocol: VerificationProtocol
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.claim, Claim):
            raise ValueError("compile request claim must be Claim")
        if not isinstance(self.measurement_contract, MeasurementContract):
            raise ValueError("compile request contract must be MeasurementContract")
        if not isinstance(self.protocol, VerificationProtocol):
            raise ValueError("compile request protocol must be VerificationProtocol")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "claim": self.claim.to_dict(),
            "measurement_contract": self.measurement_contract.to_dict(),
            "protocol": self.protocol.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> CompileRequest:
        data = _exact(
            raw,
            "compile request",
            {"ir_version", "claim", "measurement_contract", "protocol"},
        )
        _version(data["ir_version"], "compile request")
        return cls(
            claim=Claim.from_dict(data["claim"]),
            measurement_contract=MeasurementContract.from_dict(
                data["measurement_contract"]
            ),
            protocol=VerificationProtocol.from_dict(data["protocol"]),
        )


@dataclass(frozen=True)
class VerificationIR(CanonicalIR):
    design_id: str
    measurement_contract_id: str
    endpoint: str
    estimand: EstimandKind
    maximum_observations: int
    observation: ObservationModel
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in ("design_id", "measurement_contract_id", "endpoint"):
            _text(getattr(self, name), f"verification_ir.{name}")
        if self.estimand not in ("mean", "probability"):
            raise ValueError("verification_ir.estimand is unsupported")
        if not isinstance(self.observation, ObservationModel):
            raise ValueError("verification_ir.observation must be ObservationModel")
        _positive_int(self.maximum_observations, "verification_ir.maximum_observations")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "design_id": self.design_id,
            "measurement_contract_id": self.measurement_contract_id,
            "endpoint": self.endpoint,
            "estimand": self.estimand,
            "maximum_observations": self.maximum_observations,
            "observation": self.observation.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> VerificationIR:
        fields = {
            "ir_version",
            "design_id",
            "measurement_contract_id",
            "endpoint",
            "estimand",
            "maximum_observations",
            "observation",
        }
        data = _exact(raw, "verification IR", fields)
        _version(data["ir_version"], "verification IR")
        return cls(
            design_id=_text(data["design_id"], "verification_ir.design_id"),
            measurement_contract_id=_text(
                data["measurement_contract_id"], "verification_ir.measurement_contract_id"
            ),
            endpoint=_text(data["endpoint"], "verification_ir.endpoint"),
            estimand=data["estimand"],
            maximum_observations=_positive_int(
                data["maximum_observations"], "verification_ir.maximum_observations"
            ),
            observation=ObservationModel.from_dict(data["observation"]),
        )


@dataclass(frozen=True)
class EProcessIR(CanonicalIR):
    kind: Literal["bounded_mean", "equivalence"]
    backend: str
    backend_version: int
    normalization: str
    lower: float
    upper: float
    configuration: Mapping[str, FrozenJSON]
    direction: Direction | None = None
    null_boundary: float | None = None
    combiner: str | None = None
    children: tuple[EProcessIR, ...] = ()
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.children, (tuple, list)) or any(
            not isinstance(child, EProcessIR) for child in self.children
        ):
            raise ValueError("e-process children must be e-process IR values")
        children = tuple(self.children)
        object.__setattr__(self, "children", children)
        if self.kind not in ("bounded_mean", "equivalence"):
            raise ValueError("unsupported e-process kind")
        _text(self.backend, "eprocess.backend")
        _positive_int(self.backend_version, "eprocess.backend_version")
        _text(self.normalization, "eprocess.normalization")
        lower = _number(self.lower, "eprocess.lower")
        upper = _number(self.upper, "eprocess.upper")
        width = upper - lower
        if lower >= upper or not math.isfinite(width) or width <= 0:
            raise ValueError("e-process bounds are numerically unsafe")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(
            self,
            "configuration",
            _freeze_object(self.configuration, "eprocess.configuration"),
        )
        if self.kind == "bounded_mean":
            if self.direction not in ("greater", "less"):
                raise ValueError("bounded-mean e-process requires a direction")
            boundary = _number(self.null_boundary, "eprocess.null_boundary")
            normalized = (boundary - lower) / width
            if (
                not lower < boundary < upper
                or not math.isfinite(normalized)
                or not 0 < normalized < 1
            ):
                raise ValueError("e-process null normalization is unsafe")
            if self.combiner is not None or self.children:
                raise ValueError("bounded-mean e-process cannot have children")
            object.__setattr__(self, "null_boundary", boundary)
        else:
            if self.direction is not None or self.null_boundary is not None:
                raise ValueError("equivalence parent cannot have direction or boundary")
            if self.combiner != "minimum" or len(self.children) != 2:
                raise ValueError("equivalence requires two children and minimum")
            if any(child.kind != "bounded_mean" for child in self.children):
                raise ValueError("equivalence children must be bounded-mean processes")

    @property
    def bounds(self) -> tuple[float, float]:
        return self.lower, self.upper

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "kind": self.kind,
            "backend": self.backend,
            "backend_version": self.backend_version,
            "normalization": self.normalization,
            "lower": self.lower,
            "upper": self.upper,
            "direction": self.direction,
            "null_boundary": self.null_boundary,
            "configuration": _thaw(self.configuration),
            "combiner": self.combiner,
            "children": [child.to_dict() for child in self.children],
        }

    @classmethod
    def from_dict(cls, raw: object) -> EProcessIR:
        fields = {
            "ir_version",
            "kind",
            "backend",
            "backend_version",
            "normalization",
            "lower",
            "upper",
            "direction",
            "null_boundary",
            "configuration",
            "combiner",
            "children",
        }
        data = _exact(raw, "e-process IR", fields)
        _version(data["ir_version"], "e-process IR")
        if not isinstance(data["configuration"], dict) or not isinstance(
            data["children"], list
        ):
            raise ValueError(
                "e-process configuration must be an object and children a list"
            )
        return cls(
            kind=data["kind"],
            backend=_text(data["backend"], "eprocess.backend"),
            backend_version=_positive_int(
                data["backend_version"], "eprocess.backend_version"
            ),
            normalization=_text(data["normalization"], "eprocess.normalization"),
            lower=_number(data["lower"], "eprocess.lower"),
            upper=_number(data["upper"], "eprocess.upper"),
            direction=data["direction"],
            null_boundary=data["null_boundary"],
            configuration=data["configuration"],
            combiner=data["combiner"],
            children=tuple(cls.from_dict(item) for item in data["children"]),
        )


@dataclass(frozen=True)
class CompilerPolicy(CanonicalIR):
    betting_strategy: Literal["adaptive_betting_v1", "grid_mixture_v1"] = (
        "adaptive_betting_v1"
    )
    adaptive_truncation: float = 0.5
    adaptive_mean_prior: float = 0.5
    adaptive_variance_prior: float = 0.25
    adaptive_variance_floor: float = 1e-15
    grid_fractions: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
    grid_weights: tuple[float, ...] = (1 / 6,) * 6

    def __post_init__(self) -> None:
        if self.betting_strategy not in ("adaptive_betting_v1", "grid_mixture_v1"):
            raise ValueError("unsupported compiler betting strategy")
        for name in (
            "adaptive_truncation",
            "adaptive_mean_prior",
            "adaptive_variance_prior",
            "adaptive_variance_floor",
        ):
            object.__setattr__(self, name, _number(getattr(self, name), f"policy.{name}"))
        if not 0 < self.adaptive_truncation < 1:
            raise ValueError("adaptive truncation must lie in (0, 1)")
        if (
            min(
                self.adaptive_mean_prior,
                self.adaptive_variance_prior,
                self.adaptive_variance_floor,
            )
            <= 0
        ):
            raise ValueError("adaptive prior constants must be positive")
        fractions = tuple(
            _number(item, "policy.grid_fractions") for item in self.grid_fractions
        )
        weights = tuple(_number(item, "policy.grid_weights") for item in self.grid_weights)
        if not fractions or any(not 0 < item <= 1 for item in fractions):
            raise ValueError("grid fractions must lie in (0, 1]")
        if len(weights) != len(fractions) or any(item < 0 for item in weights):
            raise ValueError("grid weights must be nonnegative and match fractions")
        if not math.isclose(sum(weights), 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("grid weights must sum to one")
        if not any(
            fraction < 1.0 and weight > 0.0
            for fraction, weight in zip(fractions, weights, strict=True)
        ):
            raise ValueError(
                "grid mixture must give positive weight to a fraction below one"
            )
        object.__setattr__(self, "grid_fractions", fractions)
        object.__setattr__(self, "grid_weights", weights)

    def backend_configuration(self) -> dict[str, Any]:
        if self.betting_strategy == "adaptive_betting_v1":
            return {
                "truncation": self.adaptive_truncation,
                "predictive_mean_prior": self.adaptive_mean_prior,
                "predictive_variance_prior": self.adaptive_variance_prior,
                "predictive_denominator_offset": 1.0,
                "variance_floor": self.adaptive_variance_floor,
            }
        return {"fractions": list(self.grid_fractions), "weights": list(self.grid_weights)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "betting_strategy": self.betting_strategy,
            "adaptive_truncation": self.adaptive_truncation,
            "adaptive_mean_prior": self.adaptive_mean_prior,
            "adaptive_variance_prior": self.adaptive_variance_prior,
            "adaptive_variance_floor": self.adaptive_variance_floor,
            "grid_fractions": list(self.grid_fractions),
            "grid_weights": list(self.grid_weights),
        }

    @classmethod
    def from_dict(cls, raw: object) -> CompilerPolicy:
        fields = {
            "betting_strategy",
            "adaptive_truncation",
            "adaptive_mean_prior",
            "adaptive_variance_prior",
            "adaptive_variance_floor",
            "grid_fractions",
            "grid_weights",
        }
        data = _exact(raw, "compiler policy", fields)
        if not isinstance(data["grid_fractions"], list) or not isinstance(
            data["grid_weights"], list
        ):
            raise ValueError("compiler policy grid fractions and weights must be arrays")
        return cls(
            betting_strategy=data["betting_strategy"],
            adaptive_truncation=_number(
                data["adaptive_truncation"], "policy.adaptive_truncation"
            ),
            adaptive_mean_prior=_number(
                data["adaptive_mean_prior"], "policy.adaptive_mean_prior"
            ),
            adaptive_variance_prior=_number(
                data["adaptive_variance_prior"], "policy.adaptive_variance_prior"
            ),
            adaptive_variance_floor=_number(
                data["adaptive_variance_floor"], "policy.adaptive_variance_floor"
            ),
            grid_fractions=tuple(data["grid_fractions"]),
            grid_weights=tuple(data["grid_weights"]),
        )


@dataclass(frozen=True)
class CompilerDiagnostic(CanonicalIR):
    severity: Literal["error", "warning", "note"]
    code: str
    path: str
    message: str
    hints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.severity not in ("error", "warning", "note"):
            raise ValueError("unsupported diagnostic severity")
        _text(self.code, "diagnostic.code")
        if not isinstance(self.path, str):
            raise ValueError("diagnostic.path must be a string")
        _text(self.message, "diagnostic.message")
        if not isinstance(self.hints, (tuple, list)):
            raise ValueError("diagnostic hints must be a sequence of strings")
        hints = tuple(self.hints)
        if any(not isinstance(item, str) or not item.strip() for item in hints):
            raise ValueError("diagnostic hints must be nonempty strings")
        object.__setattr__(self, "hints", hints)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "path": self.path,
            "message": self.message,
            "hints": list(self.hints),
        }

    @classmethod
    def from_dict(cls, raw: object) -> CompilerDiagnostic:
        data = _exact(
            raw,
            "compiler diagnostic",
            {"severity", "code", "path", "message", "hints"},
        )
        if not isinstance(data["hints"], list):
            raise ValueError("diagnostic.hints must be an array")
        return cls(
            severity=data["severity"],
            code=_text(data["code"], "diagnostic.code"),
            path=data["path"],
            message=_text(data["message"], "diagnostic.message"),
            hints=tuple(data["hints"]),
        )


@dataclass(frozen=True)
class CompiledVerification(CanonicalIR):
    claim: Claim
    verification: VerificationIR
    eprocess: EProcessIR
    source_digests: Mapping[str, FrozenJSON]
    compiler_version: str = COMPILER_VERSION
    compilation_digest: str = ""
    ir_version: int = field(default=IR_VERSION, init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.claim, Claim)
            or not isinstance(self.verification, VerificationIR)
            or not isinstance(self.eprocess, EProcessIR)
        ):
            raise ValueError("compiled verification contains invalid IR objects")
        _text(self.compiler_version, "compiled.compiler_version")
        if self.compiler_version != COMPILER_VERSION:
            raise ValueError(f"unsupported compiler version: {self.compiler_version}")
        source = _freeze_object(
            self.source_digests, "compiled.source_digests", required=True
        )
        thawed = _thaw(source)
        if set(thawed) != {"claim", "measurement_contract", "protocol"} or any(
            not isinstance(item, str)
            or len(item) != 64
            or any(character not in "0123456789abcdef" for character in item)
            for item in thawed.values()
        ):
            raise ValueError("compiled source digests are incomplete")
        if thawed["claim"] != self.claim.digest():
            raise ValueError("compiled claim source digest mismatch")
        object.__setattr__(self, "source_digests", source)
        self._validate_consistency()
        expected = canonical_digest(self._unsigned_dict())
        if self.compilation_digest and self.compilation_digest != expected:
            raise ValueError("compiled verification digest mismatch")
        object.__setattr__(self, "compilation_digest", expected)

    def _validate_consistency(self) -> None:
        claim = self.claim
        verification = self.verification
        eprocess = self.eprocess
        if verification.endpoint != claim.endpoint:
            raise ValueError("compiled claim and verification endpoint mismatch")
        if verification.estimand != claim.estimand:
            raise ValueError("compiled claim and verification estimand mismatch")
        if (
            verification.estimand == "probability"
            and verification.observation.kind != "bernoulli"
        ):
            raise ValueError("compiled probability estimand requires Bernoulli data")
        bounds = verification.observation.bounds
        if bounds is None:
            raise ValueError("compiled verification has an unsupported observation kind")
        if eprocess.bounds != bounds:
            raise ValueError("compiled observation and e-process bounds mismatch")

        hypothesis = claim.hypothesis
        if isinstance(hypothesis, OneSidedHypothesis):
            if eprocess.kind != "bounded_mean":
                raise ValueError("one-sided claim requires one bounded-mean e-process")
            if (
                eprocess.direction != hypothesis.direction
                or eprocess.null_boundary != hypothesis.null_boundary
            ):
                raise ValueError("compiled one-sided hypothesis and e-process mismatch")
            return

        if eprocess.kind != "equivalence":
            raise ValueError("equivalence claim requires an equivalence e-process")
        expected = (
            ("greater", hypothesis.lower),
            ("less", hypothesis.upper),
        )
        for child, (direction, boundary) in zip(eprocess.children, expected, strict=True):
            if child.bounds != bounds:
                raise ValueError("equivalence child and observation bounds mismatch")
            if (
                child.backend != eprocess.backend
                or child.backend_version != eprocess.backend_version
                or child.normalization != eprocess.normalization
                or child.configuration != eprocess.configuration
            ):
                raise ValueError("equivalence child backend differs from its parent")
            if child.direction != direction or child.null_boundary != boundary:
                raise ValueError("compiled equivalence hypothesis and e-process mismatch")

    def _unsigned_dict(self) -> dict[str, Any]:
        return {
            "ir_version": self.ir_version,
            "claim": self.claim.to_dict(),
            "verification": self.verification.to_dict(),
            "eprocess": self.eprocess.to_dict(),
            "source_digests": _thaw(self.source_digests),
            "compiler_version": self.compiler_version,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._unsigned_dict(), "compilation_digest": self.compilation_digest}

    @classmethod
    def from_dict(cls, raw: object) -> CompiledVerification:
        fields = {
            "ir_version",
            "claim",
            "verification",
            "eprocess",
            "source_digests",
            "compiler_version",
            "compilation_digest",
        }
        data = _exact(raw, "compiled verification", fields)
        _version(data["ir_version"], "compiled verification")
        if not isinstance(data["source_digests"], dict):
            raise ValueError("compiled source_digests must be a JSON object")
        return cls(
            claim=Claim.from_dict(data["claim"]),
            verification=VerificationIR.from_dict(data["verification"]),
            eprocess=EProcessIR.from_dict(data["eprocess"]),
            source_digests=data["source_digests"],
            compiler_version=_text(data["compiler_version"], "compiled.compiler_version"),
            compilation_digest=_text(
                data["compilation_digest"], "compiled.compilation_digest"
            ),
        )


@dataclass(frozen=True)
class CompilationResult(CanonicalIR):
    artifact: CompiledVerification | None
    diagnostics: tuple[CompilerDiagnostic, ...]

    def __post_init__(self) -> None:
        if self.artifact is not None and not isinstance(
            self.artifact, CompiledVerification
        ):
            raise ValueError("compilation result artifact must be CompiledVerification")
        if not isinstance(self.diagnostics, tuple) or any(
            not isinstance(item, CompilerDiagnostic) for item in self.diagnostics
        ):
            raise ValueError(
                "compilation result diagnostics must be a tuple of diagnostics"
            )
        has_error = any(item.severity == "error" for item in self.diagnostics)
        if (self.artifact is None) != has_error:
            raise ValueError(
                "compilation result must contain an artifact exactly when no error remains"
            )

    @property
    def ok(self) -> bool:
        return self.artifact is not None and not any(
            item.severity == "error" for item in self.diagnostics
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "artifact": self.artifact.to_dict() if self.artifact is not None else None,
            "diagnostics": [item.to_dict() for item in self.diagnostics],
        }

    @classmethod
    def from_dict(cls, raw: object) -> CompilationResult:
        data = _exact(raw, "compilation result", {"ok", "artifact", "diagnostics"})
        if not isinstance(data["ok"], bool):
            raise ValueError("compilation result ok must be a boolean")
        if not isinstance(data["diagnostics"], list):
            raise ValueError("compilation result diagnostics must be an array")
        result = cls(
            artifact=(
                None
                if data["artifact"] is None
                else CompiledVerification.from_dict(data["artifact"])
            ),
            diagnostics=tuple(
                CompilerDiagnostic.from_dict(item) for item in data["diagnostics"]
            ),
        )
        if data["ok"] != result.ok:
            raise ValueError("compilation result ok is inconsistent with its contents")
        return result
