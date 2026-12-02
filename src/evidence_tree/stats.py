"""Betting e-processes for bounded conditional means.

Every bet is predictable: its stake is computed before the next observation.
For a normalized greater-than claim with null boundary ``m``, the update is
``E_t = E_(t-1) * (1 + lambda_t * (X_t - m))``.  Restricting the stake keeps
the factor nonnegative, while the conditional-mean null makes the process a
test supermartingale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from evidence_tree.ir import EProcessIR

AFFINE_NORMALIZATION_V1 = "affine_to_unit_interval_v1"
EPROCESS_BACKEND_VERSION = 1
GRID_MIXTURE_V1 = "grid_mixture_v1"
ADAPTIVE_BETTING_V1 = "adaptive_betting_v1"
DEFAULT_GRID_FRACTIONS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
DEFAULT_GRID_WEIGHTS: tuple[float, ...] = (1 / 6,) * 6
DEFAULT_ADAPTIVE_CONFIGURATION: dict[str, float] = {
    "truncation": 0.5,
    "predictive_mean_prior": 0.5,
    "predictive_variance_prior": 0.25,
    "predictive_denominator_offset": 1.0,
    "variance_floor": 1e-15,
}


class EProcess(Protocol):
    method: str
    version: int

    @property
    def log_e_value(self) -> float: ...

    @property
    def observations(self) -> int: ...

    def update(self, value: float) -> float: ...

    def snapshot(self) -> dict[str, Any]: ...

    def clone(self) -> EProcess: ...


def _finite_number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{path} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{path} must be a finite number")
    return result


def _exact_configuration(
    ir: EProcessIR, required: set[str], backend: str
) -> dict[str, object]:
    configuration = dict(ir.configuration)
    missing = sorted(required - set(configuration))
    unknown = sorted(set(configuration) - required)
    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unknown:
            details.append("unknown fields: " + ", ".join(unknown))
        raise ValueError(f"{backend} configuration has " + "; ".join(details))
    return configuration


def _numeric_sequence(value: object, path: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{path} must be an array of finite numbers")
    return tuple(
        _finite_number(item, f"{path}[{index}]") for index, item in enumerate(value)
    )


def _validate_ir_identity(ir: EProcessIR) -> None:
    if ir.normalization != AFFINE_NORMALIZATION_V1:
        raise ValueError(f"unsupported e-process normalization: {ir.normalization}")
    if ir.backend not in (GRID_MIXTURE_V1, ADAPTIVE_BETTING_V1):
        raise ValueError(f"unknown e-process backend: {ir.backend}")
    if ir.backend_version != EPROCESS_BACKEND_VERSION:
        raise ValueError(f"unsupported {ir.backend} backend version: {ir.backend_version}")


def _normalized(ir: EProcessIR, value: float) -> tuple[float, float]:
    lower, upper = ir.bounds
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"observation {value!r} is outside [{lower}, {upper}]")
    x = (value - lower) / (upper - lower)
    assert ir.null_boundary is not None
    boundary = (ir.null_boundary - lower) / (upper - lower)
    if ir.direction == "less":
        x, boundary = 1.0 - x, 1.0 - boundary
    if not (
        math.isfinite(x)
        and 0.0 <= x <= 1.0
        and math.isfinite(boundary)
        and 0.0 < boundary < 1.0
    ):
        raise ArithmeticError("affine normalization produced an unsafe value")
    maximal_stake = 1.0 / boundary
    if not math.isfinite(maximal_stake):
        raise ValueError("normalized null boundary is too close to the support edge")
    return x, boundary


def _logsumexp(values: tuple[float, ...]) -> float:
    finite = [value for value in values if value != -math.inf]
    if not finite:
        return -math.inf
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


def _weighted_logsumexp(log_values: tuple[float, ...], weights: tuple[float, ...]) -> float:
    terms = tuple(
        -math.inf if weight == 0.0 or value == -math.inf else math.log(weight) + value
        for value, weight in zip(log_values, weights, strict=True)
    )
    # The IR accepts weights whose sum is one up to floating-point tolerance.
    # Renormalizing by that represented sum preserves a unit initial wealth and
    # makes the configured relative weights an exact convex mixture.
    return _logsumexp(terms) - math.log(sum(weights))


@dataclass
class GridMixtureEProcess:
    ir: EProcessIR
    fractions: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.fractions or any(
            not math.isfinite(fraction) or not 0 < fraction <= 1
            for fraction in self.fractions
        ):
            raise ValueError("grid fractions must lie in (0, 1]")
        if len(self.weights) != len(self.fractions) or any(
            not math.isfinite(weight) or weight < 0 for weight in self.weights
        ):
            raise ValueError("grid weights must be nonnegative and match fractions")
        if not math.isclose(sum(self.weights), 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("grid weights must sum to one")
        self._logs = tuple(0.0 for _ in self.fractions)
        self._observations = 0
        self._last_factors = tuple(1.0 for _ in self.fractions)

    @property
    def method(self) -> str:
        return self.ir.backend

    @property
    def version(self) -> int:
        return self.ir.backend_version

    @property
    def observations(self) -> int:
        return self._observations

    @property
    def log_e_value(self) -> float:
        return _weighted_logsumexp(self._logs, self.weights)

    def update(self, value: float) -> float:
        x, boundary = _normalized(self.ir, value)
        maximal_stake = 1.0 / boundary
        logs: list[float] = []
        factors: list[float] = []
        for previous, fraction in zip(self._logs, self.fractions, strict=True):
            factor = 1.0 + fraction * maximal_stake * (x - boundary)
            if not math.isfinite(factor):
                raise ArithmeticError("a betting factor became non-finite")
            if factor < -1e-14:
                raise ArithmeticError("a betting factor became negative")
            factor = max(0.0, factor)
            factors.append(factor)
            if previous == -math.inf or factor == 0:
                logs.append(-math.inf)
            else:
                updated = previous + math.log(factor)
                if not math.isfinite(updated):
                    raise ArithmeticError("component log wealth became non-finite")
                logs.append(updated)
        self._logs = tuple(logs)
        self._last_factors = tuple(factors)
        self._observations += 1
        return self.log_e_value

    def snapshot(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "version": self.version,
            "observations": self.observations,
            "log_e_value": self.log_e_value,
            "fractions": list(self.fractions),
            "weights": list(self.weights),
            "component_log_wealth": [None if x == -math.inf else x for x in self._logs],
            "last_factors": list(self._last_factors),
        }

    def clone(self) -> EProcess:
        cloned = GridMixtureEProcess(self.ir, self.fractions, self.weights)
        cloned._logs = self._logs
        cloned._observations = self._observations
        cloned._last_factors = self._last_factors
        return cloned


@dataclass
class AdaptiveBettingEProcess:
    """A variance-adaptive predictable plug-in betting process.

    The shrunken mean and variance use only the past.  The plug-in stake is
    a clipped Kelly approximation.  The versioned configuration chooses the
    clipping fraction (one half by default); validity does not depend on the
    approximation being optimal.
    """

    ir: EProcessIR
    truncation: float
    predictive_mean_prior: float
    predictive_variance_prior: float
    predictive_denominator_offset: float
    variance_floor: float

    def __post_init__(self) -> None:
        if not 0 < self.truncation < 1:
            raise ValueError("truncation must lie in (0, 1)")
        if (
            min(
                self.predictive_mean_prior,
                self.predictive_variance_prior,
                self.predictive_denominator_offset,
                self.variance_floor,
            )
            <= 0
        ):
            raise ValueError("adaptive betting constants must be positive")
        self._observations = 0
        self._sum = 0.0
        self._mean = 0.0
        self._m2 = 0.0
        self._log_e = 0.0
        self._last_lambda = 0.0
        self._last_predictive_mean = (
            self.predictive_mean_prior / self.predictive_denominator_offset
        )
        self._last_predictive_variance = (
            self.predictive_variance_prior / self.predictive_denominator_offset
        )

    @property
    def method(self) -> str:
        return self.ir.backend

    @property
    def version(self) -> int:
        return self.ir.backend_version

    @property
    def observations(self) -> int:
        return self._observations

    @property
    def log_e_value(self) -> float:
        return self._log_e

    def update(self, value: float) -> float:
        x, boundary = _normalized(self.ir, value)
        denominator = self._observations + self.predictive_denominator_offset
        predictive_mean = (self.predictive_mean_prior + self._sum) / denominator
        predictive_variance = (self.predictive_variance_prior + self._m2) / denominator
        edge = max(0.0, predictive_mean - boundary)
        kelly = edge / max(self.variance_floor, predictive_variance + edge * edge)
        maximal_stake = 1.0 / boundary
        stake = min(self.truncation * maximal_stake, kelly)
        factor = 1.0 + stake * (x - boundary)
        if not math.isfinite(factor) or factor <= 0:
            raise ArithmeticError("adaptive betting factor must stay positive")
        updated_log_e = self._log_e + math.log(factor)
        if not math.isfinite(updated_log_e):
            raise ArithmeticError("adaptive log wealth became non-finite")
        self._log_e = updated_log_e
        self._last_lambda = stake
        self._last_predictive_mean = predictive_mean
        self._last_predictive_variance = predictive_variance

        self._observations += 1
        self._sum += x
        delta = x - self._mean
        self._mean += delta / self._observations
        self._m2 += delta * (x - self._mean)
        return self._log_e

    def snapshot(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "version": self.version,
            "observations": self.observations,
            "log_e_value": self.log_e_value,
            "lambda": self._last_lambda,
            "predictive_mean": self._last_predictive_mean,
            "predictive_variance": self._last_predictive_variance,
            "truncation": self.truncation,
            "predictive_mean_prior": self.predictive_mean_prior,
            "predictive_variance_prior": self.predictive_variance_prior,
            "predictive_denominator_offset": self.predictive_denominator_offset,
            "variance_floor": self.variance_floor,
        }

    def clone(self) -> EProcess:
        cloned = AdaptiveBettingEProcess(
            self.ir,
            self.truncation,
            self.predictive_mean_prior,
            self.predictive_variance_prior,
            self.predictive_denominator_offset,
            self.variance_floor,
        )
        cloned._observations = self._observations
        cloned._sum = self._sum
        cloned._mean = self._mean
        cloned._m2 = self._m2
        cloned._log_e = self._log_e
        cloned._last_lambda = self._last_lambda
        cloned._last_predictive_mean = self._last_predictive_mean
        cloned._last_predictive_variance = self._last_predictive_variance
        return cloned


@dataclass
class EquivalenceEProcess:
    lower: EProcess
    upper: EProcess
    method: str
    version: int = 1

    @property
    def observations(self) -> int:
        return self.lower.observations

    @property
    def log_e_value(self) -> float:
        return min(self.lower.log_e_value, self.upper.log_e_value)

    def update(self, value: float) -> float:
        self.lower.update(value)
        self.upper.update(value)
        return self.log_e_value

    def snapshot(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "version": self.version,
            "observations": self.observations,
            "log_e_value": self.log_e_value,
            "lower_log_e_value": self.lower.log_e_value,
            "upper_log_e_value": self.upper.log_e_value,
            "components": [self.lower.snapshot(), self.upper.snapshot()],
        }

    def clone(self) -> EProcess:
        return EquivalenceEProcess(
            lower=self.lower.clone(),
            upper=self.upper.clone(),
            method=self.method,
            version=self.version,
        )


def _grid_configuration(ir: EProcessIR) -> tuple[tuple[float, ...], tuple[float, ...]]:
    configuration = _exact_configuration(ir, {"fractions", "weights"}, GRID_MIXTURE_V1)
    fractions = _numeric_sequence(configuration["fractions"], "grid_mixture_v1.fractions")
    weights = _numeric_sequence(configuration["weights"], "grid_mixture_v1.weights")
    if not fractions or any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError("grid fractions must lie in (0, 1]")
    if len(weights) != len(fractions) or any(weight < 0 for weight in weights):
        raise ValueError("grid weights must be nonnegative and match fractions")
    if not math.isclose(sum(weights), 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("grid weights must sum to one")
    if not any(
        fraction < 1.0 and weight > 0.0
        for fraction, weight in zip(fractions, weights, strict=True)
    ):
        raise ValueError("grid mixture must give positive weight to a fraction below one")
    return fractions, weights


def _adaptive_configuration(ir: EProcessIR) -> dict[str, float]:
    fields = {
        "truncation",
        "predictive_mean_prior",
        "predictive_variance_prior",
        "predictive_denominator_offset",
        "variance_floor",
    }
    raw = _exact_configuration(ir, fields, ADAPTIVE_BETTING_V1)
    configuration = {
        name: _finite_number(raw[name], f"adaptive_betting_v1.{name}") for name in fields
    }
    if not 0 < configuration["truncation"] < 1:
        raise ValueError("adaptive truncation must lie in (0, 1)")
    if (
        min(
            configuration["predictive_mean_prior"],
            configuration["predictive_variance_prior"],
            configuration["predictive_denominator_offset"],
            configuration["variance_floor"],
        )
        <= 0
    ):
        raise ValueError("adaptive betting constants must be positive")
    return configuration


def _instantiate_bounded_mean(ir: EProcessIR) -> EProcess:
    if ir.kind != "bounded_mean":
        raise ValueError("a leaf e-process must have kind='bounded_mean'")
    _validate_ir_identity(ir)
    assert ir.null_boundary is not None
    _normalized(ir, ir.null_boundary)
    if ir.backend == GRID_MIXTURE_V1:
        fractions, weights = _grid_configuration(ir)
        return GridMixtureEProcess(ir, fractions, weights)
    configuration = _adaptive_configuration(ir)
    return AdaptiveBettingEProcess(ir, **configuration)


def _same_eprocess_program(parent: EProcessIR, child: EProcessIR) -> bool:
    return (
        child.bounds == parent.bounds
        and child.backend == parent.backend
        and child.backend_version == parent.backend_version
        and child.normalization == parent.normalization
        and dict(child.configuration) == dict(parent.configuration)
    )


def instantiate_eprocess(ir: EProcessIR) -> EProcess:
    """Instantiate the exact, versioned statistical program described by ``ir``.

    The IR contains no alpha allocation or stopping threshold.  Those remain
    properties of the surrounding claim lifecycle; this evaluator only updates
    claim-level evidence.
    """

    if not isinstance(ir, EProcessIR):
        raise TypeError("instantiate_eprocess requires an EProcessIR")
    _validate_ir_identity(ir)
    if ir.kind == "bounded_mean":
        return _instantiate_bounded_mean(ir)

    if ir.combiner != "minimum" or len(ir.children) != 2:
        raise ValueError("equivalence requires exactly two children and minimum")
    lower_ir, upper_ir = ir.children
    if not all(_same_eprocess_program(ir, child) for child in ir.children):
        raise ValueError(
            "equivalence children must share the parent backend, configuration, "
            "normalization, and bounds"
        )
    if (
        lower_ir.direction != "greater"
        or upper_ir.direction != "less"
        or lower_ir.null_boundary is None
        or upper_ir.null_boundary is None
        or lower_ir.null_boundary >= upper_ir.null_boundary
    ):
        raise ValueError("equivalence children must be ordered greater/less boundary tests")
    if ir.backend == GRID_MIXTURE_V1:
        _grid_configuration(ir)
    else:
        _adaptive_configuration(ir)
    return EquivalenceEProcess(
        lower=_instantiate_bounded_mean(lower_ir),
        upper=_instantiate_bounded_mean(upper_ir),
        method=f"equivalence:{ir.backend}",
        version=ir.backend_version,
    )
