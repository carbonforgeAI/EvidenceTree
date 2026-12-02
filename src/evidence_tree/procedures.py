"""Sequential multiple-testing procedures."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, TypeAlias


def inverse_square_gamma(index: int) -> float:
    if index < 1:
        raise ValueError("procedure indices start at one")
    return 6.0 / (math.pi * math.pi * index * index)


def _alpha(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("alpha must be a finite number in (0, 1)")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError("alpha must be a finite number in (0, 1)") from None
    if not math.isfinite(result) or not 0 < result < 1:
        raise ValueError("alpha must lie in (0, 1)")
    return result


@dataclass(frozen=True)
class AlphaSpendingFWER:
    """FWER control by summable allocation and Ville's inequality."""

    alpha: float = 0.05
    name: Literal["alpha_spending_fwer"] = field(default="alpha_spending_fwer", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "alpha", _alpha(self.alpha))

    def allocation(self, index: int, prior_supports: int = 0) -> float:
        del prior_supports
        return self.alpha * inverse_square_gamma(index)

    def to_dict(self) -> dict[str, float | str]:
        return {"name": self.name, "alpha": self.alpha, "gamma": "inverse_square"}


@dataclass(frozen=True)
class ELOND:
    """e-LOND online FDR control under arbitrary dependence."""

    alpha: float = 0.05
    name: Literal["e_lond"] = field(default="e_lond", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "alpha", _alpha(self.alpha))

    def allocation(self, index: int, prior_supports: int) -> float:
        if prior_supports < 0 or prior_supports >= index:
            raise ValueError("prior_supports must be in [0, index)")
        return self.alpha * inverse_square_gamma(index) * (prior_supports + 1)

    def to_dict(self) -> dict[str, float | str]:
        return {"name": self.name, "alpha": self.alpha, "gamma": "inverse_square"}


Procedure: TypeAlias = AlphaSpendingFWER | ELOND


def procedure_from_dict(raw: object) -> Procedure:
    if not isinstance(raw, dict):
        raise ValueError("procedure must be a JSON object")
    expected = {"name", "alpha", "gamma"}
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unknown:
            details.append("unknown fields: " + ", ".join(unknown))
        raise ValueError("procedure has " + "; ".join(details))

    name = raw["name"]
    if not isinstance(name, str):
        raise ValueError("procedure.name must be a string")
    gamma = raw["gamma"]
    if gamma != "inverse_square":
        raise ValueError("procedure.gamma must be 'inverse_square'")
    try:
        alpha = _alpha(raw["alpha"])
    except ValueError as exc:
        raise ValueError(f"procedure.{exc}") from None
    if name == "alpha_spending_fwer":
        return AlphaSpendingFWER(alpha)
    if name == "e_lond":
        return ELOND(alpha)
    raise ValueError(f"unknown procedure: {name}")
