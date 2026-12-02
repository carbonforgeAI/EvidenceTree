from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from evidence_tree import ELOND, AlphaSpendingFWER
from evidence_tree.procedures import Procedure, inverse_square_gamma, procedure_from_dict


def test_inverse_square_gamma_is_summable() -> None:
    assert sum(inverse_square_gamma(i) for i in range(1, 100_000)) == pytest.approx(
        1.0, abs=1e-5
    )


def test_fwer_ignores_prior_rejections() -> None:
    procedure = AlphaSpendingFWER(0.05)
    assert procedure.allocation(3, 0) == procedure.allocation(3, 2)


def test_elond_uses_only_prior_rejections() -> None:
    procedure = ELOND(0.05)
    base = 0.05 * 6 / (math.pi * math.pi * 9)
    assert procedure.allocation(3, 0) == pytest.approx(base)
    assert procedure.allocation(3, 2) == pytest.approx(3 * base)
    with pytest.raises(ValueError):
        procedure.allocation(3, 3)


@pytest.mark.parametrize(
    ("procedure", "name"),
    [
        (AlphaSpendingFWER(0.03), "alpha_spending_fwer"),
        (ELOND(0.04), "e_lond"),
    ],
)
def test_procedure_round_trip_is_exact(procedure: Procedure, name: str) -> None:
    parsed = procedure_from_dict(procedure.to_dict())
    assert parsed == procedure
    assert parsed.name == name


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"name": "e_lond", "alpha": 0.05},
        {
            "name": "e_lond",
            "alpha": 0.05,
            "gamma": "inverse_square",
            "extra": True,
        },
        {"name": "e_lond", "alpha": True, "gamma": "inverse_square"},
        {"name": "e_lond", "alpha": float("inf"), "gamma": "inverse_square"},
        {"name": "e_lond", "alpha": 0.05, "gamma": "constant"},
        {"name": "per_claim", "alpha": 0.05, "gamma": "inverse_square"},
    ],
)
def test_procedure_parser_rejects_noncanonical_or_unsupported_input(raw: object) -> None:
    with pytest.raises(ValueError):
        procedure_from_dict(raw)


@pytest.mark.parametrize("procedure_type", [AlphaSpendingFWER, ELOND])
@pytest.mark.parametrize("alpha", [-0.1, 0.0, 1.0, 2.0, float("inf"), float("nan")])
def test_procedures_reject_invalid_alpha(
    procedure_type: Callable[[float], Procedure], alpha: float
) -> None:
    with pytest.raises(ValueError):
        procedure_type(alpha)


@pytest.mark.parametrize("procedure_type", [AlphaSpendingFWER, ELOND])
def test_procedures_reject_unrepresentable_alpha(
    procedure_type: Callable[[float], Procedure],
) -> None:
    with pytest.raises(ValueError):
        procedure_type(10**1000)
    with pytest.raises(ValueError):
        procedure_from_dict(
            {
                "name": procedure_type().name,
                "alpha": 10**1000,
                "gamma": "inverse_square",
            }
        )
