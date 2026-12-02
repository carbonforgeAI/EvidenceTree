from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evidence_tree.ir import EProcessIR
from evidence_tree.stats import (
    ADAPTIVE_BETTING_V1,
    AFFINE_NORMALIZATION_V1,
    DEFAULT_ADAPTIVE_CONFIGURATION,
    DEFAULT_GRID_FRACTIONS,
    DEFAULT_GRID_WEIGHTS,
    EPROCESS_BACKEND_VERSION,
    GRID_MIXTURE_V1,
    instantiate_eprocess,
)


def _configuration(backend: str) -> dict[str, object]:
    if backend == GRID_MIXTURE_V1:
        return {
            "fractions": list(DEFAULT_GRID_FRACTIONS),
            "weights": list(DEFAULT_GRID_WEIGHTS),
        }
    return dict(DEFAULT_ADAPTIVE_CONFIGURATION)


def _leaf(
    *,
    backend: str = ADAPTIVE_BETTING_V1,
    bounds: tuple[float, float] = (0.0, 1.0),
    null_boundary: float = 0.5,
    direction: str = "greater",
    configuration: dict[str, object] | None = None,
    backend_version: int = EPROCESS_BACKEND_VERSION,
    normalization: str = AFFINE_NORMALIZATION_V1,
) -> EProcessIR:
    return EProcessIR(
        kind="bounded_mean",
        backend=backend,
        backend_version=backend_version,
        normalization=normalization,
        lower=bounds[0],
        upper=bounds[1],
        direction=direction,  # type: ignore[arg-type]
        null_boundary=null_boundary,
        configuration=(
            configuration if configuration is not None else _configuration(backend)
        ),
    )


def _equivalence(
    *,
    backend: str = ADAPTIVE_BETTING_V1,
    bounds: tuple[float, float] = (-1.0, 1.0),
    lower_boundary: float = -0.25,
    upper_boundary: float = 0.25,
) -> EProcessIR:
    configuration = _configuration(backend)
    common = {
        "backend": backend,
        "backend_version": EPROCESS_BACKEND_VERSION,
        "normalization": AFFINE_NORMALIZATION_V1,
        "lower": bounds[0],
        "upper": bounds[1],
        "configuration": configuration,
    }
    lower = EProcessIR(
        kind="bounded_mean",
        **common,
        direction="greater",
        null_boundary=lower_boundary,
    )
    upper = EProcessIR(
        kind="bounded_mean",
        **common,
        direction="less",
        null_boundary=upper_boundary,
    )
    return EProcessIR(
        kind="equivalence",
        **common,
        combiner="minimum",
        children=(lower, upper),
    )


def _trajectory(ir: EProcessIR, values: list[float]) -> list[float]:
    process = instantiate_eprocess(ir)
    return [process.update(value) for value in values]


def test_weighted_grid_mixture_matches_one_step_hand_calculation() -> None:
    process = instantiate_eprocess(
        _leaf(
            backend=GRID_MIXTURE_V1,
            configuration={"fractions": [0.25, 0.5], "weights": [0.2, 0.8]},
        )
    )
    process.update(1.0)
    assert math.exp(process.log_e_value) == pytest.approx(0.2 * 1.25 + 0.8 * 1.5)
    assert process.snapshot()["weights"] == [0.2, 0.8]


def test_grid_mixture_has_unit_initial_wealth_with_tolerated_weight_roundoff() -> None:
    process = instantiate_eprocess(
        _leaf(
            backend=GRID_MIXTURE_V1,
            configuration={
                "fractions": [0.25, 0.5],
                "weights": [0.50000000000025, 0.50000000000025],
            },
        )
    )
    assert process.log_e_value == pytest.approx(0.0, abs=1e-15)


def test_grid_golden_trajectory_matches_version_one() -> None:
    actual = _trajectory(
        _leaf(
            backend=GRID_MIXTURE_V1,
            bounds=(-1.0, 2.0),
            null_boundary=0.25,
        ),
        [-0.5, 1.5, 0.75, -0.25],
    )
    assert actual == pytest.approx(
        [
            -0.29437106060257756,
            -0.015367477131121854,
            0.131681557734463,
            -0.06035262756022641,
        ],
        abs=1e-15,
    )


def test_adaptive_golden_trajectory_matches_version_one() -> None:
    actual = _trajectory(
        _leaf(bounds=(-1.0, 2.0), null_boundary=0.25),
        [-0.5, 1.5, 0.75, -0.25],
    )
    assert actual == pytest.approx(
        [
            -0.084557388028063,
            -0.084557388028063,
            -0.0034318432156946743,
            -0.14670383181656677,
        ],
        abs=1e-15,
    )


def test_adaptive_configuration_controls_the_predictable_stake() -> None:
    configuration = {
        "truncation": 0.25,
        "predictive_mean_prior": 1.5,
        "predictive_variance_prior": 0.1,
        "predictive_denominator_offset": 2.0,
        "variance_floor": 0.01,
    }
    process = instantiate_eprocess(_leaf(configuration=configuration))

    assert process.update(1.0) == pytest.approx(math.log(1.25))
    snapshot = process.snapshot()
    assert snapshot["lambda"] == pytest.approx(0.5)
    assert snapshot["predictive_mean"] == pytest.approx(0.75)
    assert snapshot["predictive_variance"] == pytest.approx(0.05)
    for name, expected in configuration.items():
        assert snapshot[name] == expected


def test_backend_configuration_rejects_integer_too_large_for_float() -> None:
    configuration = dict(DEFAULT_ADAPTIVE_CONFIGURATION)
    configuration["predictive_mean_prior"] = 10**1000

    with pytest.raises(ValueError, match="must be a finite number"):
        instantiate_eprocess(_leaf(configuration=configuration))


def test_less_direction_is_mirrored_greater_direction() -> None:
    greater = instantiate_eprocess(
        _leaf(
            backend=GRID_MIXTURE_V1,
            null_boundary=0.4,
            direction="greater",
        )
    )
    less = instantiate_eprocess(
        _leaf(
            backend=GRID_MIXTURE_V1,
            null_boundary=0.6,
            direction="less",
        )
    )
    for value in (0.1, 0.7, 0.2, 0.3):
        greater.update(value)
        less.update(1.0 - value)
    assert greater.log_e_value == pytest.approx(less.log_e_value)


def test_equivalence_uses_minimum_and_matches_golden_trajectory() -> None:
    process = instantiate_eprocess(_equivalence())
    actual = [process.update(value) for value in (0.0, 0.1, -0.1, 0.05)]
    assert actual == pytest.approx(
        [
            0.05715841383994862,
            0.1216969349775198,
            0.29704982245538125,
            0.42796877830027114,
        ],
        abs=1e-15,
    )
    snapshot = process.snapshot()
    assert snapshot["log_e_value"] == min(
        snapshot["lower_log_e_value"], snapshot["upper_log_e_value"]
    )


@given(
    st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False), min_size=1),
    st.floats(min_value=2.0, max_value=20.0, allow_nan=False),
    st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
)
def test_affine_bounds_invariance(values: list[float], scale: float, shift: float) -> None:
    unit = instantiate_eprocess(_leaf())
    affine = instantiate_eprocess(
        _leaf(
            bounds=(shift, shift + scale),
            null_boundary=shift + 0.5 * scale,
        )
    )
    for value in values:
        unit.update(value)
        affine.update(shift + scale * value)
    assert unit.log_e_value == pytest.approx(affine.log_e_value, abs=1e-12)


def test_out_of_bounds_rejected_before_update() -> None:
    process = instantiate_eprocess(_leaf())
    with pytest.raises(ValueError, match="outside"):
        process.update(1.1)
    assert process.observations == 0


@pytest.mark.parametrize(
    ("configuration", "message"),
    [
        ({"fractions": [0.5]}, "missing fields: weights"),
        (
            {"fractions": [0.5], "weights": [1.0], "surprise": 1},
            "unknown fields: surprise",
        ),
        ({"fractions": [0.5], "weights": [0.9]}, "sum to one"),
        ({"fractions": [0.0], "weights": [1.0]}, "fractions"),
        (
            {"fractions": [0.5, 1.0], "weights": [0.0, 1.0]},
            "positive weight",
        ),
    ],
)
def test_grid_configuration_fails_closed(
    configuration: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        instantiate_eprocess(_leaf(backend=GRID_MIXTURE_V1, configuration=configuration))


def test_adaptive_configuration_fails_closed() -> None:
    configuration = dict(DEFAULT_ADAPTIVE_CONFIGURATION)
    configuration["unversioned_knob"] = 1.0
    with pytest.raises(ValueError, match="unknown fields: unversioned_knob"):
        instantiate_eprocess(_leaf(configuration=configuration))

    configuration = dict(DEFAULT_ADAPTIVE_CONFIGURATION)
    configuration["variance_floor"] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        instantiate_eprocess(_leaf(configuration=configuration))

    configuration = dict(DEFAULT_ADAPTIVE_CONFIGURATION)
    configuration["truncation"] = 1.0
    with pytest.raises(ValueError, match="truncation"):
        instantiate_eprocess(_leaf(configuration=configuration))


def test_backend_version_and_normalization_fail_closed() -> None:
    with pytest.raises(ValueError, match="backend version"):
        instantiate_eprocess(_leaf(backend_version=2))
    with pytest.raises(ValueError, match="normalization"):
        instantiate_eprocess(_leaf(normalization="unknown_affine_transform"))


def test_equivalence_rejects_child_program_tampering() -> None:
    parent = _equivalence()
    altered_child = _leaf(
        backend=GRID_MIXTURE_V1,
        bounds=parent.bounds,
        null_boundary=-0.25,
        direction="greater",
    )
    tampered = EProcessIR(
        kind="equivalence",
        backend=parent.backend,
        backend_version=parent.backend_version,
        normalization=parent.normalization,
        lower=parent.lower,
        upper=parent.upper,
        configuration=parent.configuration,
        combiner="minimum",
        children=(altered_child, parent.children[1]),
    )
    with pytest.raises(ValueError, match="share the parent backend"):
        instantiate_eprocess(tampered)


def test_numerically_unusable_boundary_fails_before_observation() -> None:
    ir = _leaf(null_boundary=5e-324)
    with pytest.raises(ValueError, match="too close"):
        instantiate_eprocess(ir)
