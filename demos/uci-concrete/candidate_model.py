"""Safe declarative candidate models shared by discovery and confirmation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

SOURCE_FEATURES = (
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age_days",
)
SAFE_FEATURE_MAPS = ("raw_v1", "raw_plus_log_age_v1", "quadratic_v1")

_ENGINEERED_NAMES = (
    "log1p_age_days",
    "sqrt_age_days",
    "total_binder",
    "water_to_binder_plus_one",
    "superplasticizer_to_water_plus_one",
)
_QUADRATIC_NAMES = (
    "cement_squared",
    "slag_squared",
    "fly_ash_squared",
    "water_squared",
    "superplasticizer_squared",
    "log1p_age_squared",
    "cement_x_log1p_age",
    "slag_x_log1p_age",
    "fly_ash_x_log1p_age",
    "water_x_log1p_age",
    "binder_x_log1p_age",
)


def basis_feature_names(feature_map: str) -> tuple[str, ...]:
    if feature_map == "raw_v1":
        return SOURCE_FEATURES
    if feature_map == "raw_plus_log_age_v1":
        return (*SOURCE_FEATURES, "log1p_age_days")
    if feature_map == "quadratic_v1":
        return (*SOURCE_FEATURES, *_ENGINEERED_NAMES, *_QUADRATIC_NAMES)
    raise ValueError(f"unsupported feature_map: {feature_map!r}")


def design_matrix(x: np.ndarray, feature_map: str) -> np.ndarray:
    """Apply one versioned feature map to raw rows in SOURCE_FEATURES order."""

    raw = np.asarray(x, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(SOURCE_FEATURES):
        raise ValueError(
            f"raw candidate inputs must have shape (n, {len(SOURCE_FEATURES)})"
        )
    if not np.all(np.isfinite(raw)):
        raise ValueError("raw candidate inputs must be finite")
    if feature_map == "raw_v1":
        return raw.copy()

    cement, slag, fly_ash, water, superplasticizer, _, _, age = raw.T
    if np.any(age < 0):
        raise ValueError("age_days must be nonnegative")
    log_age = np.log1p(age)
    if feature_map == "raw_plus_log_age_v1":
        return np.column_stack((raw, log_age))
    if feature_map != "quadratic_v1":
        raise ValueError(f"unsupported feature_map: {feature_map!r}")

    binder = cement + slag + fly_ash
    engineered = np.column_stack(
        (
            log_age,
            np.sqrt(age),
            binder,
            water / (binder + 1.0),
            superplasticizer / (water + 1.0),
            cement**2,
            slag**2,
            fly_ash**2,
            water**2,
            superplasticizer**2,
            log_age**2,
            cement * log_age,
            slag * log_age,
            fly_ash * log_age,
            water * log_age,
            binder * log_age,
        )
    )
    result = np.column_stack((raw, engineered))
    if not np.all(np.isfinite(result)):
        raise ValueError("feature map produced non-finite values")
    return result


def fit_standardized_candidate(
    x: np.ndarray,
    y: np.ndarray,
    *,
    candidate_name: str,
    feature_map: str,
    ridge_lambda: float,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    design = design_matrix(x, feature_map)
    target = np.asarray(y, dtype=float)
    if target.ndim != 1 or len(target) != len(design):
        raise ValueError("candidate targets must be one-dimensional and match inputs")
    if not np.all(np.isfinite(target)):
        raise ValueError("candidate targets must be finite")
    if not isinstance(candidate_name, str) or not candidate_name:
        raise ValueError("candidate_name must be nonempty")
    ridge = float(ridge_lambda)
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge_lambda must be finite and nonnegative")

    means = design.mean(axis=0)
    scales = design.std(axis=0)
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("a candidate basis feature has zero or invalid variance")
    standardized = (design - means) / scales
    intercept = float(target.mean())
    gram = standardized.T @ standardized + ridge * np.eye(design.shape[1])
    coefficients = np.linalg.solve(gram, standardized.T @ (target - intercept))
    candidate: dict[str, Any] = {
        "schema_version": 2,
        "model_type": "standardized_linear_basis",
        "candidate_name": candidate_name,
        "source_features": list(SOURCE_FEATURES),
        "feature_map": feature_map,
        "basis_features": list(basis_feature_names(feature_map)),
        "baseline_prediction": intercept,
        "intercept": intercept,
        "coefficients": [float(value) for value in coefficients],
        "feature_means": [float(value) for value in means],
        "feature_scales": [float(value) for value in scales],
        "ridge_lambda": ridge,
        "training_rows": len(target),
    }
    if provenance is not None:
        candidate.update(dict(provenance))
    validate_candidate(candidate)
    return candidate


def validate_candidate(candidate: Mapping[str, Any]) -> None:
    if candidate.get("schema_version") != 2:
        raise ValueError("candidate schema_version must be 2")
    if candidate.get("model_type") != "standardized_linear_basis":
        raise ValueError("candidate model_type is unsupported")
    if tuple(candidate.get("source_features", ())) != SOURCE_FEATURES:
        raise ValueError("candidate source feature schema differs from the provider")
    feature_map = candidate.get("feature_map")
    if not isinstance(feature_map, str) or feature_map not in SAFE_FEATURE_MAPS:
        raise ValueError("candidate feature_map is unsupported")
    expected_names = basis_feature_names(feature_map)
    if tuple(candidate.get("basis_features", ())) != expected_names:
        raise ValueError("candidate basis feature schema differs from its feature map")
    for name in ("candidate_name",):
        if not isinstance(candidate.get(name), str) or not candidate[name]:
            raise ValueError(f"candidate {name} must be nonempty")
    for name in ("baseline_prediction", "intercept", "ridge_lambda"):
        value = candidate.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"candidate {name} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"candidate {name} must be finite")
    if float(candidate["ridge_lambda"]) < 0:
        raise ValueError("candidate ridge_lambda must be nonnegative")
    for name in ("coefficients", "feature_means", "feature_scales"):
        values = candidate.get(name)
        if not isinstance(values, list) or len(values) != len(expected_names):
            raise ValueError(f"candidate {name} has the wrong shape")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in values
        ):
            raise ValueError(f"candidate {name} must contain finite numbers")
    if any(float(value) <= 0 for value in candidate["feature_scales"]):
        raise ValueError("candidate feature_scales must be positive")


def predict_candidate(candidate: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    validate_candidate(candidate)
    design = design_matrix(x, str(candidate["feature_map"]))
    means = np.asarray(candidate["feature_means"], dtype=float)
    scales = np.asarray(candidate["feature_scales"], dtype=float)
    coefficients = np.asarray(candidate["coefficients"], dtype=float)
    result = float(candidate["intercept"]) + ((design - means) / scales) @ coefficients
    if not np.all(np.isfinite(result)):
        raise ValueError("candidate produced a non-finite prediction")
    return result
