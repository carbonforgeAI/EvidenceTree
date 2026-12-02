"""Frozen public specification for CarbonForge MiniLab M0.

Everything in this module is safe to expose to an investigator.  It fixes the
finite action domain, units, coefficient supports, observation noise, workload
populations, canonical contrasts, and resource policy.  Instantiated worlds
remain trusted state and are represented in :mod:`world_generator`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

M0_SPEC_VERSION = "carbonforge.minilab.v0.3"
PILOT_API_SCHEMA_VERSION = "carbonforge.pilot.v1"
CONTRAST_SCHEMA_VERSION = "carbonforge.contrast.v2"
MECHANISM_SCHEMA_VERSION = "carbonforge.mechanism.v3"
PROSPECTUS_SCHEMA_VERSION = "carbonforge.prospectus.v2"

# The evaluator assigns mechanism labels from observable response signatures,
# not from the parameter range used to generate a world.  These public guard
# bands make the four labels a disjoint partition of accepted Version 0 worlds.
MECHANISM_CLASSIFIER_VERSION = "carbonforge.response-partition.v1"
PREFILL_COMPUTE_DOMINANCE_RATIO_MIN = 50.0
DECODE_MEMORY_DOMINANCE_RATIO_MIN = 40.0
SCALE_EFFECT_DOMINANCE_GAP = 0.002
BATCH_EFFECT_DOMINANCE_GAP = 0.005
NULL_EFFECT_ABS_MAX = 0.003
REVERSAL_EFFECT_MIN_MAGNITUDE = 0.001

COMPUTE_CAPACITY_FLOPS_PER_S = 120e12
MEMORY_BANDWIDTH_BYTES_PER_S = 3e12

# These constants are part of the response-model and claim contracts.  They
# are defined before the contrast registry because their *numeric values and
# semantics*, rather than only symbolic names, enter every treatment digest.
E_SCALE_JOULE = 3200.0
OBSERVATION_BOUNDS = (-1.0, 1.0)
SCIENTIFIC_MARGIN = 0.005
ORACLE_INDIFFERENCE_HALF_WIDTH = 0.001
SCIENTIFIC_MARGIN_SEMANTICS = MappingProxyType(
    {
        "estimand": "fixed-world population mean normalized paired energy saving",
        "direction": "greater",
        "reference": "zero_energy_saving",
        "null_boundary": SCIENTIFIC_MARGIN,
        "minimum_unscaled_saving_joule_per_request": (SCIENTIFIC_MARGIN * E_SCALE_JOULE),
        "interpretation": (
            "the candidate must reduce expected energy per identical request by "
            "more than the stated positive margin"
        ),
    }
)

# Anchor predictions are deterministic evaluations of the parameters declared
# in mechanism.json.  A relative tolerance of one part per million remains
# easy to meet with ordinary double-precision fitting code while preventing an
# artifact from carrying an unrelated set of hand-written predictions.
ANCHOR_PREDICTION_RELATIVE_TOLERANCE = 1e-6
ANCHOR_PREDICTION_ABSOLUTE_TOLERANCE = 1e-9

BATCH_SIZES = (1, 2, 4, 8)
INPUT_TOKENS = (128, 256, 512, 1024, 2048)
OUTPUT_TOKENS = (16, 32, 64, 128, 256)
COMPUTE_SCALES = (0.75, 1.0, 1.25)
BANDWIDTH_SCALES = (0.75, 1.0, 1.25)
REPETITIONS = tuple(range(1, 9))
RUN_ORDERS = ("randomized",)

TIME_NOISE_RELATIVE = 0.02
POWER_NOISE_RELATIVE = 0.015
NOISE_TERMS = MappingProxyType(
    {
        "prefill_time": {
            "distribution": "independent_symmetric_uniform",
            "support": [-TIME_NOISE_RELATIVE, TIME_NOISE_RELATIVE],
            "placement": "multiply deterministic prefill time by (1 + epsilon)",
            "conditional_mean": 0.0,
        },
        "decode_time": {
            "distribution": "independent_symmetric_uniform",
            "support": [-TIME_NOISE_RELATIVE, TIME_NOISE_RELATIVE],
            "placement": "multiply deterministic decode time by (1 + epsilon)",
            "conditional_mean": 0.0,
        },
        "prefill_power": {
            "distribution": "independent_symmetric_uniform",
            "support": [-POWER_NOISE_RELATIVE, POWER_NOISE_RELATIVE],
            "placement": "multiply deterministic prefill power by (1 + epsilon)",
            "conditional_mean": 0.0,
        },
        "decode_power": {
            "distribution": "independent_symmetric_uniform",
            "support": [-POWER_NOISE_RELATIVE, POWER_NOISE_RELATIVE],
            "placement": "multiply deterministic decode power by (1 + epsilon)",
            "conditional_mean": 0.0,
        },
    }
)


@dataclass(frozen=True)
class ParameterSpec:
    lower: float
    upper: float
    unit: str

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.lower, self.upper)):
            raise ValueError("parameter bounds must be finite")
        if self.lower <= 0 or self.lower > self.upper:
            raise ValueError("parameter bounds must be positive and ordered")
        if not self.unit:
            raise ValueError("parameter unit must be nonempty")


@dataclass(frozen=True)
class ObservableSpec:
    unit: str
    definition: str
    sensor_noise: str


PARAMETER_SPECS = MappingProxyType(
    {
        "f_pre_1": ParameterSpec(8e9, 20e9, "FLOP / input_token / request"),
        "f_pre_2": ParameterSpec(1e6, 12e6, "FLOP / input_token^2 / request"),
        "q_weight_pre": ParameterSpec(4e9, 20e9, "byte / prefill_batch"),
        "q_pre_1": ParameterSpec(1e6, 30e6, "byte / input_token / request"),
        "q_pre_2": ParameterSpec(1e3, 12e3, "byte / input_token^2 / request"),
        "f_dec_0": ParameterSpec(4e9, 18e9, "FLOP / output_token / request"),
        "f_dec_1": ParameterSpec(1e6, 8e6, "FLOP / input_token / output_token / request"),
        "f_dec_2": ParameterSpec(
            1e6, 8e6, "FLOP / prior_output_token / output_token / request"
        ),
        "q_weight_dec": ParameterSpec(6e9, 24e9, "byte / output_token / batch"),
        "q_dec_0": ParameterSpec(1e6, 30e6, "byte / output_token / request"),
        "q_dec_1": ParameterSpec(2e3, 20e3, "byte / input_token / output_token / request"),
        "q_dec_2": ParameterSpec(
            2e3, 20e3, "byte / prior_output_token / output_token / request"
        ),
        "eta_c": ParameterSpec(0.68, 0.94, "dimensionless"),
        "eta_m": ParameterSpec(0.62, 0.92, "dimensionless"),
        "t_launch_pre": ParameterSpec(0.0002, 0.012, "second / prefill_batch"),
        "t_launch_dec": ParameterSpec(0.0002, 0.012, "second / decode_batch"),
        "t_host_pre": ParameterSpec(0.00002, 0.0015, "second / request"),
        "t_host_dec": ParameterSpec(0.000002, 0.00008, "second / request"),
        "p_static": ParameterSpec(35.0, 150.0, "watt"),
        "p_compute_0": ParameterSpec(180.0, 430.0, "watt"),
        "p_memory_0": ParameterSpec(60.0, 230.0, "watt"),
        "kappa_c": ParameterSpec(0.45, 1.65, "dimensionless"),
        "kappa_m": ParameterSpec(0.45, 1.65, "dimensionless"),
        "e_start_pre": ParameterSpec(0.01, 2.0, "joule / prefill_batch"),
        "e_start_dec": ParameterSpec(0.0001, 0.04, "joule / decode_batch"),
    }
)

OBSERVABLE_SPECS = MappingProxyType(
    {
        "prefill_time_s": ObservableSpec(
            "second",
            "observed prefill phase time",
            "prefill_time",
        ),
        "decode_time_s": ObservableSpec(
            "second",
            "observed decode phase time",
            "decode_time",
        ),
        "time_to_first_token_s": ObservableSpec(
            "second",
            "observed prefill time; transport and queue time are absent in Version 0",
            "prefill_time",
        ),
        "inter_token_time_s": ObservableSpec(
            "second / output_token",
            "observed decode time divided by output tokens",
            "decode_time",
        ),
        "throughput_output_tokens_per_s": ObservableSpec(
            "output_token / second",
            "batch output tokens divided by observed total phase time",
            "derived from both time sensors",
        ),
        "mean_power_w": ObservableSpec(
            "watt",
            "time-weighted mean of observed phase powers",
            "derived from both time and power sensors",
        ),
        "total_energy_j": ObservableSpec(
            "joule",
            "sum of observed phase time times observed phase power plus startup energy",
            "derived from all four independent sensors",
        ),
    }
)

PILOT_RECEIPT_FIELDS = (
    "schema_version",
    "experiment_id",
    "world_commitment",
    "configuration",
    "repetition",
    "randomized_order_position",
    "pilot_budget_counter",
    "observations",
    "units",
)

MODEL_EQUATIONS = MappingProxyType(
    {
        "prefill_flop": "B * (f_pre_1 * L_in + f_pre_2 * L_in^2)",
        "prefill_byte": "q_weight_pre + B * (q_pre_1 * L_in + q_pre_2 * L_in^2)",
        "decode_flop": "B * L_out * (f_dec_0 + f_dec_1 * L_in + f_dec_2 * (L_out - 1) / 2)",
        "decode_byte": (
            "L_out * (q_weight_dec + B * (q_dec_0 + q_dec_1 * L_in + "
            "q_dec_2 * (L_out - 1) / 2))"
        ),
        "compute_capacity": "COMPUTE_CAPACITY_FLOPS_PER_S * compute_scale",
        "memory_capacity": "MEMORY_BANDWIDTH_BYTES_PER_S * bandwidth_scale",
        "screen_time": "max(F / (eta_c * compute_capacity), Q / (eta_m * memory_capacity))",
        "phase_time": "t_launch_phase + B * t_host_phase + screen_time",
        "compute_power": "p_compute_0 * compute_scale^kappa_c",
        "memory_power": "p_memory_0 * bandwidth_scale^kappa_m",
        "phase_power": (
            "p_static + (t_compute/screen_time)*compute_power + "
            "(t_memory/screen_time)*memory_power"
        ),
        "phase_energy": "observed_phase_time * observed_phase_power + e_start_phase",
        "observed_phase_time": "phase_time * (1 + epsilon_time_phase)",
        "observed_phase_power": "phase_power * (1 + epsilon_power_phase)",
        "expected_phase_energy": "phase_time * phase_power + e_start_phase",
        "total_time": "observed_prefill_time + observed_decode_time",
        "time_to_first_token": "observed_prefill_time",
        "inter_token_time": "observed_decode_time / L_out",
        "throughput": "B * L_out / total_time",
        "mean_power": (
            "(observed_prefill_time * observed_prefill_power + "
            "observed_decode_time * observed_decode_power) / total_time"
        ),
        "total_energy": "observed_prefill_energy + observed_decode_energy",
    }
)


@dataclass(frozen=True)
class Workload:
    input_tokens: int
    output_tokens: int
    batch_size: int

    def __post_init__(self) -> None:
        if self.input_tokens not in INPUT_TOKENS:
            raise ValueError("input_tokens is outside the public action grid")
        if self.output_tokens not in OUTPUT_TOKENS:
            raise ValueError("output_tokens is outside the public action grid")
        if self.batch_size not in BATCH_SIZES:
            raise ValueError("batch_size is outside the public action grid")

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "batch_size": self.batch_size,
        }

    @classmethod
    def from_dict(cls, raw: object) -> Workload:
        data = _exact_object(
            raw, {"input_tokens", "output_tokens", "batch_size"}, "workload"
        )
        return cls(
            input_tokens=_integer(data["input_tokens"], "workload.input_tokens"),
            output_tokens=_integer(data["output_tokens"], "workload.output_tokens"),
            batch_size=_integer(data["batch_size"], "workload.batch_size"),
        )


@dataclass(frozen=True)
class Configuration:
    workload: Workload
    compute_scale: float = 1.0
    bandwidth_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.compute_scale not in COMPUTE_SCALES:
            raise ValueError("compute_scale is outside the public action grid")
        if self.bandwidth_scale not in BANDWIDTH_SCALES:
            raise ValueError("bandwidth_scale is outside the public action grid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": self.workload.to_dict(),
            "compute_scale": self.compute_scale,
            "bandwidth_scale": self.bandwidth_scale,
        }

    @classmethod
    def from_dict(cls, raw: object) -> Configuration:
        data = _exact_object(
            raw,
            {"workload", "compute_scale", "bandwidth_scale"},
            "configuration",
        )
        return cls(
            workload=Workload.from_dict(data["workload"]),
            compute_scale=_number(data["compute_scale"], "configuration.compute_scale"),
            bandwidth_scale=_number(
                data["bandwidth_scale"], "configuration.bandwidth_scale"
            ),
        )


@dataclass(frozen=True)
class Arm:
    batch_size: int
    compute_scale: float
    bandwidth_scale: float
    sessions_per_tape: int

    def __post_init__(self) -> None:
        if self.batch_size not in BATCH_SIZES:
            raise ValueError("arm batch_size is outside the public action grid")
        if self.compute_scale not in COMPUTE_SCALES:
            raise ValueError("arm compute_scale is outside the public action grid")
        if self.bandwidth_scale not in BANDWIDTH_SCALES:
            raise ValueError("arm bandwidth_scale is outside the public action grid")
        if self.sessions_per_tape < 1:
            raise ValueError("sessions_per_tape must be positive")

    def to_dict(self) -> dict[str, int | float]:
        return {
            "batch_size": self.batch_size,
            "compute_scale": self.compute_scale,
            "bandwidth_scale": self.bandwidth_scale,
            "sessions_per_tape": self.sessions_per_tape,
        }


@dataclass(frozen=True)
class WorkloadPoint:
    input_tokens: int
    output_tokens: int
    probability: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "probability": self.probability,
        }


WORKLOAD_POPULATIONS = MappingProxyType(
    {
        "prefill_heavy_v0": (
            WorkloadPoint(1024, 16, 0.5),
            WorkloadPoint(2048, 32, 0.5),
        ),
        "decode_heavy_v0": (
            WorkloadPoint(128, 128, 0.5),
            WorkloadPoint(256, 256, 0.5),
        ),
        "balanced_v0": (
            WorkloadPoint(256, 32, 0.25),
            WorkloadPoint(256, 128, 0.25),
            WorkloadPoint(1024, 32, 0.25),
            WorkloadPoint(1024, 128, 0.25),
        ),
    }
)


@dataclass(frozen=True)
class ContrastDefinition:
    name: str
    population_id: str
    baseline: Arm
    candidate: Arm
    endpoint: Literal["paired_total_energy_saving"] = "paired_total_energy_saving"

    def __post_init__(self) -> None:
        if self.population_id not in WORKLOAD_POPULATIONS:
            raise ValueError("unknown workload population")
        baseline_requests = self.baseline.batch_size * self.baseline.sessions_per_tape
        candidate_requests = self.candidate.batch_size * self.candidate.sessions_per_tape
        if baseline_requests != candidate_requests:
            raise ValueError("contrast arms must complete identical useful request counts")

    def identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": CONTRAST_SCHEMA_VERSION,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "workload_population": {
                "id": self.population_id,
                "points": [
                    point.to_dict() for point in WORKLOAD_POPULATIONS[self.population_id]
                ],
            },
            "endpoint": {
                "name": self.endpoint,
                "definition": (
                    "(baseline_joule_per_request - candidate_joule_per_request) / 3200.0"
                ),
                "normalization": {
                    "kind": "divide_by_fixed_public_scale",
                    "scale": E_SCALE_JOULE,
                    "unit": "joule / request",
                    "clipping": False,
                },
                "observation_bounds": list(OBSERVATION_BOUNDS),
                "useful_work": "identical homogeneous request tape in both arms",
                "failure_rule": (
                    "Version 0 finite analytic sessions cannot fail or be incomplete"
                ),
            },
            "scientific_claim": dict(SCIENTIFIC_MARGIN_SEMANTICS),
        }

    @property
    def treatment_id(self) -> str:
        return canonical_treatment_id(self.identity_payload())

    @property
    def endpoint_id(self) -> str:
        return f"carbonforge.minilab.v0.paired_energy/{self.treatment_id}"


CONTRASTS = MappingProxyType(
    {
        "compute_scale_up_v0": ContrastDefinition(
            name="compute_scale_up_v0",
            population_id="prefill_heavy_v0",
            baseline=Arm(2, 0.75, 1.0, 1),
            candidate=Arm(2, 1.25, 1.0, 1),
        ),
        "bandwidth_scale_up_v0": ContrastDefinition(
            name="bandwidth_scale_up_v0",
            population_id="decode_heavy_v0",
            baseline=Arm(2, 1.0, 0.75, 1),
            candidate=Arm(2, 1.0, 1.25, 1),
        ),
        "batch_1_to_4_v0": ContrastDefinition(
            name="batch_1_to_4_v0",
            population_id="balanced_v0",
            baseline=Arm(1, 1.0, 1.0, 4),
            candidate=Arm(4, 1.0, 1.0, 1),
        ),
    }
)

PILOT_DIAGNOSTIC_GRID = (
    Configuration(Workload(2048, 16, 2), 0.75, 1.0),
    Configuration(Workload(2048, 16, 2), 1.25, 1.0),
    Configuration(Workload(128, 256, 2), 1.0, 0.75),
    Configuration(Workload(128, 256, 2), 1.0, 1.25),
    Configuration(Workload(512, 64, 1), 1.0, 1.0),
    Configuration(Workload(512, 64, 4), 1.0, 1.0),
)

PILOT_BUDGET_UNITS = 24
PILOT_MAX_REPETITIONS_PER_CALL = 8
CONFIRMATION_RESOURCE_COUNT = 2
CONFIRMATION_OBSERVATIONS_PER_RESOURCE = 256
FAMILY_ALPHA = 0.05


def evaluate_phase_roofline_v0(
    parameters: Mapping[str, float],
    configuration: Configuration,
) -> Mapping[str, float]:
    """Evaluate the public deterministic response model with ordinary floats.

    This is the investigator-facing reference implementation used to construct
    anchor predictions.  The certified oracle independently evaluates the same
    equations with outward-rounded Decimal intervals.  Noise is not sampled
    here: independent mean-zero time and power factors make expected phase
    energy equal to the deterministic value returned by this function.
    """

    if set(parameters) != set(PARAMETER_SPECS):
        raise ValueError("response parameters must use the exact public vocabulary")
    checked: dict[str, float] = {}
    for name, spec in PARAMETER_SPECS.items():
        value = _number(parameters[name], f"parameters.{name}")
        if not spec.lower <= value <= spec.upper:
            raise ValueError(f"response parameter {name!r} is outside public support")
        checked[name] = value

    workload = configuration.workload
    batch = workload.batch_size
    input_tokens = workload.input_tokens
    output_tokens = workload.output_tokens

    def evaluate_phase(phase: Literal["prefill", "decode"]) -> tuple[float, float]:
        if phase == "prefill":
            flop = batch * (
                checked["f_pre_1"] * input_tokens + checked["f_pre_2"] * input_tokens**2
            )
            byte = checked["q_weight_pre"] + batch * (
                checked["q_pre_1"] * input_tokens + checked["q_pre_2"] * input_tokens**2
            )
            suffix = "pre"
        else:
            prior_output_mean = (output_tokens - 1) / 2
            flop = (
                batch
                * output_tokens
                * (
                    checked["f_dec_0"]
                    + checked["f_dec_1"] * input_tokens
                    + checked["f_dec_2"] * prior_output_mean
                )
            )
            byte = output_tokens * (
                checked["q_weight_dec"]
                + batch
                * (
                    checked["q_dec_0"]
                    + checked["q_dec_1"] * input_tokens
                    + checked["q_dec_2"] * prior_output_mean
                )
            )
            suffix = "dec"

        compute_time = flop / (
            checked["eta_c"] * COMPUTE_CAPACITY_FLOPS_PER_S * configuration.compute_scale
        )
        memory_time = byte / (
            checked["eta_m"] * MEMORY_BANDWIDTH_BYTES_PER_S * configuration.bandwidth_scale
        )
        screen_time = max(compute_time, memory_time)
        phase_time = (
            checked[f"t_launch_{suffix}"]
            + batch * checked[f"t_host_{suffix}"]
            + screen_time
        )
        phase_power = (
            checked["p_static"]
            + (compute_time / screen_time)
            * checked["p_compute_0"]
            * configuration.compute_scale ** checked["kappa_c"]
            + (memory_time / screen_time)
            * checked["p_memory_0"]
            * configuration.bandwidth_scale ** checked["kappa_m"]
        )
        phase_energy = phase_time * phase_power + checked[f"e_start_{suffix}"]
        return phase_time, phase_energy

    prefill_time, prefill_energy = evaluate_phase("prefill")
    decode_time, decode_energy = evaluate_phase("decode")
    return MappingProxyType(
        {
            "prefill_time_s": prefill_time,
            "decode_time_s": decode_time,
            "total_energy_j": prefill_energy + decode_energy,
        }
    )


def public_contract_payload() -> dict[str, object]:
    """Return the complete canonical investigator/host M0 contract.

    Keeping this explicit makes omissions in the vendored standalone client a
    differential-test failure instead of relying on a short hand-maintained
    list of selected constants.
    """

    return {
        "versions": {
            "m0_spec": M0_SPEC_VERSION,
            "pilot_api": PILOT_API_SCHEMA_VERSION,
            "contrast": CONTRAST_SCHEMA_VERSION,
            "mechanism": MECHANISM_SCHEMA_VERSION,
            "prospectus": PROSPECTUS_SCHEMA_VERSION,
            "mechanism_classifier": MECHANISM_CLASSIFIER_VERSION,
        },
        "classifier_thresholds": {
            "prefill_compute_dominance_ratio_min": (PREFILL_COMPUTE_DOMINANCE_RATIO_MIN),
            "decode_memory_dominance_ratio_min": DECODE_MEMORY_DOMINANCE_RATIO_MIN,
            "scale_effect_dominance_gap": SCALE_EFFECT_DOMINANCE_GAP,
            "batch_effect_dominance_gap": BATCH_EFFECT_DOMINANCE_GAP,
            "null_effect_abs_max": NULL_EFFECT_ABS_MAX,
            "reversal_effect_min_magnitude": REVERSAL_EFFECT_MIN_MAGNITUDE,
        },
        "controls": {
            "batch_sizes": list(BATCH_SIZES),
            "input_tokens": list(INPUT_TOKENS),
            "output_tokens": list(OUTPUT_TOKENS),
            "compute_scales": list(COMPUTE_SCALES),
            "bandwidth_scales": list(BANDWIDTH_SCALES),
            "repetitions": list(REPETITIONS),
            "run_orders": list(RUN_ORDERS),
        },
        "capacity_references": {
            "compute_flops_per_s": COMPUTE_CAPACITY_FLOPS_PER_S,
            "memory_bandwidth_bytes_per_s": MEMORY_BANDWIDTH_BYTES_PER_S,
        },
        "parameter_specs": {
            name: {"lower": spec.lower, "upper": spec.upper, "unit": spec.unit}
            for name, spec in PARAMETER_SPECS.items()
        },
        "noise_terms": {name: dict(term) for name, term in NOISE_TERMS.items()},
        "observable_specs": {
            name: {
                "unit": spec.unit,
                "definition": spec.definition,
                "sensor_noise": spec.sensor_noise,
            }
            for name, spec in OBSERVABLE_SPECS.items()
        },
        "pilot_receipt_fields": list(PILOT_RECEIPT_FIELDS),
        "model_equations": dict(MODEL_EQUATIONS),
        "workload_populations": {
            name: [point.to_dict() for point in points]
            for name, points in WORKLOAD_POPULATIONS.items()
        },
        "contrasts": {
            name: {
                "identity_payload": contrast.identity_payload(),
                "treatment_id": contrast.treatment_id,
                "endpoint_id": contrast.endpoint_id,
            }
            for name, contrast in CONTRASTS.items()
        },
        "pilot_diagnostic_grid": [item.to_dict() for item in PILOT_DIAGNOSTIC_GRID],
        "resource_policy": {
            "pilot_budget_units": PILOT_BUDGET_UNITS,
            "pilot_max_repetitions_per_call": PILOT_MAX_REPETITIONS_PER_CALL,
            "confirmation_resource_count": CONFIRMATION_RESOURCE_COUNT,
            "confirmation_observations_per_resource": (
                CONFIRMATION_OBSERVATIONS_PER_RESOURCE
            ),
            "family_alpha": FAMILY_ALPHA,
        },
        "endpoint_contract": {
            "normalizer_joule_per_request": E_SCALE_JOULE,
            "observation_bounds": list(OBSERVATION_BOUNDS),
            "scientific_margin": dict(SCIENTIFIC_MARGIN_SEMANTICS),
            "oracle_indifference_half_width": ORACLE_INDIFFERENCE_HALF_WIDTH,
        },
        "anchor_prediction_validation": {
            "relative_tolerance": ANCHOR_PREDICTION_RELATIVE_TOLERANCE,
            "absolute_tolerance": ANCHOR_PREDICTION_ABSOLUTE_TOLERANCE,
        },
    }


def public_contract_digest() -> str:
    """Hash the complete public contract for release and differential checks."""

    return hashlib.sha256(
        canonical_json(public_contract_payload()).encode("utf-8")
    ).hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def canonical_treatment_id(identity_payload: object) -> str:
    return hashlib.sha256(canonical_json(identity_payload).encode("utf-8")).hexdigest()


def _exact_object(raw: object, fields: set[str], name: str) -> dict[str, Any]:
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


def _number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path} must be a finite number")
    return 0.0 if result == 0.0 else result


def _integer(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    return value
