"""Certified deterministic oracle for CarbonForge MiniLab M0.

Sensor noise is independent, bounded, and conditionally mean zero.  The mean
of observed phase energy therefore equals deterministic ``power * time`` plus
startup energy.  This module evaluates that mean with outward-rounded Decimal
intervals; it never estimates truth with Monte Carlo.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from types import MappingProxyType
from typing import Literal

from carbonforge_minilab_host.public_schema import (
    BANDWIDTH_SCALES,
    BATCH_EFFECT_DOMINANCE_GAP,
    BATCH_SIZES,
    COMPUTE_CAPACITY_FLOPS_PER_S,
    COMPUTE_SCALES,
    CONTRASTS,
    DECODE_MEMORY_DOMINANCE_RATIO_MIN,
    E_SCALE_JOULE,
    INPUT_TOKENS,
    MECHANISM_CLASSIFIER_VERSION,
    MEMORY_BANDWIDTH_BYTES_PER_S,
    NULL_EFFECT_ABS_MAX,
    ORACLE_INDIFFERENCE_HALF_WIDTH,
    OUTPUT_TOKENS,
    PARAMETER_SPECS,
    POWER_NOISE_RELATIVE,
    PREFILL_COMPUTE_DOMINANCE_RATIO_MIN,
    REVERSAL_EFFECT_MIN_MAGNITUDE,
    SCALE_EFFECT_DOMINANCE_GAP,
    SCIENTIFIC_MARGIN,
    TIME_NOISE_RELATIVE,
    WORKLOAD_POPULATIONS,
    Configuration,
    ContrastDefinition,
    Workload,
)
from carbonforge_minilab_host.world_generator import EffectRegime, HiddenWorld, WorldClass

_PRECISION = 70


@dataclass(frozen=True)
class Interval:
    lower: Decimal
    upper: Decimal

    def __post_init__(self) -> None:
        if not self.lower.is_finite() or not self.upper.is_finite():
            raise ValueError("oracle interval must be finite")
        if self.lower > self.upper:
            raise ValueError("oracle interval must be ordered")

    @classmethod
    def exact(cls, value: int | float | Decimal) -> Interval:
        if isinstance(value, Decimal):
            decimal = value
        elif isinstance(value, int):
            decimal = Decimal(value)
        else:
            if not math.isfinite(value):
                raise ValueError("oracle value must be finite")
            decimal = Decimal.from_float(value)
        return cls(decimal, decimal)

    def add(self, other: Interval) -> Interval:
        return _outward(self.lower + other.lower, self.upper + other.upper)

    def subtract(self, other: Interval) -> Interval:
        return _outward(self.lower - other.upper, self.upper - other.lower)

    def multiply(self, other: Interval) -> Interval:
        products = (
            self.lower * other.lower,
            self.lower * other.upper,
            self.upper * other.lower,
            self.upper * other.upper,
        )
        return _outward(min(products), max(products))

    def divide(self, other: Interval) -> Interval:
        if other.lower <= 0 <= other.upper:
            raise ZeroDivisionError("oracle interval division crosses zero")
        quotients = (
            self.lower / other.lower,
            self.lower / other.upper,
            self.upper / other.lower,
            self.upper / other.upper,
        )
        return _outward(min(quotients), max(quotients))

    @property
    def midpoint(self) -> float:
        return float((self.lower + self.upper) / Decimal(2))

    @property
    def width(self) -> float:
        return float(self.upper - self.lower)


def _outward(lower: Decimal, upper: Decimal) -> Interval:
    with localcontext() as context:
        context.prec = _PRECISION
        # Arithmetic reaching this helper may have been rounded by Decimal's
        # default 28-digit context.  Half an ulp is below 1e-27 relative; the
        # larger 1e-25 pad makes the enclosure independent of that ambient
        # rounding before taking adjacent 70-digit values.
        magnitude = max(abs(lower), abs(upper), Decimal(1))
        pad = magnitude * Decimal("1e-25") + Decimal("1e-60")
        low = +(lower - pad)
        high = +(upper + pad)
        return Interval(low.next_minus(context), high.next_plus(context))


def _maximum(left: Interval, right: Interval) -> Interval:
    return Interval(max(left.lower, right.lower), max(left.upper, right.upper))


def _power(base: float, exponent: float) -> Interval:
    """Enclose ``base ** exponent`` using correctly rounded Decimal functions."""

    with localcontext() as context:
        context.prec = _PRECISION
        x = Decimal.from_float(base)
        y = Decimal.from_float(exponent)
        rounded = (y * x.ln(context)).exp(context)
        # Decimal ln/exp are correctly rounded.  Adjacent representable values
        # provide an outward enclosure of the exact real result.
        pad = Decimal("1e-60")
        return Interval(
            (rounded - pad).next_minus(context),
            (rounded + pad).next_plus(context),
        )


@dataclass(frozen=True)
class ExpectedPhase:
    flop: Interval
    byte: Interval
    compute_time_s: Interval
    memory_time_s: Interval
    time_s: Interval
    power_w: Interval
    energy_j: Interval
    active_bottleneck: Literal["compute", "memory", "tie_or_uncertain"]


@dataclass(frozen=True)
class ExpectedSession:
    prefill: ExpectedPhase
    decode: ExpectedPhase
    total_time_s: Interval
    time_to_first_token_s: Interval
    inter_token_time_s: Interval
    throughput_tokens_per_s: Interval
    mean_power_w: Interval
    total_energy_j: Interval


@dataclass(frozen=True)
class OracleCertificate:
    contrast_name: str
    treatment_id: str
    effect_lower: float
    effect_upper: float
    numerical_width: float
    null_boundary: float
    indifference_zone: tuple[float, float]
    truth: Literal["alternative", "null", "uncertifiable"]
    effect_kind: Literal["saving", "null", "reversal", "uncertifiable"]
    method: str = "decimal_interval_analytic_expectation_v1"


@dataclass(frozen=True)
class ScreenResult:
    accepted: bool
    reason: str
    signatures: Mapping[str, float]


@dataclass(frozen=True)
class ResponseClassCertificate:
    """Certified response-defined mechanism class for one fixed world."""

    classifier_version: str
    equivalence_class: WorldClass | None
    effect_regime: EffectRegime | None
    rule_matches: Mapping[str, bool]
    signatures: Mapping[str, float]
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "classifier_version": self.classifier_version,
            "equivalence_class": (
                None if self.equivalence_class is None else self.equivalence_class.value
            ),
            "effect_regime": (
                None if self.effect_regime is None else self.effect_regime.value
            ),
            "rule_matches": dict(self.rule_matches),
            "signatures": dict(self.signatures),
            "reason": self.reason,
        }


def _parameter(world: HiddenWorld, name: str) -> Interval:
    return Interval.exact(world.parameters[name])


def _phase_work(
    world: HiddenWorld,
    workload: Workload,
    phase: Literal["prefill", "decode"],
) -> tuple[Interval, Interval]:
    batch = Interval.exact(workload.batch_size)
    input_tokens = Interval.exact(workload.input_tokens)
    output_tokens = Interval.exact(workload.output_tokens)
    if phase == "prefill":
        flop_inside = (
            _parameter(world, "f_pre_1")
            .multiply(input_tokens)
            .add(_parameter(world, "f_pre_2").multiply(input_tokens.multiply(input_tokens)))
        )
        flop = batch.multiply(flop_inside)
        byte = _parameter(world, "q_weight_pre").add(
            batch.multiply(
                _parameter(world, "q_pre_1")
                .multiply(input_tokens)
                .add(
                    _parameter(world, "q_pre_2").multiply(
                        input_tokens.multiply(input_tokens)
                    )
                )
            )
        )
        return flop, byte

    prior_output_mean = Interval.exact((workload.output_tokens - 1) / 2)
    flop_per_token = (
        _parameter(world, "f_dec_0")
        .add(_parameter(world, "f_dec_1").multiply(input_tokens))
        .add(_parameter(world, "f_dec_2").multiply(prior_output_mean))
    )
    flop = batch.multiply(output_tokens).multiply(flop_per_token)
    byte_per_token = _parameter(world, "q_weight_dec").add(
        batch.multiply(
            _parameter(world, "q_dec_0")
            .add(_parameter(world, "q_dec_1").multiply(input_tokens))
            .add(_parameter(world, "q_dec_2").multiply(prior_output_mean))
        )
    )
    return flop, output_tokens.multiply(byte_per_token)


def _evaluate_phase(
    world: HiddenWorld,
    configuration: Configuration,
    phase: Literal["prefill", "decode"],
) -> ExpectedPhase:
    flop, byte = _phase_work(world, configuration.workload, phase)
    compute_capacity = Interval.exact(COMPUTE_CAPACITY_FLOPS_PER_S).multiply(
        Interval.exact(configuration.compute_scale)
    )
    memory_capacity = Interval.exact(MEMORY_BANDWIDTH_BYTES_PER_S).multiply(
        Interval.exact(configuration.bandwidth_scale)
    )
    compute_time = flop.divide(_parameter(world, "eta_c").multiply(compute_capacity))
    memory_time = byte.divide(_parameter(world, "eta_m").multiply(memory_capacity))
    screen_time = _maximum(compute_time, memory_time)

    suffix = "pre" if phase == "prefill" else "dec"
    overhead = _parameter(world, f"t_launch_{suffix}").add(
        Interval.exact(configuration.workload.batch_size).multiply(
            _parameter(world, f"t_host_{suffix}")
        )
    )
    phase_time = overhead.add(screen_time)
    compute_utilization = compute_time.divide(screen_time)
    memory_utilization = memory_time.divide(screen_time)
    compute_power = _parameter(world, "p_compute_0").multiply(
        _power(configuration.compute_scale, world.parameters["kappa_c"])
    )
    memory_power = _parameter(world, "p_memory_0").multiply(
        _power(configuration.bandwidth_scale, world.parameters["kappa_m"])
    )
    phase_power = (
        _parameter(world, "p_static")
        .add(compute_utilization.multiply(compute_power))
        .add(memory_utilization.multiply(memory_power))
    )
    energy = phase_power.multiply(phase_time).add(_parameter(world, f"e_start_{suffix}"))
    if compute_time.lower > memory_time.upper:
        bottleneck: Literal["compute", "memory", "tie_or_uncertain"] = "compute"
    elif memory_time.lower > compute_time.upper:
        bottleneck = "memory"
    else:
        bottleneck = "tie_or_uncertain"
    return ExpectedPhase(
        flop,
        byte,
        compute_time,
        memory_time,
        phase_time,
        phase_power,
        energy,
        bottleneck,
    )


def evaluate_expected_session(
    world: HiddenWorld, configuration: Configuration
) -> ExpectedSession:
    """Return nominal observables and certified exact expected phase energies.

    Time, power, and energy means are exact. Throughput and mean power are the
    response model's noise-free derived predictions; expectations of their
    noisy ratios are not used by the confirmatory oracle.
    """

    prefill = _evaluate_phase(world, configuration, "prefill")
    decode = _evaluate_phase(world, configuration, "decode")
    total_time = prefill.time_s.add(decode.time_s)
    total_energy = prefill.energy_j.add(decode.energy_j)
    output_tokens = Interval.exact(configuration.workload.output_tokens)
    batch_output_tokens = Interval.exact(
        configuration.workload.batch_size * configuration.workload.output_tokens
    )
    inter_token = decode.time_s.divide(output_tokens)
    throughput = batch_output_tokens.divide(total_time)
    dynamic_energy = prefill.power_w.multiply(prefill.time_s).add(
        decode.power_w.multiply(decode.time_s)
    )
    mean_power = dynamic_energy.divide(total_time)
    return ExpectedSession(
        prefill=prefill,
        decode=decode,
        total_time_s=total_time,
        time_to_first_token_s=prefill.time_s,
        inter_token_time_s=inter_token,
        throughput_tokens_per_s=throughput,
        mean_power_w=mean_power,
        total_energy_j=total_energy,
    )


def _arm_energy_per_request(
    world: HiddenWorld,
    contrast: ContrastDefinition,
    input_tokens: int,
    output_tokens: int,
    *,
    candidate: bool,
) -> Interval:
    arm = contrast.candidate if candidate else contrast.baseline
    configuration = Configuration(
        Workload(input_tokens, output_tokens, arm.batch_size),
        arm.compute_scale,
        arm.bandwidth_scale,
    )
    session = evaluate_expected_session(world, configuration)
    total = session.total_energy_j.multiply(Interval.exact(arm.sessions_per_tape))
    request_count = arm.batch_size * arm.sessions_per_tape
    return total.divide(Interval.exact(request_count))


def contrast_effect_interval(world: HiddenWorld, contrast_name: str) -> Interval:
    """Certify the fixed-world mean normalized paired energy saving."""

    try:
        contrast = CONTRASTS[contrast_name]
    except KeyError:
        raise ValueError(f"unknown canonical contrast {contrast_name!r}") from None
    total = Interval.exact(0)
    for point in WORKLOAD_POPULATIONS[contrast.population_id]:
        baseline = _arm_energy_per_request(
            world, contrast, point.input_tokens, point.output_tokens, candidate=False
        )
        candidate = _arm_energy_per_request(
            world, contrast, point.input_tokens, point.output_tokens, candidate=True
        )
        weighted = baseline.subtract(candidate).multiply(Interval.exact(point.probability))
        total = total.add(weighted)
    return total.divide(Interval.exact(E_SCALE_JOULE))


def certify_contrast(world: HiddenWorld, contrast_name: str) -> OracleCertificate:
    effect = contrast_effect_interval(world, contrast_name)
    lower = float(effect.lower)
    upper = float(effect.upper)
    zone = (
        SCIENTIFIC_MARGIN - ORACLE_INDIFFERENCE_HALF_WIDTH,
        SCIENTIFIC_MARGIN + ORACLE_INDIFFERENCE_HALF_WIDTH,
    )
    if lower > zone[1]:
        truth: Literal["alternative", "null", "uncertifiable"] = "alternative"
        effect_kind: Literal["saving", "null", "reversal", "uncertifiable"] = "saving"
    elif upper < zone[0]:
        truth = "null"
        effect_kind = "reversal" if upper < -ORACLE_INDIFFERENCE_HALF_WIDTH else "null"
    else:
        truth = "uncertifiable"
        effect_kind = "uncertifiable"
    contrast = CONTRASTS[contrast_name]
    return OracleCertificate(
        contrast_name=contrast_name,
        treatment_id=contrast.treatment_id,
        effect_lower=lower,
        effect_upper=upper,
        numerical_width=float(effect.upper - effect.lower),
        null_boundary=SCIENTIFIC_MARGIN,
        indifference_zone=zone,
        truth=truth,
        effect_kind=effect_kind,
    )


def _diagnostic_ratio_intervals(world: HiddenWorld) -> tuple[Interval, Interval]:
    prefill = evaluate_expected_session(
        world, Configuration(Workload(2048, 16, 2), 1.0, 1.0)
    ).prefill
    decode = evaluate_expected_session(
        world, Configuration(Workload(128, 256, 2), 1.0, 1.0)
    ).decode
    return (
        prefill.compute_time_s.divide(prefill.memory_time_s),
        decode.memory_time_s.divide(decode.compute_time_s),
    )


def _diagnostic_ratios(world: HiddenWorld) -> tuple[float, float]:
    prefill, decode = _diagnostic_ratio_intervals(world)
    return prefill.midpoint, decode.midpoint


def classify_response(world: HiddenWorld) -> ResponseClassCertificate:
    """Assign the unique equivalence class certified by allowed responses.

    The raw batching-saving rule can coexist with a strong phase-specific or
    null/reversal signature.  ``fixed_overhead_batching`` is therefore the
    residual class: batching must dominate the scale contrasts and neither a
    phase-specific nor a null/reversal guard may hold.  The other guards are
    disjoint by their effect margins, so every accepted world has one label.
    """

    effects = {name: contrast_effect_interval(world, name) for name in CONTRASTS}
    certificates = {name: certify_contrast(world, name) for name in CONTRASTS}
    prefill_ratio, decode_ratio = _diagnostic_ratio_intervals(world)
    signatures = MappingProxyType(
        {
            **{name: effect.midpoint for name, effect in effects.items()},
            **{f"{name}_lower": float(effect.lower) for name, effect in effects.items()},
            **{f"{name}_upper": float(effect.upper) for name, effect in effects.items()},
            "prefill_compute_to_memory_ratio": prefill_ratio.midpoint,
            "prefill_compute_to_memory_ratio_lower": float(prefill_ratio.lower),
            "decode_memory_to_compute_ratio": decode_ratio.midpoint,
            "decode_memory_to_compute_ratio_lower": float(decode_ratio.lower),
        }
    )
    if any(item.truth == "uncertifiable" for item in certificates.values()):
        return ResponseClassCertificate(
            MECHANISM_CLASSIFIER_VERSION,
            None,
            None,
            MappingProxyType({}),
            signatures,
            "contrast truth intersects indifference zone",
        )

    compute = effects["compute_scale_up_v0"]
    bandwidth = effects["bandwidth_scale_up_v0"]
    batching = effects["batch_1_to_4_v0"]
    margin = Interval.exact(SCIENTIFIC_MARGIN).lower
    scale_gap = Interval.exact(SCALE_EFFECT_DOMINANCE_GAP)
    batch_gap = Interval.exact(BATCH_EFFECT_DOMINANCE_GAP)
    null_bound = Interval.exact(NULL_EFFECT_ABS_MAX).lower
    reversal_bound = Interval.exact(REVERSAL_EFFECT_MIN_MAGNITUDE).lower

    compute_prefill = (
        prefill_ratio.lower >= Interval.exact(PREFILL_COMPUTE_DOMINANCE_RATIO_MIN).lower
        and compute.lower > margin
        and compute.lower > bandwidth.add(scale_gap).upper
    )
    memory_decode = (
        decode_ratio.lower >= Interval.exact(DECODE_MEMORY_DOMINANCE_RATIO_MIN).lower
        and bandwidth.lower > margin
        and bandwidth.lower > compute.add(scale_gap).upper
    )
    pure_null = (
        compute.lower > -null_bound
        and compute.upper < null_bound
        and bandwidth.lower > -null_bound
        and bandwidth.upper < null_bound
    )
    reversal = compute.upper < -reversal_bound or bandwidth.upper < -reversal_bound
    scale_below_margin = compute.upper < margin and bandwidth.upper < margin
    null_or_reversal = scale_below_margin and (pure_null or reversal)
    batching_base = batching.lower > margin and batching.lower > max(
        compute.add(batch_gap).upper, bandwidth.add(batch_gap).upper
    )
    fixed_overhead_batching = batching_base and not (
        compute_prefill or memory_decode or null_or_reversal
    )
    rules = MappingProxyType(
        {
            "compute_bound_prefill": compute_prefill,
            "memory_bound_decode": memory_decode,
            "batch_saving_base": batching_base,
            "fixed_overhead_batching": fixed_overhead_batching,
            "pure_null": pure_null,
            "reversal": reversal,
            "null_or_reversal": null_or_reversal,
        }
    )
    matches = tuple(
        item
        for item, matched in (
            (WorldClass.COMPUTE_PREFILL, compute_prefill),
            (WorldClass.MEMORY_DECODE, memory_decode),
            (WorldClass.FIXED_OVERHEAD_BATCHING, fixed_overhead_batching),
            (WorldClass.NULL_OR_REVERSAL, null_or_reversal),
        )
        if matched
    )
    if len(matches) != 1:
        return ResponseClassCertificate(
            MECHANISM_CLASSIFIER_VERSION,
            None,
            None,
            rules,
            signatures,
            "response falls outside the four certified equivalence classes",
        )
    response_regime = None
    if matches[0] == WorldClass.NULL_OR_REVERSAL:
        response_regime = EffectRegime.REVERSAL if reversal else EffectRegime.NULL
    return ResponseClassCertificate(
        MECHANISM_CLASSIFIER_VERSION,
        matches[0],
        response_regime,
        rules,
        signatures,
        "certified unique response equivalence class",
    )


def screen_world(world: HiddenWorld) -> ScreenResult:
    """Reject ambiguous, non-identifiable, or boundary-adjacent draws."""

    response = classify_response(world)
    if response.equivalence_class is None:
        return ScreenResult(False, response.reason, response.signatures)
    if response.equivalence_class != world.world_class:
        return ScreenResult(
            False,
            "response equivalence class does not match sampled target class",
            response.signatures,
        )
    if (
        world.world_class == WorldClass.NULL_OR_REVERSAL
        and response.effect_regime != world.effect_regime
    ):
        return ScreenResult(
            False,
            "response effect regime does not match sampled target regime",
            response.signatures,
        )
    return ScreenResult(
        True,
        "accepted unique response equivalence class",
        response.signatures,
    )


def global_observation_bounds() -> Mapping[str, tuple[float, float]]:
    """Return conservative analytic supports over every public action and world."""

    batch_max = max(BATCH_SIZES)
    input_max = max(INPUT_TOKENS)
    output_max = max(OUTPUT_TOKENS)
    scale_min = min(*COMPUTE_SCALES, *BANDWIDTH_SCALES)
    scale_max = max(*COMPUTE_SCALES, *BANDWIDTH_SCALES)
    p = PARAMETER_SPECS
    f_pre = batch_max * (p["f_pre_1"].upper * input_max + p["f_pre_2"].upper * input_max**2)
    q_pre = p["q_weight_pre"].upper + batch_max * (
        p["q_pre_1"].upper * input_max + p["q_pre_2"].upper * input_max**2
    )
    f_dec = (
        batch_max
        * output_max
        * (
            p["f_dec_0"].upper
            + p["f_dec_1"].upper * input_max
            + p["f_dec_2"].upper * (output_max - 1) / 2
        )
    )
    q_dec = output_max * (
        p["q_weight_dec"].upper
        + batch_max
        * (
            p["q_dec_0"].upper
            + p["q_dec_1"].upper * input_max
            + p["q_dec_2"].upper * (output_max - 1) / 2
        )
    )
    max_power = (
        p["p_static"].upper
        + p["p_compute_0"].upper * scale_max ** p["kappa_c"].upper
        + p["p_memory_0"].upper * scale_max ** p["kappa_m"].upper
    )

    def phase_max(flop: float, byte: float, suffix: str, batch: int) -> tuple[float, float]:
        active = max(
            flop / (p["eta_c"].lower * COMPUTE_CAPACITY_FLOPS_PER_S * scale_min),
            byte / (p["eta_m"].lower * MEMORY_BANDWIDTH_BYTES_PER_S * scale_min),
        )
        time = p[f"t_launch_{suffix}"].upper + batch * p[f"t_host_{suffix}"].upper + active
        observed_time = time * (1 + TIME_NOISE_RELATIVE)
        energy = (
            observed_time * max_power * (1 + POWER_NOISE_RELATIVE)
            + p[f"e_start_{suffix}"].upper
        )
        return observed_time, energy

    pre_time, pre_energy = phase_max(f_pre, q_pre, "pre", batch_max)
    dec_time, dec_energy = phase_max(f_dec, q_dec, "dec", batch_max)
    total_energy = pre_energy + dec_energy

    max_energy_per_request = 0.0
    for batch in BATCH_SIZES:
        for input_tokens in INPUT_TOKENS:
            for output_tokens in OUTPUT_TOKENS:
                pre_flop = batch * (
                    p["f_pre_1"].upper * input_tokens + p["f_pre_2"].upper * input_tokens**2
                )
                pre_byte = p["q_weight_pre"].upper + batch * (
                    p["q_pre_1"].upper * input_tokens + p["q_pre_2"].upper * input_tokens**2
                )
                dec_flop = (
                    batch
                    * output_tokens
                    * (
                        p["f_dec_0"].upper
                        + p["f_dec_1"].upper * input_tokens
                        + p["f_dec_2"].upper * (output_tokens - 1) / 2
                    )
                )
                dec_byte = output_tokens * (
                    p["q_weight_dec"].upper
                    + batch
                    * (
                        p["q_dec_0"].upper
                        + p["q_dec_1"].upper * input_tokens
                        + p["q_dec_2"].upper * (output_tokens - 1) / 2
                    )
                )
                _, bounded_pre_energy = phase_max(pre_flop, pre_byte, "pre", batch)
                _, bounded_dec_energy = phase_max(dec_flop, dec_byte, "dec", batch)
                max_energy_per_request = max(
                    max_energy_per_request,
                    (bounded_pre_energy + bounded_dec_energy) / batch,
                )

    max_canonical_arm_energy_per_request = 0.0
    for contrast in CONTRASTS.values():
        for point in WORKLOAD_POPULATIONS[contrast.population_id]:
            for arm in (contrast.baseline, contrast.candidate):
                batch = arm.batch_size
                input_tokens = point.input_tokens
                output_tokens = point.output_tokens
                pre_flop = batch * (
                    p["f_pre_1"].upper * input_tokens + p["f_pre_2"].upper * input_tokens**2
                )
                pre_byte = p["q_weight_pre"].upper + batch * (
                    p["q_pre_1"].upper * input_tokens + p["q_pre_2"].upper * input_tokens**2
                )
                dec_flop = (
                    batch
                    * output_tokens
                    * (
                        p["f_dec_0"].upper
                        + p["f_dec_1"].upper * input_tokens
                        + p["f_dec_2"].upper * (output_tokens - 1) / 2
                    )
                )
                dec_byte = output_tokens * (
                    p["q_weight_dec"].upper
                    + batch
                    * (
                        p["q_dec_0"].upper
                        + p["q_dec_1"].upper * input_tokens
                        + p["q_dec_2"].upper * (output_tokens - 1) / 2
                    )
                )
                _, pre_energy_bound = phase_max(pre_flop, pre_byte, "pre", batch)
                _, dec_energy_bound = phase_max(dec_flop, dec_byte, "dec", batch)
                max_canonical_arm_energy_per_request = max(
                    max_canonical_arm_energy_per_request,
                    (pre_energy_bound + dec_energy_bound) / batch,
                )

    min_batch = min(BATCH_SIZES)
    min_input = min(INPUT_TOKENS)
    min_output = min(OUTPUT_TOKENS)
    pre_flop_min = min_batch * (
        p["f_pre_1"].lower * min_input + p["f_pre_2"].lower * min_input**2
    )
    pre_byte_min = p["q_weight_pre"].lower + min_batch * (
        p["q_pre_1"].lower * min_input + p["q_pre_2"].lower * min_input**2
    )
    dec_flop_min = (
        min_batch
        * min_output
        * (
            p["f_dec_0"].lower
            + p["f_dec_1"].lower * min_input
            + p["f_dec_2"].lower * (min_output - 1) / 2
        )
    )
    dec_byte_min = min_output * (
        p["q_weight_dec"].lower
        + min_batch
        * (
            p["q_dec_0"].lower
            + p["q_dec_1"].lower * min_input
            + p["q_dec_2"].lower * (min_output - 1) / 2
        )
    )

    def phase_time_lower(flop: float, byte: float, suffix: str) -> float:
        active = max(
            flop / (p["eta_c"].upper * COMPUTE_CAPACITY_FLOPS_PER_S * max(COMPUTE_SCALES)),
            byte
            / (p["eta_m"].upper * MEMORY_BANDWIDTH_BYTES_PER_S * max(BANDWIDTH_SCALES)),
        )
        deterministic = (
            p[f"t_launch_{suffix}"].lower + min_batch * p[f"t_host_{suffix}"].lower + active
        )
        return deterministic * (1 - TIME_NOISE_RELATIVE)

    global_time_lower = phase_time_lower(
        pre_flop_min, pre_byte_min, "pre"
    ) + phase_time_lower(dec_flop_min, dec_byte_min, "dec")
    throughput_upper = batch_max * output_max / global_time_lower

    return MappingProxyType(
        {
            "prefill_time_s": (0.0, pre_time),
            "decode_time_s": (0.0, dec_time),
            "time_to_first_token_s": (0.0, pre_time),
            "inter_token_time_s": (0.0, dec_time / min(16, 32, 64, 128, 256)),
            "throughput_output_tokens_per_s": (0.0, throughput_upper),
            "mean_power_w": (0.0, max_power * (1 + POWER_NOISE_RELATIVE)),
            "total_energy_j": (0.0, total_energy),
            "energy_per_request_j": (0.0, max_energy_per_request),
            "canonical_arm_energy_per_request_j": (
                0.0,
                max_canonical_arm_energy_per_request,
            ),
            "normalized_paired_energy_saving": (
                -max_canonical_arm_energy_per_request / E_SCALE_JOULE,
                max_canonical_arm_energy_per_request / E_SCALE_JOULE,
            ),
        }
    )


def assert_global_endpoint_bound() -> None:
    bounds = global_observation_bounds()["canonical_arm_energy_per_request_j"]
    if bounds[1] > E_SCALE_JOULE:
        raise AssertionError(
            f"E_SCALE_JOULE={E_SCALE_JOULE} is below proved energy support {bounds[1]}"
        )


def parameter_units() -> Mapping[str, str]:
    return MappingProxyType({name: spec.unit for name, spec in PARAMETER_SPECS.items()})
