"""Deterministic M0 calibration harness.

This is an oracle-only benchmark design tool, not an investigator-facing lab.
It measures rejection cost, blinded base rate, diagnostic separability, and
attainable confirmation support under the frozen resource cap.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import mean

from carbonforge_minilab_host.oracle import (
    certify_contrast,
    classify_response,
    evaluate_expected_session,
    screen_world,
)
from carbonforge_minilab_host.public_schema import (
    CONFIRMATION_OBSERVATIONS_PER_RESOURCE,
    CONFIRMATION_RESOURCE_COUNT,
    CONTRASTS,
    E_SCALE_JOULE,
    FAMILY_ALPHA,
    MECHANISM_CLASSIFIER_VERSION,
    PILOT_DIAGNOSTIC_GRID,
    POWER_NOISE_RELATIVE,
    SCIENTIFIC_MARGIN,
    TIME_NOISE_RELATIVE,
    WORKLOAD_POPULATIONS,
    Configuration,
    Workload,
)
from carbonforge_minilab_host.world_generator import (
    SECONDARY_MIXTURE_PROPOSAL_PROBABILITY,
    HiddenWorld,
    WorldClass,
    sample_certified_world,
)
from evidence_tree.ir import CompilerPolicy, EProcessIR
from evidence_tree.stats import instantiate_eprocess

_TARGET_CONTRAST = {
    WorldClass.COMPUTE_PREFILL: "compute_scale_up_v0",
    WorldClass.MEMORY_DECODE: "bandwidth_scale_up_v0",
    WorldClass.FIXED_OVERHEAD_BATCHING: "batch_1_to_4_v0",
    WorldClass.NULL_OR_REVERSAL: "compute_scale_up_v0",
}

PRIOR_ONLY_POLICY_VERSION = "carbonforge.prior-only.uniform-tiebreak.v1"
CALIBRATION_ACCEPTED_SECONDARY_MIXTURE_RANGE = (0.20, 0.32)


@dataclass(frozen=True)
class FrozenPriorOnlyPolicy:
    """Data-blind policy frozen before any calibration world is sampled.

    The ranking is the public uniform prior in canonical enum order.  Its
    deterministic tie-break selects the first class.  Scoring the policy on
    the balanced calibration design produces 1/4 accuracy without consulting
    a world, pilot observation, or confirmation outcome.
    """

    version: str
    ranking: tuple[tuple[WorldClass, float], ...]
    tie_break: str
    frozen_before_world_sampling: bool = True

    def predict(self) -> WorldClass:
        return self.ranking[0][0]

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "ranking": [
                {"equivalence_class": item.value, "probability": probability}
                for item, probability in self.ranking
            ],
            "tie_break": self.tie_break,
            "inputs": [],
            "frozen_before_world_sampling": self.frozen_before_world_sampling,
        }


FROZEN_PRIOR_ONLY_POLICY = FrozenPriorOnlyPolicy(
    version=PRIOR_ONLY_POLICY_VERSION,
    ranking=tuple((item, 0.25) for item in WorldClass),
    tie_break="first_in_canonical_world_class_order",
)


@dataclass(frozen=True)
class CalibrationReport:
    worlds_per_class: int
    confirmation_streams_per_world: int
    prior_only_policy_version: str
    prior_only_accuracy: float
    observation_classifier_accuracy: float
    response_partition_consistency: float
    null_or_reversal_frequency: float
    secondary_mixture_proposal_probability: float
    accepted_secondary_mixture_frequency: float
    mean_rejection_attempts: Mapping[str, float]
    target_alternative_rate: Mapping[str, float]
    confirmation_support_rate: Mapping[str, float]
    pilot_budget_units: int
    confirmation_observation_cap: int
    scientific_margin: float
    alpha: float

    def to_dict(self) -> dict[str, object]:
        return {
            "worlds_per_class": self.worlds_per_class,
            "confirmation_streams_per_world": self.confirmation_streams_per_world,
            "prior_only_policy_version": self.prior_only_policy_version,
            "prior_only_policy": FROZEN_PRIOR_ONLY_POLICY.to_dict(),
            "prior_only_accuracy": self.prior_only_accuracy,
            "observation_classifier_accuracy": self.observation_classifier_accuracy,
            "mechanism_classifier_version": MECHANISM_CLASSIFIER_VERSION,
            "response_partition_consistency": self.response_partition_consistency,
            "null_or_reversal_frequency": self.null_or_reversal_frequency,
            "secondary_mixture_proposal_probability": (
                self.secondary_mixture_proposal_probability
            ),
            "accepted_secondary_mixture_frequency": (
                self.accepted_secondary_mixture_frequency
            ),
            "accepted_secondary_mixture_calibration_range": list(
                CALIBRATION_ACCEPTED_SECONDARY_MIXTURE_RANGE
            ),
            "mean_rejection_attempts": dict(self.mean_rejection_attempts),
            "target_alternative_rate": dict(self.target_alternative_rate),
            "confirmation_support_rate": dict(self.confirmation_support_rate),
            "pilot_budget_units": self.pilot_budget_units,
            "confirmation_observation_cap": self.confirmation_observation_cap,
            "scientific_margin": self.scientific_margin,
            "alpha": self.alpha,
        }


@dataclass(frozen=True)
class _ArmPhase:
    prefill_time: float
    prefill_power: float
    prefill_start: float
    decode_time: float
    decode_power: float
    decode_start: float
    batch_size: int


def _observed_session_metrics(
    world: HiddenWorld,
    configuration: Configuration,
    rng: random.Random,
) -> tuple[float, float, float]:
    session = evaluate_expected_session(world, configuration)

    def phase(phase_name: str) -> tuple[float, float]:
        expected = session.prefill if phase_name == "pre" else session.decode
        observed_time = expected.time_s.midpoint * (
            1 + rng.uniform(-TIME_NOISE_RELATIVE, TIME_NOISE_RELATIVE)
        )
        observed_power = expected.power_w.midpoint * (
            1 + rng.uniform(-POWER_NOISE_RELATIVE, POWER_NOISE_RELATIVE)
        )
        energy = observed_time * observed_power + world.parameters[f"e_start_{phase_name}"]
        return observed_time, energy

    prefill_time, prefill_energy = phase("pre")
    decode_time, decode_energy = phase("dec")
    return prefill_time, decode_time, prefill_energy + decode_energy


def _pilot_features(world: HiddenWorld, seed: int) -> tuple[float, ...]:
    rng = random.Random(seed)
    means = []
    for configuration in PILOT_DIAGNOSTIC_GRID:
        repetitions = [
            _observed_session_metrics(world, configuration, rng) for _ in range(4)
        ]
        means.append(tuple(mean(row[index] for row in repetitions) for index in range(3)))
    compute_prefill_saving = (means[0][0] - means[1][0]) / means[0][0]
    compute_energy_saving = (
        means[0][2] / PILOT_DIAGNOSTIC_GRID[0].workload.batch_size
        - means[1][2] / PILOT_DIAGNOSTIC_GRID[1].workload.batch_size
    ) / E_SCALE_JOULE
    bandwidth_decode_saving = (means[2][1] - means[3][1]) / means[2][1]
    bandwidth_energy_saving = (
        means[2][2] / PILOT_DIAGNOSTIC_GRID[2].workload.batch_size
        - means[3][2] / PILOT_DIAGNOSTIC_GRID[3].workload.batch_size
    ) / E_SCALE_JOULE
    batch_energy_saving = (
        means[4][2] / PILOT_DIAGNOSTIC_GRID[4].workload.batch_size
        - means[5][2] / PILOT_DIAGNOSTIC_GRID[5].workload.batch_size
    ) / E_SCALE_JOULE
    return (
        compute_prefill_saving,
        compute_energy_saving,
        bandwidth_decode_saving,
        bandwidth_energy_saving,
        batch_energy_saving,
    )


def _signature(
    world_seed: int, world_class: WorldClass
) -> tuple[HiddenWorld, tuple[float, ...]]:
    world = sample_certified_world(world_seed, world_class)
    screen = screen_world(world)
    if not screen.accepted:
        raise AssertionError("certified sampler returned a rejected world")
    return world, _pilot_features(world, world_seed + 900_000_000)


def _nearest_centroid_accuracy(
    rows: list[tuple[WorldClass, tuple[float, ...]]],
) -> float:
    training = rows[::2]
    testing = rows[1::2]
    dimensions = len(rows[0][1])
    centers = {}
    for world_class in WorldClass:
        class_rows = [features for label, features in training if label == world_class]
        centers[world_class] = tuple(
            mean(features[index] for features in class_rows) for index in range(dimensions)
        )
    location = tuple(
        mean(features[i] for _, features in training) for i in range(dimensions)
    )
    scale = tuple(
        max(
            1e-12,
            math.sqrt(mean((features[i] - location[i]) ** 2 for _, features in training)),
        )
        for i in range(dimensions)
    )
    correct = 0
    for label, features in testing:
        predicted = min(
            WorldClass,
            key=lambda candidate: sum(
                ((features[index] - centers[candidate][index]) / scale[index]) ** 2
                for index in range(dimensions)
            ),
        )
        correct += predicted == label
    return correct / len(testing)


def _arm_phases(
    world: HiddenWorld, contrast_name: str
) -> tuple[tuple[float, _ArmPhase, _ArmPhase], ...]:
    contrast = CONTRASTS[contrast_name]
    rows = []
    for point in WORKLOAD_POPULATIONS[contrast.population_id]:
        arms = []
        for arm in (contrast.baseline, contrast.candidate):
            session = evaluate_expected_session(
                world,
                Configuration(
                    Workload(point.input_tokens, point.output_tokens, arm.batch_size),
                    arm.compute_scale,
                    arm.bandwidth_scale,
                ),
            )
            parameters = world.parameters
            arms.append(
                _ArmPhase(
                    session.prefill.time_s.midpoint,
                    session.prefill.power_w.midpoint,
                    parameters["e_start_pre"],
                    session.decode.time_s.midpoint,
                    session.decode.power_w.midpoint,
                    parameters["e_start_dec"],
                    arm.batch_size,
                )
            )
        rows.append((point.probability, arms[0], arms[1]))
    return tuple(rows)


def _draw_observation(
    rows: tuple[tuple[float, _ArmPhase, _ArmPhase], ...],
    rng: random.Random,
) -> float:
    draw = rng.random()
    cumulative = 0.0
    selected = rows[-1]
    for row in rows:
        cumulative += row[0]
        if draw <= cumulative:
            selected = row
            break

    def energy(arm: _ArmPhase) -> float:
        prefill = (
            arm.prefill_time
            * (1 + rng.uniform(-TIME_NOISE_RELATIVE, TIME_NOISE_RELATIVE))
            * arm.prefill_power
            * (1 + rng.uniform(-POWER_NOISE_RELATIVE, POWER_NOISE_RELATIVE))
            + arm.prefill_start
        )
        decode = (
            arm.decode_time
            * (1 + rng.uniform(-TIME_NOISE_RELATIVE, TIME_NOISE_RELATIVE))
            * arm.decode_power
            * (1 + rng.uniform(-POWER_NOISE_RELATIVE, POWER_NOISE_RELATIVE))
            + arm.decode_start
        )
        return (prefill + decode) / arm.batch_size

    return (energy(selected[1]) - energy(selected[2])) / E_SCALE_JOULE


def _confirmation_support_probability(
    world: HiddenWorld,
    contrast_name: str,
    streams: int,
    seed_base: int,
) -> float:
    ir = EProcessIR(
        kind="bounded_mean",
        backend="adaptive_betting_v1",
        backend_version=1,
        normalization="affine_to_unit_interval_v1",
        lower=-1.0,
        upper=1.0,
        direction="greater",
        null_boundary=SCIENTIFIC_MARGIN,
        configuration=CompilerPolicy().backend_configuration(),
    )
    threshold = math.log(1 / FAMILY_ALPHA)
    rows = _arm_phases(world, contrast_name)
    cap = CONFIRMATION_RESOURCE_COUNT * CONFIRMATION_OBSERVATIONS_PER_RESOURCE
    supported = 0
    for stream in range(streams):
        process = instantiate_eprocess(ir)
        rng = random.Random(seed_base + stream)
        for _ in range(cap):
            process.update(_draw_observation(rows, rng))
            if process.log_e_value >= threshold:
                supported += 1
                break
    return supported / streams


def run_calibration(
    *,
    worlds_per_class: int = 16,
    confirmation_streams_per_world: int = 4,
    seed: int = 20260820,
) -> CalibrationReport:
    """Run the frozen deterministic calibration experiment."""

    if worlds_per_class < 4 or worlds_per_class % 2:
        raise ValueError("worlds_per_class must be an even integer of at least four")
    if confirmation_streams_per_world < 1:
        raise ValueError("confirmation_streams_per_world must be positive")
    rows: list[tuple[WorldClass, tuple[float, ...]]] = []
    response_partition_checks: list[bool] = []
    attempts: dict[WorldClass, list[int]] = {item: [] for item in WorldClass}
    alternative: dict[WorldClass, list[bool]] = {item: [] for item in WorldClass}
    support: dict[WorldClass, list[float]] = {item: [] for item in WorldClass}
    sampled_labels: list[WorldClass] = []
    accepted_secondary_mixtures: list[bool] = []
    for class_index, world_class in enumerate(WorldClass):
        contrast_name = _TARGET_CONTRAST[world_class]
        for index in range(worlds_per_class):
            world_seed = seed + class_index * 100_000 + index
            world, features = _signature(world_seed, world_class)
            response = classify_response(world)
            response_partition_checks.append(response.equivalence_class == world_class)
            if response.equivalence_class is None:
                raise AssertionError("certified sampler returned an unclassified world")
            rows.append((response.equivalence_class, features))
            sampled_labels.append(response.equivalence_class)
            accepted_secondary_mixtures.append(world.secondary_mechanism is not None)
            attempts[world_class].append(world.draw_attempt)
            certificate = certify_contrast(world, contrast_name)
            alternative[world_class].append(certificate.truth == "alternative")
            support[world_class].append(
                _confirmation_support_probability(
                    world,
                    contrast_name,
                    confirmation_streams_per_world,
                    seed_base=world_seed * 1000,
                )
            )
    return CalibrationReport(
        worlds_per_class=worlds_per_class,
        confirmation_streams_per_world=confirmation_streams_per_world,
        prior_only_policy_version=FROZEN_PRIOR_ONLY_POLICY.version,
        prior_only_accuracy=mean(
            FROZEN_PRIOR_ONLY_POLICY.predict() == label for label in sampled_labels
        ),
        observation_classifier_accuracy=_nearest_centroid_accuracy(rows),
        response_partition_consistency=mean(response_partition_checks),
        null_or_reversal_frequency=0.25,
        secondary_mixture_proposal_probability=(SECONDARY_MIXTURE_PROPOSAL_PROBABILITY),
        accepted_secondary_mixture_frequency=mean(accepted_secondary_mixtures),
        mean_rejection_attempts={item.value: mean(attempts[item]) for item in WorldClass},
        target_alternative_rate={
            item.value: mean(alternative[item]) for item in WorldClass
        },
        confirmation_support_rate={item.value: mean(support[item]) for item in WorldClass},
        pilot_budget_units=6 * 4,
        confirmation_observation_cap=(
            CONFIRMATION_RESOURCE_COUNT * CONFIRMATION_OBSERVATIONS_PER_RESOURCE
        ),
        scientific_margin=SCIENTIFIC_MARGIN,
        alpha=FAMILY_ALPHA,
    )
