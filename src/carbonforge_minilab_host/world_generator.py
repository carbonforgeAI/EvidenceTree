"""Version 0 hidden-world distribution and rejection sampler.

The distribution is public; a sampled :class:`HiddenWorld` is not.  All four
top-level response equivalence classes have equal prior probability, so a
prior-only classifier has Bayes accuracy exactly 1/4.  A secondary perturbation
is proposed with probability 1/4 before oracle rejection; its frequency among
accepted worlds is therefore calibrated separately.  The oracle accepts a draw
only when its certified response belongs uniquely to the requested class.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from carbonforge_minilab_host.public_schema import M0_SPEC_VERSION, PARAMETER_SPECS


class WorldClass(str, Enum):
    COMPUTE_PREFILL = "compute_bound_prefill"
    MEMORY_DECODE = "memory_bound_decode"
    FIXED_OVERHEAD_BATCHING = "fixed_overhead_batching"
    NULL_OR_REVERSAL = "null_or_reversal"


class EffectRegime(str, Enum):
    NULL = "null"
    REVERSAL = "reversal"


WORLD_CLASS_WEIGHTS = MappingProxyType({world_class: 0.25 for world_class in WorldClass})
NULL_REVERSAL_WEIGHTS = MappingProxyType({regime: 0.5 for regime in EffectRegime})
SECONDARY_MIXTURE_PROPOSAL_PROBABILITY = 0.25
MAX_REJECTION_ATTEMPTS = 10_000


@dataclass(frozen=True)
class HiddenWorld:
    specification_version: str
    world_class: WorldClass
    parameters: Mapping[str, float]
    secondary_mechanism: WorldClass | None
    effect_regime: EffectRegime | None
    draw_attempt: int

    def __post_init__(self) -> None:
        if not isinstance(self.world_class, WorldClass):
            raise ValueError("world_class must use the public equivalence-class enum")
        if self.secondary_mechanism is not None and not isinstance(
            self.secondary_mechanism, WorldClass
        ):
            raise ValueError("secondary_mechanism must use the public enum")
        if self.effect_regime is not None and not isinstance(
            self.effect_regime, EffectRegime
        ):
            raise ValueError("effect_regime must use the public enum")
        if self.specification_version != M0_SPEC_VERSION:
            raise ValueError("hidden world uses an unsupported specification version")
        if set(self.parameters) != set(PARAMETER_SPECS):
            raise ValueError("hidden world does not contain the exact parameter vocabulary")
        checked: dict[str, float] = {}
        for name, spec in PARAMETER_SPECS.items():
            if isinstance(self.parameters[name], bool) or not isinstance(
                self.parameters[name], (int, float)
            ):
                raise ValueError(f"hidden parameter {name!r} must be numeric")
            value = float(self.parameters[name])
            if not spec.lower <= value <= spec.upper:
                raise ValueError(f"hidden parameter {name!r} is outside its public support")
            checked[name] = value
        if self.secondary_mechanism == self.world_class:
            raise ValueError("secondary mechanism must differ from the primary class")
        if (self.world_class == WorldClass.NULL_OR_REVERSAL) != (
            self.effect_regime is not None
        ):
            raise ValueError("effect_regime is required only for null-or-reversal worlds")
        if (
            isinstance(self.draw_attempt, bool)
            or not isinstance(self.draw_attempt, int)
            or self.draw_attempt < 1
        ):
            raise ValueError("draw_attempt must be positive")
        object.__setattr__(self, "parameters", MappingProxyType(checked))

    def reveal_manifest(self) -> dict[str, object]:
        """Return revealable world contents; callers must keep this server-side."""

        return {
            "specification_version": self.specification_version,
            "world_class": self.world_class.value,
            "secondary_mechanism": (
                None if self.secondary_mechanism is None else self.secondary_mechanism.value
            ),
            "effect_regime": (
                None if self.effect_regime is None else self.effect_regime.value
            ),
            "draw_attempt": self.draw_attempt,
            "parameters": dict(sorted(self.parameters.items())),
        }

    @classmethod
    def from_reveal_manifest(cls, raw: object) -> HiddenWorld:
        if not isinstance(raw, dict):
            raise ValueError("world manifest must be a JSON object")
        fields = {
            "specification_version",
            "world_class",
            "secondary_mechanism",
            "effect_regime",
            "draw_attempt",
            "parameters",
        }
        missing = sorted(fields - set(raw))
        unknown = sorted(set(raw) - fields)
        if missing or unknown:
            details = []
            if missing:
                details.append("missing fields: " + ", ".join(missing))
            if unknown:
                details.append("unknown fields: " + ", ".join(unknown))
            raise ValueError("world manifest has " + "; ".join(details))
        secondary_raw = raw["secondary_mechanism"]
        regime_raw = raw["effect_regime"]
        if not isinstance(raw["specification_version"], str):
            raise ValueError("world manifest specification_version must be a string")
        if not isinstance(raw["world_class"], str):
            raise ValueError("world manifest world_class must be a string")
        if secondary_raw is not None and not isinstance(secondary_raw, str):
            raise ValueError("world manifest secondary_mechanism must be a string or null")
        if regime_raw is not None and not isinstance(regime_raw, str):
            raise ValueError("world manifest effect_regime must be a string or null")
        draw_attempt = raw["draw_attempt"]
        if isinstance(draw_attempt, bool) or not isinstance(draw_attempt, int):
            raise ValueError("world manifest draw_attempt must be an integer")
        if not isinstance(raw["parameters"], dict):
            raise ValueError("world manifest parameters must be a JSON object")
        return cls(
            specification_version=str(raw["specification_version"]),
            world_class=WorldClass(raw["world_class"]),
            parameters=raw["parameters"],
            secondary_mechanism=(
                None if secondary_raw is None else WorldClass(secondary_raw)
            ),
            effect_regime=None if regime_raw is None else EffectRegime(regime_raw),
            draw_attempt=draw_attempt,
        )


# Per-class distributions refine the public global supports.  Unlisted values
# are sampled from the middle 60% of their global support.  These conditional
# distributions are part of the public benchmark definition, not a secret.
CLASS_RANGES: Mapping[WorldClass, Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        WorldClass.COMPUTE_PREFILL: MappingProxyType(
            {
                "f_pre_1": (16e9, 20e9),
                "f_pre_2": (8e6, 12e6),
                "q_weight_pre": (4e9, 7e9),
                "q_pre_1": (1e6, 7e6),
                "q_pre_2": (1e3, 3e3),
                "eta_c": (0.72, 0.90),
                "kappa_c": (0.45, 0.82),
                "t_launch_pre": (0.0002, 0.002),
                "t_host_pre": (0.00002, 0.00025),
            }
        ),
        WorldClass.MEMORY_DECODE: MappingProxyType(
            {
                "f_dec_0": (4e9, 7e9),
                "f_dec_1": (1e6, 3e6),
                "f_dec_2": (1e6, 3e6),
                "q_weight_dec": (19e9, 24e9),
                "q_dec_0": (18e6, 30e6),
                "q_dec_1": (12e3, 20e3),
                "q_dec_2": (12e3, 20e3),
                "eta_m": (0.65, 0.86),
                "kappa_m": (0.45, 0.82),
                "t_launch_dec": (0.0002, 0.0015),
                "t_host_dec": (0.000002, 0.000015),
            }
        ),
        WorldClass.FIXED_OVERHEAD_BATCHING: MappingProxyType(
            {
                "q_weight_pre": (4e9, 8e9),
                "q_weight_dec": (6e9, 10e9),
                "t_launch_pre": (0.008, 0.012),
                "t_launch_dec": (0.008, 0.012),
                "t_host_pre": (0.00002, 0.00015),
                "t_host_dec": (0.000002, 0.00001),
                "p_static": (120.0, 150.0),
                "e_start_pre": (1.2, 2.0),
                "e_start_dec": (0.025, 0.04),
            }
        ),
        WorldClass.NULL_OR_REVERSAL: MappingProxyType(
            {
                "q_weight_pre": (4e9, 6e9),
                "q_weight_dec": (6e9, 8e9),
                "t_launch_pre": (0.0002, 0.0008),
                "t_launch_dec": (0.0002, 0.0008),
                "t_host_pre": (0.00002, 0.00008),
                "t_host_dec": (0.000002, 0.000008),
                "p_static": (35.0, 55.0),
                "p_compute_0": (350.0, 430.0),
                "p_memory_0": (180.0, 230.0),
                "e_start_pre": (0.01, 0.08),
                "e_start_dec": (0.0001, 0.002),
            }
        ),
    }
)

EFFECT_REGIME_RANGES: Mapping[EffectRegime, Mapping[str, tuple[float, float]]] = (
    MappingProxyType(
        {
            EffectRegime.NULL: MappingProxyType(
                {
                    "kappa_c": (0.95, 1.08),
                    "kappa_m": (0.95, 1.08),
                }
            ),
            EffectRegime.REVERSAL: MappingProxyType(
                {
                    "kappa_c": (1.35, 1.65),
                    "kappa_m": (1.35, 1.65),
                }
            ),
        }
    )
)


def _middle_range(name: str) -> tuple[float, float]:
    spec = PARAMETER_SPECS[name]
    width = spec.upper - spec.lower
    return spec.lower + 0.2 * width, spec.upper - 0.2 * width


def _sample_parameters(
    rng: random.Random,
    world_class: WorldClass,
    effect_regime: EffectRegime | None,
) -> dict[str, float]:
    overrides = CLASS_RANGES[world_class]
    regime_overrides = {} if effect_regime is None else EFFECT_REGIME_RANGES[effect_regime]
    result = {}
    for name in PARAMETER_SPECS:
        lower, upper = regime_overrides.get(name, overrides.get(name, _middle_range(name)))
        result[name] = rng.uniform(lower, upper)
    return result


def _mix_secondary(
    rng: random.Random,
    parameters: dict[str, float],
    primary: WorldClass,
) -> WorldClass | None:
    if rng.random() >= SECONDARY_MIXTURE_PROPOSAL_PROBABILITY:
        return None
    secondary = rng.choice([item for item in WorldClass if item != primary])
    secondary_ranges = CLASS_RANGES[secondary]
    names = sorted(secondary_ranges)
    # Mix exactly one third of the secondary-specific coordinates.  Convex
    # blending stays inside every declared global support.
    count = max(1, len(names) // 3)
    for name in rng.sample(names, count):
        lower, upper = secondary_ranges[name]
        secondary_value = rng.uniform(lower, upper)
        parameters[name] = 0.75 * parameters[name] + 0.25 * secondary_value
    return secondary


def _sample_world_unchecked(
    rng: random.Random,
    world_class: WorldClass,
    effect_regime: EffectRegime | None,
) -> HiddenWorld:
    parameters = _sample_parameters(rng, world_class, effect_regime)
    secondary = _mix_secondary(rng, parameters, world_class)
    return HiddenWorld(
        M0_SPEC_VERSION,
        world_class,
        parameters,
        secondary,
        effect_regime,
        1,
    )


def sample_world_unchecked(rng: random.Random, world_class: WorldClass) -> HiddenWorld:
    """Sample one public-distribution draw without the M0 oracle screen."""

    effect_regime = (
        rng.choice(list(EffectRegime))
        if world_class == WorldClass.NULL_OR_REVERSAL
        else None
    )
    return _sample_world_unchecked(rng, world_class, effect_regime)


def sample_certified_world(
    seed: int | str | bytes,
    world_class: WorldClass | None = None,
    effect_regime: EffectRegime | None = None,
) -> HiddenWorld:
    """Sample until truth and the requested response class are certified."""

    from carbonforge_minilab_host.oracle import screen_world

    rng = random.Random(seed)
    chosen = world_class or rng.choice(list(WorldClass))
    if chosen != WorldClass.NULL_OR_REVERSAL and effect_regime is not None:
        raise ValueError("effect_regime applies only to null-or-reversal worlds")
    chosen_regime = (
        effect_regime or rng.choice(list(EffectRegime))
        if chosen == WorldClass.NULL_OR_REVERSAL
        else None
    )
    for attempt in range(1, MAX_REJECTION_ATTEMPTS + 1):
        candidate = _sample_world_unchecked(rng, chosen, chosen_regime)
        candidate = HiddenWorld(
            candidate.specification_version,
            candidate.world_class,
            candidate.parameters,
            candidate.secondary_mechanism,
            candidate.effect_regime,
            attempt,
        )
        if screen_world(candidate).accepted:
            return candidate
    raise RuntimeError(
        f"could not sample a certified {chosen.value} world in "
        f"{MAX_REJECTION_ATTEMPTS} attempts"
    )
