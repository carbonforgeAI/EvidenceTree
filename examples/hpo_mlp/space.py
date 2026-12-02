"""The hyperparameter grid: codec, neighborhood, and human-readable configs.

Four knobs of a one-hidden-layer tanh MLP trained by full-batch gradient
descent. A configuration is addressed by its mixed-radix ``code``; neighbors
differ by one step along exactly one axis, so every configuration has between
four and eight neighbors. The grid deliberately keeps its bad corners (one
hidden unit, ten epochs, learning rate 0.003 or 3.0) so that a search from a random
start meets large real improvements early and near-ties late.
"""

from __future__ import annotations

from dataclasses import dataclass

WIDTHS = (1, 2, 4, 8, 16, 32)
LEARNING_RATES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
EPOCHS = (10, 30, 100, 300)
WEIGHT_DECAYS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
AXES = (WIDTHS, LEARNING_RATES, EPOCHS, WEIGHT_DECAYS)
AXIS_NAMES = ("width", "learning_rate", "epochs", "weight_decay")
SPACE_SIZE = 1
for _axis in AXES:
    SPACE_SIZE *= len(_axis)


@dataclass(frozen=True)
class Config:
    width: int
    learning_rate: float
    epochs: int
    weight_decay: float

    def describe(self) -> str:
        return (
            f"width={self.width} lr={self.learning_rate:g} "
            f"epochs={self.epochs} wd={self.weight_decay:g}"
        )


def encode(indices: tuple[int, ...]) -> int:
    if len(indices) != len(AXES):
        raise ValueError(f"need {len(AXES)} axis indices: {indices}")
    code = 0
    for axis, index in zip(reversed(AXES), reversed(indices), strict=True):
        if not 0 <= index < len(axis):
            raise ValueError(f"axis index out of range: {indices}")
        code = code * len(axis) + index
    return code


def decode(code: int) -> tuple[int, ...]:
    if not 0 <= code < SPACE_SIZE:
        raise ValueError(f"code out of range: {code}")
    indices = []
    for axis in AXES:
        code, index = divmod(code, len(axis))
        indices.append(index)
    return tuple(indices)


def config(code: int) -> Config:
    w, lr, ep, wd = decode(code)
    return Config(WIDTHS[w], LEARNING_RATES[lr], EPOCHS[ep], WEIGHT_DECAYS[wd])


def neighbors(code: int) -> list[int]:
    base = decode(code)
    result = []
    for position, axis in enumerate(AXES):
        for step in (-1, 1):
            index = base[position] + step
            if 0 <= index < len(axis):
                moved = list(base)
                moved[position] = index
                result.append(encode(tuple(moved)))
    return sorted(result)
