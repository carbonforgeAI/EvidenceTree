"""A tiny numpy MLP evaluated on fresh stratified splits.

One evaluation of configuration ``c`` under seed ``s`` draws a stratified
train/validation split of the dataset from ``s``, standardizes features with
training-fold statistics, trains ``c`` from an initialization derived from
``(s, c)`` by full-batch gradient descent, and reports validation accuracy.
Because the split depends on the seed only, two configurations evaluated under
the same seed are paired on identical data, and the paired difference under
seed ``s`` is exactly ``accuracy(candidate, s) - accuracy(incumbent, s)``.
The oracle matrix in ``oracle.py`` and the live confirmation streams in
``provider.py`` therefore estimate the same estimand.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np  # noqa: E402

try:
    from . import space
except ImportError:  # direct script execution
    import space

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

DATASETS = ("iris",)
VAL_FRACTION = 1 / 3


@dataclass(frozen=True)
class Dataset:
    name: str
    features: np.ndarray
    labels: np.ndarray
    n_classes: int

    @property
    def size(self) -> int:
        return int(self.labels.shape[0])


def _parse(name: str) -> Dataset:
    if name == "iris":
        rows = [
            line.split(",")
            for line in (DATA_DIR / "iris.data").read_text().splitlines()
            if line.strip()
        ]
        classes = sorted({row[4] for row in rows})
        features = np.array([[float(v) for v in row[:4]] for row in rows])
        labels = np.array([classes.index(row[4]) for row in rows])
    else:
        raise ValueError(f"unknown dataset: {name}")
    return Dataset(name, features, labels, int(labels.max()) + 1)


@cache
def load(name: str) -> Dataset:
    return _parse(name)


def stratified_split(
    labels: np.ndarray, rng: np.random.Generator, val_fraction: float = VAL_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    train, val = [], []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        members = members[rng.permutation(members.size)]
        n_val = int(round(members.size * val_fraction))
        val.append(members[:n_val])
        train.append(members[n_val:])
    return np.concatenate(train), np.concatenate(val)


def init_seed(seed: int, code: int) -> int:
    key = f"init|{seed}|{code}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def train_accuracy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    cfg: space.Config,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0) + 1e-8
    x_train = (x_train - mean) / scale
    x_val = (x_val - mean) / scale
    n, d = x_train.shape
    h = cfg.width
    w1 = rng.standard_normal((d, h)) / np.sqrt(d)
    b1 = np.zeros(h)
    w2 = rng.standard_normal((h, n_classes)) / np.sqrt(h)
    b2 = np.zeros(n_classes)
    targets = np.eye(n_classes)[y_train]
    lr, wd = cfg.learning_rate, cfg.weight_decay
    with np.errstate(all="ignore"):
        for _ in range(cfg.epochs):
            hidden = np.tanh(x_train @ w1 + b1)
            logits = hidden @ w2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            grad = (probs - targets) / n
            g_w2 = hidden.T @ grad + wd * w2
            g_b2 = grad.sum(axis=0)
            g_hidden = (grad @ w2.T) * (1.0 - hidden * hidden)
            g_w1 = x_train.T @ g_hidden + wd * w1
            g_b1 = g_hidden.sum(axis=0)
            w1 -= lr * g_w1
            b1 -= lr * g_b1
            w2 -= lr * g_w2
            b2 -= lr * g_b2
        logits = np.tanh(x_val @ w1 + b1) @ w2 + b2
    logits = np.nan_to_num(logits, nan=0.0, posinf=1e300, neginf=-1e300)
    return float((logits.argmax(axis=1) == y_val).mean())


def accuracy(dataset: Dataset, code: int, seed: int) -> float:
    """Validation accuracy of configuration ``code`` under evaluation seed ``seed``."""

    rng = np.random.default_rng(seed)
    train, val = stratified_split(dataset.labels, rng)
    return train_accuracy(
        dataset.features[train],
        dataset.labels[train],
        dataset.features[val],
        dataset.labels[val],
        dataset.n_classes,
        space.config(code),
        init_seed(seed, code),
    )


def paired_difference(dataset: Dataset, incumbent: int, candidate: int, seed: int) -> float:
    """Unclipped ``accuracy(candidate) - accuracy(incumbent)`` on one shared split."""

    return accuracy(dataset, candidate, seed) - accuracy(dataset, incumbent, seed)
