"""Download the raw UCI tables into ``data/`` and verify their digests.

Usage:
    python examples/hpo_mlp/fetch.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases"
SOURCES = {
    "iris.data": (
        f"{BASE}/iris/iris.data",
        "6f608b71a7317216319b4d27b4d9bc84e6abd734eda7872b71a458569e2656c0",
    ),
}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, *, force: bool = False) -> Path:
    url, digest = SOURCES[name]
    target = DATA_DIR / name
    if force or not target.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
            target.write_bytes(response.read())
    actual = sha256_of(target)
    if actual != digest:
        raise RuntimeError(f"{name}: sha256 {actual} does not match pinned {digest}")
    return target


def main(argv: list[str] | None = None) -> int:
    for name in SOURCES:
        path = fetch(name, force="--force" in (argv or sys.argv[1:]))
        print(f"{path} {sha256_of(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
