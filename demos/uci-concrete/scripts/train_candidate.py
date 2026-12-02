"""Fit one exploratory candidate; use plan_candidate.py before confirmation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from candidate_model import (  # noqa: E402
    SAFE_FEATURE_MAPS,
    SOURCE_FEATURES,
    fit_standardized_candidate,
    predict_candidate,
)

FEATURES = SOURCE_FEATURES
TARGET = "compressive_strength_mpa"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="ridge-v1")
    parser.add_argument("--ridge", type=float, default=10.0)
    parser.add_argument("--feature-map", choices=SAFE_FEATURE_MAPS, default="raw_v1")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.ridge) or args.ridge < 0:
        raise ValueError("--ridge must be finite and nonnegative")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name) is None:
        raise ValueError("--name must contain only letters, digits, dot, dash, underscore")

    discovery = PROJECT_ROOT / "data" / "discovery.csv"
    manifest_path = PROJECT_ROOT / "data" / "split-manifest.json"
    candidate_path = PROJECT_ROOT / "models" / "candidates" / f"{args.name}.json"
    if candidate_path.exists() and not args.force:
        raise FileExistsError(
            f"{candidate_path} already exists; pass --force to replace it"
        )
    with discovery.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    x = np.asarray([[float(row[name]) for name in FEATURES] for row in rows])
    y = np.asarray([float(row[TARGET]) for row in rows])
    baseline_mae = float(np.mean(np.abs(y - y.mean())))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidate = fit_standardized_candidate(
        x,
        y,
        candidate_name=args.name,
        feature_map=args.feature_map,
        ridge_lambda=args.ridge,
        provenance={
            "split_manifest_sha256": _digest(manifest_path),
            "split_seed": manifest["split_seed"],
            "training_data_sha256": _digest(discovery),
        },
    )
    predictions = predict_candidate(candidate, x)
    candidate_mae = float(np.mean(np.abs(y - predictions)))
    candidate["discovery_candidate_mae_mpa"] = candidate_mae
    candidate["discovery_improvement_mpa"] = baseline_mae - candidate_mae
    candidate["discovery_mean_baseline_mae_mpa"] = baseline_mae
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = candidate_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(candidate, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(candidate_path)
    print(json.dumps(candidate, indent=2, sort_keys=True))
    print(f"candidate_sha256={_digest(candidate_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
