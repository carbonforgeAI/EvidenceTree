"""Derive the public 8×4 exploratory replicate from a verified v13 bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from benchmarks.llmservingsim_discovery.infra.pins import load_pins, sha256_file
from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    LLMSERVINGSIM_COMMIT,
    PublicRunMeasurements,
    ResponseBank,
    canonical_block_id,
    canonical_factor_grid,
    canonical_json,
    canonical_policies,
)

from .protocol import REFERENCE_SCHEMA_VERSION, validate_historical_reference_manifest

REFERENCE_ROW_SCHEMA_VERSION = "evidencetree.llmservingsim-reference-row.v2"


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def build_historical_reference(
    *,
    bank_path: str | Path,
    output_jsonl: str | Path,
    output_manifest: str | Path,
    source_lineage: str,
) -> dict[str, Any]:
    """Select realization zero without relabeling its original provenance."""

    if source_lineage != "v13":
        raise ValueError("source_lineage must be the frozen v13 campaign")
    bank_file = Path(bank_path).resolve()
    bank = ResponseBank.from_dict(json.loads(bank_file.read_text(encoding="utf-8")))
    bank_sha256 = sha256_file(bank_file)
    expected_profiles = load_pins()["simulator_inputs"][
        "provenance_profile_sha256"
    ]
    if any(
        receipt.provenance.llmservingsim_commit != LLMSERVINGSIM_COMMIT
        or receipt.provenance.container_digest != ASTRASIM_CONTAINER_DIGEST
        or dict(receipt.provenance.profile_sha256) != expected_profiles
        for receipt in bank.receipts
    ):
        raise ValueError("historical bank does not match the pinned simulator inputs")
    rows: list[dict[str, Any]] = []
    for factors in canonical_factor_grid():
        block_id = canonical_block_id(factors, 0)
        for policy in canonical_policies():
            receipt = bank.lookup(block_id, policy.policy_id)
            rows.append(
                {
                    "schema_version": REFERENCE_ROW_SCHEMA_VERSION,
                    "context": factors.to_dict(),
                    "policy_id": policy.policy_id.value,
                    "realization": 0,
                    "measurements": PublicRunMeasurements.from_raw(receipt).to_dict(),
                    "historical_provenance": {
                        "source_lineage": source_lineage,
                        "source_run_id": receipt.run_id,
                        "source_receipt_sha256": receipt.digest(),
                        "source_bank_sha256": bank_sha256,
                        "llmservingsim_commit": receipt.provenance.llmservingsim_commit,
                        "container_digest": receipt.provenance.container_digest,
                        "profile_sha256": dict(receipt.provenance.profile_sha256),
                    },
                    "historical_only": True,
                    "confirmation_evidence": False,
                    "generated_by_v2_provider": False,
                }
            )
    if len(rows) != 32:
        raise AssertionError("historical reference must contain exactly 32 rows")
    dataset = Path(output_jsonl).resolve()
    encoded = "".join(canonical_json(row) + "\n" for row in rows).encode()
    _write_new(dataset, encoded)
    infra = Path(__file__).resolve().parents[1] / "llmservingsim_discovery" / "infra"
    manifest = {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "dataset_sha256": hashlib.sha256(encoded).hexdigest(),
        "media_type": "application/x-ndjson",
        "row_count": 32,
        "replicates_per_context_policy": 1,
        "factor_levels": {
            "prefix_reuse": ["none", "high"],
            "arrival_pattern": ["sparse", "bursty"],
            "request_mix": ["prefill_heavy", "decode_heavy"],
        },
        "policy_ids": [policy.policy_id.value for policy in canonical_policies()],
        "simulator": {
            "source_commit": LLMSERVINGSIM_COMMIT,
            "container_sha256": ASTRASIM_CONTAINER_DIGEST.removeprefix("sha256:"),
            "config_sha256": sha256_file(
                infra / "configs/single_node_power_instance.json"
            ),
            "workload_generator_sha256": sha256_file(infra / "workload.py"),
            "metric_schema_version": "carbonforge.servingsim.public-run.v1",
        },
    }
    manifest = validate_historical_reference_manifest(manifest)
    _write_new(
        Path(output_manifest).resolve(),
        (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode(),
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmservingsim-v2-reference")
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--source-lineage", required=True)
    args = parser.parse_args(argv)
    manifest = build_historical_reference(
        bank_path=args.bank,
        output_jsonl=args.output_jsonl,
        output_manifest=args.output_manifest,
        source_lineage=args.source_lineage,
    )
    print(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
