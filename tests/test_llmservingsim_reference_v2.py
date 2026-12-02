from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.llmservingsim_discovery.infra.pins import load_pins
from benchmarks.llmservingsim_discovery_v2.reference import (
    REFERENCE_ROW_SCHEMA_VERSION,
    build_historical_reference,
)
from carbonforge_minilab_host.servingsim.provider_v2 import _load_reference_rows
from carbonforge_minilab_host.servingsim.schema import (
    ResponseBank,
    canonical_json,
)
from tests.test_servingsim_domain import _bank


def _pinned_bank(path: Path) -> ResponseBank:
    raw = _bank().to_dict()
    profiles = load_pins()["simulator_inputs"]["provenance_profile_sha256"]
    for receipt in raw["receipts"]:
        receipt["provenance"]["profile_sha256"] = profiles
    bank = ResponseBank.from_dict(raw)
    path.write_text(canonical_json(bank.to_dict()) + "\n", encoding="utf-8")
    return bank


def test_reference_builder_preserves_v13_lineage_and_matches_provider(
    tmp_path: Path,
) -> None:
    bank_path = tmp_path / "bank.json"
    _pinned_bank(bank_path)
    dataset = tmp_path / "reference.jsonl"
    manifest_path = tmp_path / "reference-manifest.json"

    manifest = build_historical_reference(
        bank_path=bank_path,
        output_jsonl=dataset,
        output_manifest=manifest_path,
        source_lineage="v13",
    )

    encoded = dataset.read_bytes()
    rows = [json.loads(line) for line in encoded.splitlines()]
    assert manifest["dataset_sha256"] == hashlib.sha256(encoded).hexdigest()
    assert len(rows) == 32
    assert {row["schema_version"] for row in rows} == {
        REFERENCE_ROW_SCHEMA_VERSION
    }
    assert all(row["historical_only"] is True for row in rows)
    assert all(row["confirmation_evidence"] is False for row in rows)
    assert all(
        row["historical_provenance"]["source_lineage"] == "v13" for row in rows
    )
    assert len(_load_reference_rows(dataset)) == 32


def test_reference_builder_rejects_relabeling_or_unpinned_bank(tmp_path: Path) -> None:
    bank_path = tmp_path / "bank.json"
    bank_path.write_text(canonical_json(_bank().to_dict()) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="v13"):
        build_historical_reference(
            bank_path=bank_path,
            output_jsonl=tmp_path / "wrong-lineage.jsonl",
            output_manifest=tmp_path / "wrong-lineage.json",
            source_lineage="v14",
        )
    with pytest.raises(ValueError, match="pinned simulator inputs"):
        build_historical_reference(
            bank_path=bank_path,
            output_jsonl=tmp_path / "untrusted.jsonl",
            output_manifest=tmp_path / "untrusted.json",
            source_lineage="v13",
        )
