from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from benchmarks.llmservingsim_discovery_v2.design import (
    build_private_design,
    materialize_provider_config,
    public_commitments,
    validate_private_design,
)
from benchmarks.llmservingsim_discovery_v2.protocol import (
    build_preregistration,
    digest_json,
)
from benchmarks.llmservingsim_discovery_v2.reference import (
    build_historical_reference,
)
from carbonforge_minilab_host.servingsim.provider_v2 import load_provider_config
from carbonforge_minilab_host.servingsim.schema import (
    canonical_factor_grid,
    canonical_json,
)
from tests.test_llmservingsim_reference_v2 import _pinned_bank


def _reference(root: Path) -> tuple[Path, dict[str, object]]:
    bank = root / "bank.json"
    _pinned_bank(bank)
    dataset = root / "reference.jsonl"
    manifest_path = root / "reference-manifest.json"
    manifest = build_historical_reference(
        bank_path=bank,
        output_jsonl=dataset,
        output_manifest=manifest_path,
        source_lineage="v13",
    )
    return dataset, manifest


def _design(root: Path) -> tuple[Path, Path, dict[str, object]]:
    reference, manifest = _reference(root)
    design = build_private_design(
        private_seed=b"private-v2-design-seed" * 4,
        historical_reference_jsonl=reference,
        historical_reference_manifest=manifest,
    )
    path = root / "private-design.json"
    path.write_text(canonical_json(design) + "\n", encoding="utf-8")
    return path, reference, design


def _generator_indices(value: object) -> list[int]:
    indices: list[int] = []
    if isinstance(value, dict):
        if "generator_index" in value:
            indices.append(value["generator_index"])
        for item in value.values():
            indices.extend(_generator_indices(item))
    elif isinstance(value, list):
        for item in value:
            indices.extend(_generator_indices(item))
    return indices


def test_private_design_freezes_sixteen_independent_episode_labs(
    tmp_path: Path,
) -> None:
    _, _, design = _design(tmp_path)
    assert len(design["episodes"]) == 16
    assert len(design["target_mixture"]) == 8
    assert sum(item["count_per_16"] for item in design["target_mixture"]) == 16
    assert public_commitments(design)["lab_commitment"] == design["commitments"][
        "lab_commitment"
    ]
    for episode in design["episodes"].values():
        assert len(episode["controlled_schedule"]) == 8
        assert len(episode["target_exploration"]) == 8
        assert len(episode["confirmation_resources"]) == 4
        for resource in episode["confirmation_resources"]:
            assert len(resource["target_schedule"]) == 16
            assert len(resource["factorial_rounds"]) == 8
            assert set(resource["factor_pair_draws"]) == {
                "prefix_reuse",
                "arrival_pattern",
                "request_mix",
            }


def test_generator_indices_are_seeded_unique_and_nonsequential(tmp_path: Path) -> None:
    reference, manifest = _reference(tmp_path)
    seed = b"reproducible-private-seed-v2" * 2
    first = build_private_design(
        private_seed=seed,
        historical_reference_jsonl=reference,
        historical_reference_manifest=manifest,
    )
    repeated = build_private_design(
        private_seed=seed,
        historical_reference_jsonl=reference,
        historical_reference_manifest=manifest,
    )
    different = build_private_design(
        private_seed=b"different-private-seed-v2" * 2,
        historical_reference_jsonl=reference,
        historical_reference_manifest=manifest,
    )
    first_indices = _generator_indices(first)
    repeated_indices = _generator_indices(repeated)
    different_indices = _generator_indices(different)

    assert first_indices == repeated_indices
    assert first["design_sha256"] == repeated["design_sha256"]
    assert first_indices != different_indices
    assert first["design_sha256"] != different["design_sha256"]
    assert len(first_indices) == len(set(first_indices))
    assert len(different_indices) == len(set(different_indices))
    ordered = sorted(first_indices)
    assert any(
        right - left != 1 for left, right in zip(ordered, ordered[1:], strict=False)
    )


def test_private_design_rejects_post_commit_exploration_change(tmp_path: Path) -> None:
    _, _, design = _design(tmp_path)
    tampered = copy.deepcopy(design)
    workload = tampered["episodes"]["episode-01"]["target_exploration"][0]
    workload["context"] = next(
        context.to_dict()
        for context in canonical_factor_grid()
        if context.to_dict() != workload["context"]
    )
    body = {key: value for key, value in tampered.items() if key != "design_sha256"}
    tampered["design_sha256"] = digest_json(body)
    with pytest.raises(ValueError, match="lab commitment mismatch"):
        validate_private_design(tampered)


def test_materializer_binds_provider_to_preregistration_and_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    private_design, reference, design = _design(tmp_path)
    manifest = design["historical_reference_manifest"]
    preregistration = build_preregistration(
        campaign_size=4,
        schedule_seed="public-activation-seed",
        historical_reference_manifest=manifest,
        target_mixture_commitment=design["commitments"][
            "target_mixture_commitment"
        ],
        confirmation_schedule_commitment=design["commitments"][
            "confirmation_schedule_commitment"
        ],
        oracle_schedule_commitment=design["commitments"][
            "oracle_schedule_commitment"
        ],
        lab_commitment=design["commitments"]["lab_commitment"],
    )
    preregistration_path = tmp_path / "preregistration.json"
    preregistration_path.write_text(
        canonical_json(preregistration) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    run_root = tmp_path / "episode-run"
    runtime = run_root / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "llmservingsim.sif").write_bytes(b"sif")
    (runtime / "source").mkdir()
    (runtime / "python").mkdir()
    output = run_root / "provider-input" / "provider.json"

    config = materialize_provider_config(
        private_design_path=private_design,
        preregistration_path=preregistration_path,
        episode_id="episode-01",
        run_root=run_root,
        runtime_root=runtime,
        workspace_root=run_root / "workspace",
        historical_reference_jsonl=reference,
        output=output,
    )

    loaded = load_provider_config(output)
    assert config["quotas"] == {"experiments": 8, "policy_runs": 16, "claims": 4}
    assert dict(loaded.design_binding) == design["commitments"]
    assert loaded.run_root == run_root
    assert loaded.workspace_root.is_relative_to(run_root)
    assert loaded.reference_rows[0]["historical_only"] is True


def test_materializer_rejects_a_different_public_lab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    private_design, reference, design = _design(tmp_path)
    preregistration = build_preregistration(
        campaign_size=4,
        schedule_seed="public-activation-seed",
        historical_reference_manifest=design["historical_reference_manifest"],
        target_mixture_commitment=design["commitments"][
            "target_mixture_commitment"
        ],
        confirmation_schedule_commitment=design["commitments"][
            "confirmation_schedule_commitment"
        ],
        oracle_schedule_commitment=design["commitments"][
            "oracle_schedule_commitment"
        ],
        lab_commitment="f" * 64,
    )
    preregistration_path = tmp_path / "wrong-preregistration.json"
    preregistration_path.write_text(json.dumps(preregistration), encoding="utf-8")
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    run_root = tmp_path / "wrong-episode-run"
    runtime = run_root / "runtime"
    runtime.mkdir(parents=True)
    for directory in (runtime / "source", runtime / "python"):
        directory.mkdir()
    (runtime / "llmservingsim.sif").write_bytes(b"sif")
    with pytest.raises(ValueError, match="does not match"):
        materialize_provider_config(
            private_design_path=private_design,
            preregistration_path=preregistration_path,
            episode_id="episode-01",
            run_root=run_root,
            runtime_root=runtime,
            workspace_root=run_root / "workspace",
            historical_reference_jsonl=reference,
            output=run_root / "provider.json",
        )
