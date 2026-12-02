from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from evidence_tree import ELOND, Claim, OneSidedHypothesis
from evidence_tree.replay import verify_run


def _load_host_module() -> ModuleType:
    path = Path(__file__).parents[1] / "demos" / "uci-concrete" / "host.py"
    spec = importlib.util.spec_from_file_location("uci_concrete_demo_host", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_candidate(project: Path, host: ModuleType, name: str) -> tuple[str, str]:
    candidate = {
        "schema_version": 2,
        "model_type": "standardized_linear_basis",
        "baseline_prediction": 30.0,
        "candidate_name": name,
        "coefficients": [0.0] * len(host.FEATURES),
        "feature_means": [0.0] * len(host.FEATURES),
        "feature_scales": [1.0] * len(host.FEATURES),
        "source_features": list(host.FEATURES),
        "basis_features": list(host.FEATURES),
        "feature_map": "raw_v1",
        "intercept": 30.0,
        "ridge_lambda": 1.0,
        "training_rows": 4,
    }
    relative = f"models/candidates/{name}.json"
    path = project / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(candidate), encoding="utf-8")
    return relative, hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fixture(project: Path, host: ModuleType) -> list[str]:
    resources = []
    for resource_index in range(1, 3):
        resource_id = f"{host.RESOURCE_PREFIX}{resource_index}"
        relative = f"private/confirmation/heldout-v{resource_index}.csv"
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(
                target,
                fieldnames=(
                    "uci_row_id",
                    *host.FEATURES,
                    "compressive_strength_mpa",
                ),
            )
            writer.writeheader()
            for row_id, outcome in ((1, 20.0), (2, 40.0)):
                writer.writerow(
                    {
                        "uci_row_id": resource_index * 10 + row_id,
                        **{feature: 0.0 for feature in host.FEATURES},
                        "compressive_strength_mpa": outcome,
                    }
                )
        resources.append(
            {
                "path": relative,
                "resource_id": resource_id,
                "rows": 2,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest_path = project / "data" / "split-manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "archive_sha256": "a" * 64,
                "confirmation_resources": resources,
                "split_seed": 20260820,
            }
        ),
        encoding="utf-8",
    )
    return [item["resource_id"] for item in resources]


def _claim(
    host: ModuleType,
    project: Path,
    path: str,
    digest: str,
    resources: list[str],
    *,
    eligible: bool = True,
) -> Claim:
    scientific = Claim(
        statement="Candidate fixture-v1 improves clipped error by more than 5 MPa.",
        population="the fixed confirmation bank",
        endpoint=host.ENDPOINT,
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="greater", null_boundary=0.05),
    )
    relative = "analysis/prospectuses/fixture-v1.json"
    prospectus_path = project / relative
    prospectus_path.parent.mkdir(parents=True, exist_ok=True)
    prospectus_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "uci_concrete_candidate_prospectus",
                "candidate": {
                    "name": "fixture-v1",
                    "path": path,
                    "sha256": digest,
                    "feature_map": "raw_v1",
                    "ridge_lambda": 1.0,
                },
                "claim_plan": {
                    "statement": scientific.statement,
                    "population": scientific.population,
                    "endpoint": scientific.endpoint,
                    "estimand": scientific.estimand,
                    "hypothesis_kind": "one_sided",
                    "direction": "greater",
                    "null_boundary": 0.05,
                    "scientific_digest": scientific.scientific_digest(),
                },
                "resource_plan": {"resource_ids": resources},
                "readiness": {"eligible": eligible},
                "multiplicity_plan": {
                    "claim_index": 1,
                    "completed_supports": 0,
                },
                "power_simulation": {
                    "allocated_alpha": ELOND(0.10).allocation(1, 0)
                },
            }
        ),
        encoding="utf-8",
    )
    prospectus_digest = hashlib.sha256(prospectus_path.read_bytes()).hexdigest()
    raw = scientific.to_dict()
    raw["metadata"] = {
        "candidate_path": path,
        "candidate_sha256": digest,
        "prospectus_path": relative,
        "prospectus_sha256": prospectus_digest,
    }
    return Claim.from_dict(raw)


def test_uci_concrete_host_resumes_and_replicates_across_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _load_host_module()
    project = tmp_path / "concrete-project"
    resources = _write_fixture(project, host)
    candidate_path, candidate_digest = _write_candidate(project, host, "fixture-v1")
    monkeypatch.setattr(host, "PROJECT_ROOT", project)
    run_dir = project / "runs" / "evidencetree" / "family-a"
    monkeypatch.setenv("EVIDENCE_TREE_CONCRETE_RUN_DIR", str(run_dir))

    first = host.build_host().tree
    assert first.resources() == tuple(resources)
    claim = _claim(host, project, candidate_path, candidate_digest, resources)
    request = first.request_verification(
        claim,
        resource_id=resources[0],
    )
    assert request.ok and request.verification_id is not None
    first.activate(request.verification_id)
    partial = first.collect(request.verification_id, max_observations=1)
    assert partial.state.value == "active"
    first.close()

    second = host.build_host().tree
    restored = second.status(request.verification_id)
    assert restored.observations == 1
    assert restored.state.value == "active"
    terminal = second.collect(request.verification_id)
    assert terminal.state.value == "inconclusive"
    replication = second.request_verification(
        claim,
        resource_id=resources[1],
    )
    assert replication.ok and replication.verification_id is not None
    replicated = second.activate(replication.verification_id)
    assert replicated.claim_index == terminal.claim_index
    assert replicated.claim_log_e_baseline == pytest.approx(terminal.log_e_value)
    second.collect(replication.verification_id)
    second.close()

    report = verify_run(run_dir)
    assert report["verified"] is True
    assert report["verifications"] == 2
    assert report["claims"] == 1


def test_uci_concrete_host_rejects_unready_or_out_of_order_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _load_host_module()
    project = tmp_path / "concrete-project"
    resources = _write_fixture(project, host)
    candidate_path, candidate_digest = _write_candidate(project, host, "fixture-v1")
    monkeypatch.setattr(host, "PROJECT_ROOT", project)
    monkeypatch.setenv(
        "EVIDENCE_TREE_CONCRETE_RUN_DIR",
        str(project / "runs" / "evidencetree" / "family-a"),
    )

    tree = host.build_host().tree
    unready = _claim(
        host,
        project,
        candidate_path,
        candidate_digest,
        resources,
        eligible=False,
    )
    rejected = tree.request_verification(unready, resource_id=resources[0])
    assert not rejected.ok
    assert "readiness gate" in rejected.diagnostics[0].message

    ready = _claim(host, project, candidate_path, candidate_digest, resources)
    rejected = tree.request_verification(ready, resource_id=resources[1])
    assert not rejected.ok
    assert "next prospectus allocation" in rejected.diagnostics[0].message
    tree.close()
