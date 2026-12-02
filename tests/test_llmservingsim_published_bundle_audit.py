from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.llmservingsim_mcp_pilot import published_bundle_audit as audit_module
from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import CampaignAuditLog
from benchmarks.llmservingsim_mcp_pilot.published_bundle_audit import (
    _discover_episodes,
    _matched_cache_pair,
    _validate_action_chain,
    _validate_analysis,
    _write_once,
    audit_campaign,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_matched_pair_requires_cache_off_on_at_one_batching_level() -> None:
    assert (
        _matched_cache_pair(
            [
                "cache_off_batch_conservative",
                "cache_on_batch_conservative",
            ]
        )
        == "conservative"
    )
    assert (
        _matched_cache_pair(
            ["cache_on_batch_aggressive", "cache_off_batch_aggressive"]
        )
        == "aggressive"
    )
    with pytest.raises(ValueError, match="one batching level"):
        _matched_cache_pair(
            ["cache_off_batch_conservative", "cache_on_batch_aggressive"]
        )
    with pytest.raises(ValueError, match="exactly two"):
        _matched_cache_pair(["cache_off_batch_conservative"])


def _action_root(tmp_path: Path, *, valid_interleaving: bool) -> tuple[Path, list[str]]:
    root = tmp_path / ("valid" if valid_interleaving else "invalid")
    audit = CampaignAuditLog(root / "campaign-actions.jsonl")
    audit.append(
        "preregister_evaluator",
        {"design_sha256": "a" * 64, "tape_status": "committed_not_instantiated"},
    )
    audit.append(
        "run_experiment", {"experiment_id": "experiment-a", "request_digest": "a"}
    )
    audit.append("register_serving_claim", {"claim_id": "claim-a"})
    audit.append("advance_claim", {"claim_id": "claim-a"})
    if valid_interleaving:
        audit.append("advance_claim", {"claim_id": "claim-a"})
        audit.append(
            "run_experiment",
            {"experiment_id": "experiment-b", "request_digest": "b"},
        )
        audit.append("register_serving_claim", {"claim_id": "claim-b"})
        audit.append("advance_claim", {"claim_id": "claim-b"})
    else:
        # A simulator call after only one update is too early: the protocol
        # specifically requires returning to the lab after update two.
        audit.append(
            "run_experiment",
            {"experiment_id": "experiment-b", "request_digest": "b"},
        )
        audit.append("advance_claim", {"claim_id": "claim-a"})
        audit.append("register_serving_claim", {"claim_id": "claim-b"})
        audit.append("advance_claim", {"claim_id": "claim-b"})
    audit.append("finish_run", {"report": {}})
    names = [record["action"] for record in audit.records()]
    return root, names


def test_action_chain_requires_lab_work_between_confirmation_and_later_evidence(
    tmp_path: Path,
) -> None:
    details = [
        {"experiment_id": "experiment-a", "request_digest": "a"},
        {"experiment_id": "experiment-b", "request_digest": "b"},
    ]
    valid, valid_names = _action_root(tmp_path, valid_interleaving=True)
    _, summary = _validate_action_chain(
        valid,
        condition="evidencetree",
        experiment_details=details,
        result_summary={"campaign_actions": valid_names},
    )
    assert summary == {
        "registrations": 2,
        "protected_advances": 3,
        "interleaving_verified": True,
    }

    invalid, invalid_names = _action_root(tmp_path, valid_interleaving=False)
    with pytest.raises(ValueError, match="after its first two protected updates"):
        _validate_action_chain(
            invalid,
            condition="evidencetree",
            experiment_details=details,
            result_summary={"campaign_actions": invalid_names},
        )


def _analysis_fixture(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    contents = {
        "analysis.py": "RESULT = 1\n",
        "analysis.json": '{"estimate":1}\n',
        "REPORT.md": "# Report\n",
    }
    for name, value in contents.items():
        (tmp_path / name).write_text(value, encoding="utf-8")
    artifact_hashes = ("b" * 64, "c" * 64, "d" * 64)
    manifest = {
        "experiments": {
            "experiment-a": {"artifact_sha256": list(artifact_hashes)}
        }
    }
    (tmp_path / "study-manifest.json").write_text(
        canonical_json(manifest) + "\n", encoding="utf-8"
    )
    published_to_source = {
        "analysis.py": "analysis.py",
        "study-manifest.json": "study_manifest.json",
        "analysis.json": "analysis.json",
        "REPORT.md": "REPORT.md",
    }
    summaries = []
    for published, source in published_to_source.items():
        path = tmp_path / published
        summaries.append(
            {"name": source, "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        )
    result = {
        "analysis_artifacts_verified": True,
        "analysis_artifacts": summaries,
    }
    report = {
        "analysis_artifact_sha256": _sha256(tmp_path / "analysis.json"),
        "evidence_experiment_ids": ["experiment-a"],
    }
    return result, report


def test_analysis_audit_binds_code_output_manifest_and_native_artifacts(
    tmp_path: Path,
) -> None:
    result, report = _analysis_fixture(tmp_path)
    checked = _validate_analysis(
        tmp_path,
        result_summary=result,
        report=report,
        artifacts_by_experiment={
            "experiment-a": ("b" * 64, "c" * 64, "d" * 64)
        },
    )
    assert checked["analysis_code_compiles"] is True
    assert checked["manifest_bound_cited_experiments"] == ["experiment-a"]

    manifest = json.loads((tmp_path / "study-manifest.json").read_text())
    manifest["experiments"]["experiment-a"]["artifact_sha256"].pop()
    (tmp_path / "study-manifest.json").write_text(
        canonical_json(manifest) + "\n", encoding="utf-8"
    )
    result, report = _analysis_fixture(tmp_path)
    # Rewrite after the fixture so its result hash reflects the deliberately
    # incomplete but otherwise authenticated manifest.
    manifest["experiments"]["experiment-a"]["artifact_sha256"].pop()
    (tmp_path / "study-manifest.json").write_text(
        canonical_json(manifest) + "\n", encoding="utf-8"
    )
    for item in result["analysis_artifacts"]:
        if item["name"] == "study_manifest.json":
            path = tmp_path / "study-manifest.json"
            item["size_bytes"] = path.stat().st_size
            item["sha256"] = _sha256(path)
    with pytest.raises(ValueError, match="omits native artifact hashes"):
        _validate_analysis(
            tmp_path,
            result_summary=result,
            report=report,
            artifacts_by_experiment={
                "experiment-a": ("b" * 64, "c" * 64, "d" * 64)
            },
        )


def _complete_layout(tmp_path: Path) -> Path:
    root = tmp_path / "interleaved"
    for condition in ("evidencetree", "no_evidencetree"):
        for pair_index in range(4):
            (root / condition / f"episode-{pair_index}-{1000 + pair_index}").mkdir(
                parents=True
            )
    return root


def test_campaign_layout_requires_exactly_four_matched_pairs_per_condition(
    tmp_path: Path,
) -> None:
    root = _complete_layout(tmp_path)
    discovered, errors = _discover_episodes(root)
    assert errors == []
    assert len(discovered) == 8
    assert [item[1] for item in discovered[:4]] == [0, 1, 2, 3]

    (root / "no_evidencetree" / "episode-3-1003").rename(
        root / "no_evidencetree" / "not-an-episode"
    )
    _, errors = _discover_episodes(root)
    assert any("unexpected episode directory" in error for error in errors)
    assert any("missing=[3]" in error for error in errors)


def test_campaign_audit_is_canonical_deterministic_and_write_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _complete_layout(tmp_path)

    def fake_episode(
        episode_root: Path, *, condition: str, pair_index: int, job_id: str
    ) -> dict[str, Any]:
        return {
            "passed": True,
            "condition": condition,
            "pair_index": pair_index,
            "confirmation_seed": 100 + pair_index,
            "job_id": job_id,
            "episode": episode_root.name,
        }

    monkeypatch.setattr(audit_module, "audit_episode", fake_episode)
    first = audit_campaign(root)
    second = audit_campaign(root)
    assert first == second
    assert first["overall_pass"] is True
    digest = first["audit_sha256"]
    body = dict(first)
    body.pop("audit_sha256")
    assert digest == hashlib.sha256(canonical_json(body).encode()).hexdigest()

    output = tmp_path / "audit.json"
    _write_once(output, first)
    _write_once(output, first)
    assert output.read_bytes() == (canonical_json(first) + "\n").encode()
    with pytest.raises(FileExistsError, match="different immutable audit"):
        _write_once(output, {**first, "overall_pass": False})
