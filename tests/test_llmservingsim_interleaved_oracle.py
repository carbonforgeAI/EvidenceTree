from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import (
    CampaignAuditLog,
    _confirmation_design,
    _evaluator_design,
)
from benchmarks.llmservingsim_mcp_pilot.interleaved_oracle import (
    EVALUATOR_CELL_COUNT,
    GLOBAL_EVALUATOR_DESIGN_SHA256,
    GLOBAL_PREREGISTRATION_FILE_SHA256,
    _selected_control_claim,
    build_evaluator_cell_record,
    evaluator_cells,
    load_global_preregistration,
    run_evaluator_cell,
    validate_evaluator_cell,
    validate_global_preregistration,
)
from carbonforge_minilab_host.servingsim.claims_v2 import (
    compile_serving_claim,
    serving_claim_from_dict,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json
from tests.test_llmservingsim_oracle_v2 import _Executor

ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION = (
    ROOT
    / "paper"
    / "data"
    / "llmservingsim"
    / "interleaved-global-evaluator-preregistration.json"
)


def test_global_preregistration_authenticates_the_exact_seed_100_design() -> None:
    preregistration, design = load_global_preregistration(PREREGISTRATION)
    cells = evaluator_cells(design)
    indices = [cell["workload"]["generator_index"] for cell in cells]
    contexts = [canonical_json(cell["workload"]["context"]) for cell in cells]

    assert preregistration["evaluator_design_sha256"] == GLOBAL_EVALUATOR_DESIGN_SHA256
    assert len(cells) == EVALUATOR_CELL_COUNT == 128
    assert indices == list(range(20_000_000, 20_000_128))
    assert set(indices).isdisjoint(range(32))
    assert set(Counter(contexts).values()) == {16}
    for seed in range(100, 104):
        confirmation, _, _ = _confirmation_design(seed)
        assert set(indices).isdisjoint(
            workload.generator_index for workload in confirmation.values()
        )


def test_global_preregistration_rejects_content_or_file_identity_changes(
    tmp_path: Path,
) -> None:
    raw = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    raw["scientist_array_job_id"] = "different"
    with pytest.raises(ValueError, match="frozen design"):
        validate_global_preregistration(raw)

    semantically_identical = tmp_path / "reformatted.json"
    semantically_identical.write_text(
        canonical_json(json.loads(PREREGISTRATION.read_text(encoding="utf-8"))),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="artifact digest"):
        load_global_preregistration(semantically_identical)


def test_evaluator_cell_executes_the_fixed_four_policy_plan() -> None:
    _, design = load_global_preregistration(PREREGISTRATION)
    executor = _Executor()
    record = build_evaluator_cell_record(design=design, cell_index=0, executor=executor)

    assert validate_evaluator_cell(record, design) == record
    assert len(executor.plans) == 1
    assert record["design_sha256"] == GLOBAL_EVALUATOR_DESIGN_SHA256
    assert executor.plans[0].workload.private_workload_key.startswith(
        "evaluator-s100-cell-000-20000000"
    )


def test_run_cell_rejects_boolean_index_before_runtime_access(tmp_path: Path) -> None:
    assert GLOBAL_PREREGISTRATION_FILE_SHA256 == (
        "938e224e14328775fc33dd9290c4493336bdc9c09a28b8d16d53cd6b865a10cf"
    )
    with pytest.raises(ValueError, match="cell index"):
        run_evaluator_cell(
            preregistration_path=PREREGISTRATION,
            cell_index=True,
            run_root=tmp_path / "run",
            runtime_root=tmp_path / "run" / "runtime",
            output=tmp_path / "run" / "cell.json",
        )


def _control_episode(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    claim = {
        "claim_type": "factor_interaction",
        "factor": "prefix_reuse",
        "favored_level": "high",
        "reference_level": "none",
        "candidate_policy_id": "cache_on_batch_conservative",
        "baseline_policy_id": "cache_off_batch_conservative",
    }
    digest = compile_serving_claim(serving_claim_from_dict(claim)).scientific_digest()
    claim_id = f"serving-claim-{digest[:24]}"
    design, commitment = _evaluator_design(5)
    (tmp_path / "sealed-evaluator-design.json").write_text(
        canonical_json(design) + "\n", encoding="utf-8"
    )
    (tmp_path / "evaluator-commitment.json").write_text(
        canonical_json(
            {
                "schema_version": "evidencetree.llmservingsim-evaluator-commitment.v1",
                "design_sha256": commitment,
                "tape_status": "committed_not_instantiated",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = {
        "selected_claim_id": claim_id,
        "conclusion": "unvalidated",
        "scientific_summary": "Selected exploratory interaction.",
        "caveats": ["No protected evidence was exposed."],
        "evidence_experiment_ids": ["experiment-a"],
        "analysis_artifact_sha256": "a" * 64,
        "selected_claim_digest": digest,
        "condition": "no_evidencetree",
    }
    submission = {
        "schema_version": "evidencetree.llmservingsim-control-submission.v1",
        "condition": "no_evidencetree",
        "evaluator_tape_status": "not_instantiated",
        "evaluator_commitment_sha256": commitment,
        "claims": [
            {
                "claim_id": claim_id,
                "claim_digest": digest,
                "claim": claim,
                "evidence_experiment_ids": ["experiment-a"],
                "state": "frozen_unvalidated",
            }
        ],
        "final_report": report,
    }
    submission_path = tmp_path / "control-submission.json"
    submission_path.write_text(canonical_json(submission) + "\n", encoding="utf-8")
    audit = CampaignAuditLog(tmp_path / "campaign-actions.jsonl")
    audit.append(
        "preregister_evaluator",
        {
            "design_sha256": commitment,
            "tape_status": "committed_not_instantiated",
        },
    )
    audit.append(
        "finish_run",
        {
            "selected_claim_id": claim_id,
            "submission_sha256": hashlib.sha256(
                canonical_json(submission).encode()
            ).hexdigest(),
            "evaluator_tape_status": "not_instantiated",
        },
    )
    summary: dict[str, object] = {
        "campaign_actions": ["preregister_evaluator", "finish_run"],
        "condition_audit": {
            "submission_sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
            "selected_claim_id": claim_id,
            "evaluator_design_sha256": commitment,
            "evaluator_tape_untouched": True,
            "evaluator_preregistered": True,
        },
    }
    return tmp_path, summary


def test_control_selection_is_bound_to_claim_result_and_hash_chain(
    tmp_path: Path,
) -> None:
    episode, summary = _control_episode(tmp_path)
    claim, report = _selected_control_claim(episode, summary)
    assert claim["factor"] == "prefix_reuse"
    assert report["selected_claim_id"].startswith("serving-claim-")

    submission_path = episode / "control-submission.json"
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    submission["claims"][0]["claim"]["factor"] = "arrival_pattern"
    submission["claims"][0]["claim"]["favored_level"] = "bursty"
    submission["claims"][0]["claim"]["reference_level"] = "sparse"
    submission_path.write_text(canonical_json(submission) + "\n", encoding="utf-8")
    summary["condition_audit"]["submission_sha256"] = hashlib.sha256(
        submission_path.read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="identity authentication"):
        _selected_control_claim(episode, summary)
