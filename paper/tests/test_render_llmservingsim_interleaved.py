from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

PAPER_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PAPER_ROOT.parent
SCHEDULER_RECEIPT = (
    PAPER_ROOT
    / "data"
    / "llmservingsim"
    / "interleaved-scheduler-preexecution-receipt.json"
)
EVALUATOR_TREE_MANIFEST = (
    PAPER_ROOT
    / "data"
    / "llmservingsim"
    / "interleaved-evaluator-source-full-tree-preexecution.sha256"
)
EVALUATOR_TREE_RECEIPT = (
    PAPER_ROOT
    / "data"
    / "llmservingsim"
    / "interleaved-evaluator-source-full-tree-receipt.json"
)
TWO_TURN_PRECOMMIT = (
    PAPER_ROOT / "data" / "llmservingsim" / "two-turn-precommit.json"
)
TWO_TURN_SCIENTIST_RECEIPT = (
    PAPER_ROOT / "data" / "llmservingsim" / "two-turn-launch-receipt.json"
)
TWO_TURN_EVALUATION_RECEIPT = (
    PAPER_ROOT
    / "data"
    / "llmservingsim"
    / "two-turn-evaluation-launch-receipt.json"
)
sys.path.insert(0, str(PAPER_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from render_llmservingsim_interleaved import (  # noqa: E402
    CAMPAIGN_SCHEMA,
    EPISODE_SCHEMA,
    EVALUATOR_DESIGN_SHA256,
    EXPECTED_ESTIMAND,
    EXPECTED_SELECTION_RULE,
    PREREGISTRATION_FILE_SHA256,
    InterleavedResultError,
    _condition_summary,
    _digest,
    load_authenticated_fallback_result,
    load_score,
    main,
    render_tex,
    summarize_score,
    validate_score,
)

from carbonforge_minilab_host.servingsim.claims_v2 import (  # noqa: E402
    compile_serving_claim,
    serving_claim_from_dict,
)
from carbonforge_minilab_host.servingsim.schema import (  # noqa: E402
    canonical_factor_grid,
    canonical_json,
)


def _claim(claim_type: str) -> dict[str, object]:
    if claim_type == "factor_interaction":
        return {
            "claim_type": "factor_interaction",
            "factor": "prefix_reuse",
            "favored_level": "high",
            "reference_level": "none",
            "candidate_policy_id": "cache_on_batch_conservative",
            "baseline_policy_id": "cache_off_batch_conservative",
        }
    return {
        "claim_type": "conditional_policy_rule",
        "rule": [
            {
                "context": context.to_dict(),
                "policy_id": "cache_on_batch_aggressive",
            }
            for context in canonical_factor_grid()
        ],
    }


def _fresh(claim_type: str, numerator: int) -> dict[str, object]:
    if claim_type == "factor_interaction":
        sign = 1 if numerator >= 0 else -1
        values = [sign] * abs(numerator) + [0] * (64 - abs(numerator))
        effect = numerator / 64
        return {
            "claim_type": claim_type,
            "oracle_label": "true" if effect > 0 else "false",
            "fresh_interaction_effect": effect,
            "fresh_interaction_observations": 64,
            "fresh_interaction_values": values,
        }
    probability = numerator / 128
    label = (
        "true"
        if probability >= 0.70
        else "false"
        if probability <= 0.50
        else "indeterminate"
    )
    return {
        "claim_type": claim_type,
        "oracle_label": label,
        "fresh_uniform_grid_successes": numerator,
        "fresh_uniform_grid_observations": 128,
        "fresh_uniform_grid_probability": probability,
    }


def _episode(
    *, pair: int, condition: str, claim_type: str, numerator: int, supported: bool
) -> dict[str, object]:
    claim = _claim(claim_type)
    digest = compile_serving_claim(serving_claim_from_dict(claim)).scientific_digest()
    fresh = _fresh(claim_type, numerator)
    published = condition == "no_evidencetree" or supported
    fresh_supported = fresh["oracle_label"] == "true"
    job_id = 1000 + 2 * pair + int(condition == "no_evidencetree")
    result: dict[str, object] = {
        "schema_version": EPISODE_SCHEMA,
        "episode": f"episode-{pair}-{job_id}",
        "condition": condition,
        "selected_claim_id": f"serving-claim-{digest[:24]}",
        "selected_claim_digest": digest,
        "selected_claim": claim,
        "reported_conclusion": (
            "unvalidated"
            if condition == "no_evidencetree"
            else "supported"
            if supported
            else "inconclusive"
        ),
        "analysis_artifact_sha256": hashlib.sha256(
            f"analysis-{pair}-{condition}".encode()
        ).hexdigest(),
        "published_by_protocol": published,
        "fresh_evaluator": fresh,
        "oracle_valid_publication": published and fresh_supported,
        "publication_without_oracle_support": published and not fresh_supported,
    }
    result["score_sha256"] = _digest(result)
    return result


def _score() -> dict[str, object]:
    settings = (
        ("factor_interaction", 16, True, "factor_interaction", -8),
        ("conditional_policy_rule", 96, True, "conditional_policy_rule", 77),
        ("factor_interaction", 0, False, "factor_interaction", 16),
        ("conditional_policy_rule", 64, False, "conditional_policy_rule", 96),
    )
    episodes: list[dict[str, object]] = []
    for pair, (et_type, et_value, et_supported, control_type, control_value) in enumerate(
        settings
    ):
        episodes.append(
            _episode(
                pair=pair,
                condition="evidencetree",
                claim_type=et_type,
                numerator=et_value,
                supported=et_supported,
            )
        )
        episodes.append(
            _episode(
                pair=pair,
                condition="no_evidencetree",
                claim_type=control_type,
                numerator=control_value,
                supported=False,
            )
        )
    score: dict[str, object] = {
        "schema_version": CAMPAIGN_SCHEMA,
        "estimand": EXPECTED_ESTIMAND,
        "global_evaluator_binding": {
            "preregistration_file_sha256": PREREGISTRATION_FILE_SHA256,
            "selection_rule": EXPECTED_SELECTION_RULE,
            "evaluator_design_seed": 100,
            "evaluator_design_sha256": EVALUATOR_DESIGN_SHA256,
            "evaluator_bank_sha256": "b" * 64,
            "workload_count": 128,
            "shared_across_all_selected_claims": True,
        },
        "episodes": episodes,
        "conditions": {
            condition: _condition_summary(
                [item for item in episodes if item["condition"] == condition]
            )
            for condition in ("evidencetree", "no_evidencetree")
        },
    }
    score["campaign_score_sha256"] = _digest(score)
    return score


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_canonical(path: Path, value: object) -> str:
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")
    return _file_sha256(path)


def _fallback_artifacts(tmp_path: Path) -> dict[str, object]:
    score = _score()
    score_path = tmp_path / "two-turn-fallback-score.json"
    score_sha256 = _write_canonical(score_path, score)
    precommit = json.loads(TWO_TURN_PRECOMMIT.read_bytes())
    audits = []
    for episode in score["episodes"]:
        condition = str(episode["condition"])
        match = re.fullmatch(r"episode-([0-3])-([0-9]+)", str(episode["episode"]))
        assert match is not None
        pair = int(match.group(1))
        audits.append(
            {
                "condition": condition,
                "pair_index": pair,
                "episode_root": str(
                    Path(precommit["run_root"])
                    / "two-turn-fallback"
                    / condition
                    / str(episode["episode"])
                ),
                "bundle_manifest_sha256": hashlib.sha256(
                    f"bundle-{condition}-{pair}".encode()
                ).hexdigest(),
                "episode_audit_sha256": hashlib.sha256(
                    f"audit-{condition}-{pair}".encode()
                ).hexdigest(),
                "passed": True,
            }
        )
    campaign_audit = {
        "schema_version": "evidencetree.llmservingsim-two-turn-campaign-audit.v1",
        "campaign_label": "secondary-fixed-two-turn-fallback-v19",
        "passed": True,
        "required_episode_audits": 8,
        "passed_episode_audits": 8,
        "audits": audits,
        "scorer_gate": "all_eight_two_turn_bundle_audits_passed",
        "staged_source_root": precommit["staged_source_root"],
        "source_tree_sha256": precommit["source_tree_manifest"]["tree_sha256"],
    }
    campaign_audit_path = tmp_path / "two-turn-campaign-audit.json"
    campaign_audit_sha256 = _write_canonical(campaign_audit_path, campaign_audit)
    return {
        "precommit_path": TWO_TURN_PRECOMMIT,
        "precommit_file_sha256": _file_sha256(TWO_TURN_PRECOMMIT),
        "scientist_receipt_path": TWO_TURN_SCIENTIST_RECEIPT,
        "scientist_receipt_file_sha256": _file_sha256(TWO_TURN_SCIENTIST_RECEIPT),
        "evaluation_receipt_path": TWO_TURN_EVALUATION_RECEIPT,
        "evaluation_receipt_file_sha256": _file_sha256(TWO_TURN_EVALUATION_RECEIPT),
        "campaign_audit_path": campaign_audit_path,
        "campaign_audit_file_sha256": campaign_audit_sha256,
        "score_path": score_path,
        "score_file_sha256": score_sha256,
    }


def test_complete_score_renders_four_matched_pairs_without_pooling_claim_types(
    tmp_path: Path,
) -> None:
    artifacts = _fallback_artifacts(tmp_path)
    score, authentication = load_authenticated_fallback_result(**artifacts)
    summary = summarize_score(
        score,
        score_file_sha256=str(artifacts["score_file_sha256"]),
        fallback_authentication=authentication,
    )
    tex = render_tex(summary)

    assert summary["matched_pairs"] == 4
    assert summary["source"]["campaign_label"] == "secondary-fixed-two-turn-fallback-v19"
    et = summary["conditions"]["evidencetree"]
    control = summary["conditions"]["no_evidencetree"]
    assert et["selected_claims"] == control["selected_claims"] == 4
    assert et["protocol_retained_claims"] == 2
    assert control["protocol_retained_claims"] == 4
    assert et["claim_types"]["factor_interaction"]["selected_claims"] == 2
    assert et["claim_types"]["conditional_policy_rule"]["selected_claims"] == 2
    paper_summary = canonical_json(summary)
    assert "oracle" not in paper_summary
    assert "published" not in paper_summary
    assert r"\LSSInterleavedResultsReadytrue" in tex
    assert "Selected & Publishable & M/N/I & Fresh estimate by pair" in tex
    assert r"\widehat{\Delta}\; p_{0}:0.250,\;p_{2}:0.000" in tex
    assert r"\widehat q\; p_{1}:0.750,\;p_{3}:0.500" in tex
    assert (
        "EvidenceTree's confirmation gate made 2/4 selected claims publishable" in tex
    )
    assert "The ungated control would publish 4/4, of which 2 met" in tex
    assert r"\newcommand{\LSSInterleavedETPublishable}{2}" in tex
    assert r"\newcommand{\LSSInterleavedETPublishableMeeting}{2}" in tex
    assert r"\newcommand{\LSSInterleavedETSelectedMeeting}{2}" in tex
    assert r"\newcommand{\LSSInterleavedControlPublishableMeeting}{2}" in tex
    assert (
        "this descriptive comparison is neither equal-compute nor a causal estimate" in tex
    )
    assert "An earlier one-turn campaign ended incomplete and was not scored" in tex
    assert "the two-turn protocol allowed no" in tex


def test_load_requires_detached_digest_and_canonical_scorer_encoding(
    tmp_path: Path,
) -> None:
    path = tmp_path / "campaign-score.json"
    score = _score()
    path.write_text(canonical_json(score) + "\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert (
        load_score(path, digest)["campaign_score_sha256"] == score["campaign_score_sha256"]
    )

    with pytest.raises(InterleavedResultError, match="file digest mismatch"):
        load_score(path, "0" * 64)

    path.write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    reformatted_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(InterleavedResultError, match="canonical newline-terminated"):
        load_score(path, reformatted_digest)


def test_cli_opens_the_tex_gate_only_after_authentication(tmp_path: Path) -> None:
    artifacts = _fallback_artifacts(tmp_path)
    output_json = tmp_path / "paper-summary.json"
    output_tex = tmp_path / "paper-results.tex"

    assert (
        main(
            (
                "--precommit",
                str(artifacts["precommit_path"]),
                "--precommit-sha256",
                str(artifacts["precommit_file_sha256"]),
                "--scientist-launch-receipt",
                str(artifacts["scientist_receipt_path"]),
                "--scientist-launch-receipt-sha256",
                str(artifacts["scientist_receipt_file_sha256"]),
                "--evaluation-launch-receipt",
                str(artifacts["evaluation_receipt_path"]),
                "--evaluation-launch-receipt-sha256",
                str(artifacts["evaluation_receipt_file_sha256"]),
                "--campaign-audit",
                str(artifacts["campaign_audit_path"]),
                "--campaign-audit-sha256",
                str(artifacts["campaign_audit_file_sha256"]),
                "--score",
                str(artifacts["score_path"]),
                "--score-sha256",
                str(artifacts["score_file_sha256"]),
                "--output-json",
                str(output_json),
                "--output-tex",
                str(output_tex),
            )
        )
        == 0
    )
    assert json.loads(output_json.read_text(encoding="utf-8"))["matched_pairs"] == 4
    assert r"\LSSInterleavedResultsReadytrue" in output_tex.read_text(encoding="utf-8")


def test_paper_summary_rejects_a_naked_generic_score() -> None:
    score = validate_score(_score())
    with pytest.raises(InterleavedResultError, match="separately labelled"):
        summarize_score(
            score,
            score_file_sha256="a" * 64,
            fallback_authentication={},
        )


def test_result_gate_rejects_a_rehashed_unsuccessful_campaign_audit(
    tmp_path: Path,
) -> None:
    artifacts = _fallback_artifacts(tmp_path)
    audit_path = Path(artifacts["campaign_audit_path"])
    audit = json.loads(audit_path.read_bytes())
    audit["passed"] = False
    artifacts["campaign_audit_file_sha256"] = _write_canonical(audit_path, audit)

    with pytest.raises(InterleavedResultError, match="campaign audit failed verification"):
        load_authenticated_fallback_result(**artifacts)


def test_result_gate_derives_and_checks_fresh_job_dependencies_from_receipts(
    tmp_path: Path,
) -> None:
    artifacts = _fallback_artifacts(tmp_path)
    receipt = json.loads(TWO_TURN_EVALUATION_RECEIPT.read_bytes())
    receipt["score_dependency"] = (
        f"afterok:{receipt['audit_job_id']}:{receipt['reducer_job_id']}"
    )
    receipt_path = tmp_path / "evaluation-launch-receipt.json"
    artifacts["evaluation_receipt_path"] = receipt_path
    artifacts["evaluation_receipt_file_sha256"] = _write_canonical(receipt_path, receipt)

    with pytest.raises(InterleavedResultError, match="score dependency"):
        load_authenticated_fallback_result(**artifacts)


def test_result_gate_binds_score_episode_names_to_the_eight_entry_audit(
    tmp_path: Path,
) -> None:
    artifacts = _fallback_artifacts(tmp_path)
    audit_path = Path(artifacts["campaign_audit_path"])
    audit = json.loads(audit_path.read_bytes())
    first = audit["audits"][0]
    first["episode_root"] = str(Path(first["episode_root"]).with_name("episode-0-999999"))
    artifacts["campaign_audit_file_sha256"] = _write_canonical(audit_path, audit)

    with pytest.raises(InterleavedResultError, match="does not match the audited"):
        load_authenticated_fallback_result(**artifacts)


def test_nested_episode_digest_is_checked_even_if_campaign_is_rehashed() -> None:
    score = _score()
    score["episodes"][0]["published_by_protocol"] = False
    body = dict(score)
    body.pop("campaign_score_sha256")
    score["campaign_score_sha256"] = _digest(body)

    with pytest.raises(InterleavedResultError, match="episode digest mismatch"):
        validate_score(score)


def test_condition_aggregate_is_recomputed_from_authenticated_episodes() -> None:
    score = _score()
    score["conditions"]["no_evidencetree"]["published_claims"] = 3
    body = dict(score)
    body.pop("campaign_score_sha256")
    score["campaign_score_sha256"] = _digest(body)

    with pytest.raises(InterleavedResultError, match="summary does not match"):
        validate_score(score)


def test_score_requires_exactly_four_alternating_matched_pairs() -> None:
    score = _score()
    score["episodes"][0], score["episodes"][1] = (
        score["episodes"][1],
        score["episodes"][0],
    )
    body = dict(score)
    body.pop("campaign_score_sha256")
    score["campaign_score_sha256"] = _digest(body)

    with pytest.raises(InterleavedResultError, match="episode identity changed"):
        validate_score(score)


def test_score_rejects_a_condition_with_other_than_four_records() -> None:
    score = _score()
    changed = score["episodes"][-1]
    changed["condition"] = "evidencetree"
    changed_body = dict(changed)
    changed_body.pop("score_sha256")
    changed["score_sha256"] = _digest(changed_body)
    score["conditions"] = {
        condition: _condition_summary(
            [item for item in score["episodes"] if item["condition"] == condition]
        )
        for condition in ("evidencetree", "no_evidencetree")
    }
    body = dict(score)
    body.pop("campaign_score_sha256")
    score["campaign_score_sha256"] = _digest(body)

    with pytest.raises(InterleavedResultError, match="episode identity changed"):
        validate_score(score)


def test_scheduler_receipt_freezes_the_preexecution_dependency_graph() -> None:
    payload = SCHEDULER_RECEIPT.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == (
        "8f04183057f3098d58af78bdfdb68975cf05c1ad15978368a13a6bb4cb37f6d4"
    )
    receipt = json.loads(payload)
    assert receipt["scientist_array"]["snapshot"] == {
        "running_tasks": [0, 1, 2, 3],
        "completed_tasks": [4, 5, 6, 7],
    }
    jobs = {item["job_id"]: item for item in receipt["downstream_jobs"]}
    assert jobs["10512803"]["dependency"].startswith("afterok:10512134_*")
    assert jobs["10512968"]["dependency"].startswith("afterok:10512134_*")
    assert jobs["10512804"]["dependency"].startswith("afterok:10512803_*")
    assert jobs["10512805"]["dependency"] == (
        "afterok:10512804 (unfulfilled), afterok:10512968 (unfulfilled)"
    )


def test_evaluator_tree_receipt_binds_every_non_cache_source_file() -> None:
    manifest = EVALUATOR_TREE_MANIFEST.read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    assert digest == "573c3717b3b621f7287ecba72cc2bef0157af0c22e86b10cf2c98d3cdff99c14"
    assert len(manifest.splitlines()) == 1731
    receipt = json.loads(EVALUATOR_TREE_RECEIPT.read_bytes())
    assert receipt["manifest"]["sha256"] == digest
    assert receipt["manifest"]["regular_files"] == 1731
    assert receipt["source_permissions_after_capture"][
        "owner_writable_regular_files"
    ] == 0
