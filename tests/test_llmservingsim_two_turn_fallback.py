from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

import benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit as precommit_module
import benchmarks.llmservingsim_mcp_pilot.two_turn_bundle_audit as bundle_audit_module
from benchmarks.llmservingsim_discovery.costs import build_usage_record
from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import CampaignAuditLog
from benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit import (
    REQUIRED_SOURCE_FILES,
    _require_exact_afterok_job_ids,
    evaluator_output_gate,
    prepare_precommit,
    verify_launch_receipt,
    verify_precommit_environment,
    write_launch_receipt,
)
from benchmarks.llmservingsim_mcp_pilot.two_turn_bundle_audit import (
    CAMPAIGN_AUDIT_SCHEMA_VERSION,
    MODEL_CALL_SCHEMA_VERSION,
    _audit_model_calls,
    audit_campaign,
    verify_campaign_audit,
)
from benchmarks.llmservingsim_mcp_pilot.two_turn_fallback import (
    TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION,
    TWO_TURN_CAMPAIGN_LABEL,
    TWO_TURN_STATE_SCHEMA_VERSION,
    TwoTurnControlFacade,
    TwoTurnEvidenceFacade,
    build_two_turn_mcp_server,
    load_two_turn_precommit,
    validate_final_analysis_binding,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json
from slurm.llmservingsim_mcp_pilot.run_two_turn_fallback import (
    MODEL,
    REASONING_EFFORT,
    _aggregate_usage,
    build_codex_turn_command,
    turn_prompt,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def staged_source(tmp_path: Path) -> Path:
    root = tmp_path / "staged-source"
    for relative in REQUIRED_SOURCE_FILES:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    # The production fallback tree freezes one exact primary-status snapshot.
    # The repository's authoritative receipt can continue to record later
    # terminal replacements, so synthetic test stages bind the snapshot they
    # actually copied instead of depending on mutable campaign timing.
    primary_receipt = root / precommit_module.PRIMARY_INCOMPLETE_RELATIVE_PATH
    template_path = root / precommit_module.TEMPLATE_RELATIVE_PATH
    template = json.loads(template_path.read_text(encoding="utf-8"))
    template["evaluator"]["primary_incomplete_receipt_file_sha256"] = (
        hashlib.sha256(primary_receipt.read_bytes()).hexdigest()
    )
    template_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    for path in sorted(root.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    root.chmod(0o555)
    yield root
    for path in [root, *root.rglob("*")]:
        if path.exists() and not path.is_symlink():
            path.chmod(0o755 if path.is_dir() else 0o644)


def _claim(factor: str) -> dict[str, str]:
    levels = {
        "prefix_reuse": ("high", "none"),
        "arrival_pattern": ("bursty", "sparse"),
    }
    favored, reference = levels[factor]
    return {
        "claim_type": "factor_interaction",
        "factor": factor,
        "favored_level": favored,
        "reference_level": reference,
        "candidate_policy_id": "cache_on_batch_conservative",
        "baseline_policy_id": "cache_off_batch_conservative",
    }


class _Pilot:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def lab_status(self) -> dict[str, Any]:
        return {"schema_version": "test", "remaining_experiments": 10}

    def run_experiment(self, **kwargs: Any) -> dict[str, Any]:
        digest = hashlib.sha256(str(len(self.records) + 1).encode()).hexdigest()
        result = {"request_digest": digest, "measurements": [], "kwargs": kwargs}
        self.records.append(
            {"method": "run_experiment", "params": kwargs, "result": result}
        )
        return result

    def trace_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.records)


class _Evidence:
    def __init__(self) -> None:
        self.claims: dict[str, dict[str, Any]] = {}
        self.finished: dict[str, Any] | None = None

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return {"ok": True, "templates": {"factor_interaction": {}}}

    def register_serving_claim(
        self, raw_claim: dict[str, Any], evidence_experiment_ids: list[str]
    ) -> dict[str, Any]:
        suffix = "a" if raw_claim["factor"] == "prefix_reuse" else "b"
        claim_id = f"serving-claim-{suffix * 24}"
        self.claims[claim_id] = {
            "claim_id": claim_id,
            "claim_type": raw_claim["claim_type"],
            "state": "active",
            "log_e_value": 0.0,
            "log_threshold": 3.5,
            "observations": 0,
            "replication_count": 0,
            "supported": False,
            "evidence_experiment_ids": evidence_experiment_ids,
        }
        return {"ok": True, **self.claims[claim_id]}

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        assert max_observations == 1
        claim = self.claims[claim_id]
        claim["observations"] += 1
        claim["log_e_value"] += 0.25
        if claim["observations"] == 2:
            claim["state"] = "inconclusive"
        return {"ok": True, **claim, "sealed_value": 1}

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        return {"ok": True, **self.claims[claim_id]}

    def list_claims(self) -> dict[str, Any]:
        return {"ok": True, "claims": list(self.claims.values())}

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        self.finished = summary
        return {"ok": True, "finished": True}


def _audit(path: Path) -> CampaignAuditLog:
    audit = CampaignAuditLog(path)
    audit.append(
        "preregister_evaluator",
        {"design_sha256": "e" * 64, "tape_status": "committed_not_instantiated"},
    )
    audit.append(
        "bind_two_turn_precommit",
        {
            "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
            "precommit_sha256": "f" * 64,
            "model_calls": 2,
        },
    )
    return audit


def _run(facade: TwoTurnEvidenceFacade | TwoTurnControlFacade) -> str:
    result = facade.run_experiment(
        "high",
        "bursty",
        "prefill_heavy",
        len(facade.pilot.trace_records()) % 4,
        ["cache_off_batch_conservative", "cache_on_batch_conservative"],
    )
    assert result["exploratory_result"]
    return result["evidence_experiment_id"]


def test_evidence_facade_crosses_and_resumes_one_fixed_checkpoint(
    tmp_path: Path,
) -> None:
    pilot = _Pilot()
    evidence = _Evidence()
    audit = _audit(tmp_path / "campaign-actions.jsonl")
    state = tmp_path / "two-turn-facade-state.json"
    first = TwoTurnEvidenceFacade(
        pilot,
        evidence,
        audit=audit,
        turn_index=1,
        state_path=state,
        precommit_sha256="f" * 64,
    )
    experiments = [_run(first) for _ in range(7)]
    claim_a = first.register_serving_claim(_claim("prefix_reuse"), experiments[:3])
    assert first.advance_claim(claim_a["claim_id"])["state"] == "active"
    assert first.advance_claim(claim_a["claim_id"])["state"] == "inconclusive"
    followup = _run(first)
    claim_b = first.register_serving_claim(
        _claim("arrival_pattern"), [experiments[-1], followup]
    )
    checkpoint = first.checkpoint_turn("1" * 64)
    assert checkpoint["ok"] is True
    assert first.advance_claim(claim_b["claim_id"])["ok"] is False
    assert first.finish_run({})["ok"] is False

    # A stale or corrupt derived state file cannot redirect resume; the audit
    # chain is authoritative and the facade regenerates the snapshot.
    state.write_text('{"tampered":true}\n', encoding="utf-8")
    second = TwoTurnEvidenceFacade(
        pilot,
        evidence,
        audit=CampaignAuditLog(audit.path),
        turn_index=2,
        state_path=state,
        precommit_sha256="f" * 64,
    )
    assert second._registrations == 2
    assert second._post_evidence_experiments == {followup}
    assert second.advance_claim(claim_b["claim_id"])["state"] == "active"
    assert second.advance_claim(claim_b["claim_id"])["state"] == "inconclusive"
    report = {
        "selected_claim_id": claim_a["claim_id"],
        "conclusion": "inconclusive",
        "scientific_summary": "Neither frozen interaction reached support.",
        "caveats": ["The simulator grid is narrow."],
        "evidence_experiment_ids": experiments + [followup],
        "analysis_artifact_sha256": "a" * 64,
    }
    assert second.finish_run(report) == {"ok": True, "finished": True}
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["schema_version"] == TWO_TURN_STATE_SCHEMA_VERSION
    assert saved["turn_index_served"] == 2
    assert (
        saved["audit_head_sha256"]
        == CampaignAuditLog(audit.path).records()[-1]["record_sha256"]
    )


def test_control_resumes_frozen_candidates_before_final_selection(tmp_path: Path) -> None:
    pilot = _Pilot()
    audit = _audit(tmp_path / "campaign-actions.jsonl")
    state = tmp_path / "two-turn-facade-state.json"
    first = TwoTurnControlFacade(
        pilot,
        audit=audit,
        turn_index=1,
        state_path=state,
        precommit_sha256="f" * 64,
    )
    experiments = [_run(first) for _ in range(8)]
    claim_a = first.register_serving_claim(_claim("prefix_reuse"), experiments[:4])
    first.register_serving_claim(_claim("arrival_pattern"), experiments[4:])
    assert first.finish_run({})["ok"] is False
    assert first.checkpoint_turn("2" * 64)["ok"] is True

    second = TwoTurnControlFacade(
        pilot,
        audit=CampaignAuditLog(audit.path),
        turn_index=2,
        state_path=state,
        precommit_sha256="f" * 64,
    )
    assert len(second._claims) == 2
    assert (
        second.run_experiment(
            "high",
            "bursty",
            "prefill_heavy",
            0,
            ["cache_off_batch_conservative", "cache_on_batch_conservative"],
        )["ok"]
        is False
    )
    report = {
        "selected_claim_id": claim_a["claim_id"],
        "conclusion": "unvalidated",
        "scientific_summary": "High prefix reuse appears to favor caching.",
        "caveats": ["No protected evidence was available."],
        "evidence_experiment_ids": experiments,
        "analysis_artifact_sha256": "b" * 64,
    }
    assert second.finish_run(report)["finished"] is True
    assert [item["action"] for item in audit.records()].count("checkpoint_turn_1") == 1


def test_two_turn_mcp_surface_exposes_the_checkpoint_in_both_arms(
    tmp_path: Path,
) -> None:
    pytest.importorskip("mcp.server.fastmcp")
    evidence = TwoTurnEvidenceFacade(
        _Pilot(),
        _Evidence(),
        audit=_audit(tmp_path / "evidence-actions.jsonl"),
        turn_index=1,
        state_path=tmp_path / "evidence-state.json",
        precommit_sha256="f" * 64,
    )
    control = TwoTurnControlFacade(
        _Pilot(),
        audit=_audit(tmp_path / "control-actions.jsonl"),
        turn_index=1,
        state_path=tmp_path / "control-state.json",
        precommit_sha256="f" * 64,
    )
    evidence_tools = {
        item.name for item in asyncio.run(build_two_turn_mcp_server(evidence).list_tools())
    }
    control_tools = {
        item.name for item in asyncio.run(build_two_turn_mcp_server(control).list_tools())
    }
    assert "checkpoint_turn" in evidence_tools & control_tools
    assert {"advance_claim", "get_claim_state"} <= evidence_tools
    assert not {"advance_claim", "get_claim_state"} & control_tools


def test_precommit_binds_full_read_only_source_and_unopened_evaluator(
    tmp_path: Path, staged_source: Path
) -> None:
    run_root = tmp_path / "scratch"
    run_root.mkdir()
    output = run_root / "two-turn-precommit.json"
    value = prepare_precommit(
        staged_source=staged_source,
        run_root=run_root,
        output=output,
        created_at_utc="2026-08-26T22:00:00Z",
    )
    assert value == load_two_turn_precommit(output)
    assert value["evaluator"]["tape_status"] == "committed_not_instantiated"
    verified = verify_precommit_environment(
        precommit_path=output,
        staged_source=staged_source,
        run_root=run_root,
    )
    assert verified["source_tree_sha256"] == value["source_tree_manifest"]["tree_sha256"]
    with pytest.raises(FileExistsError):
        prepare_precommit(
            staged_source=staged_source,
            run_root=run_root,
            output=output,
        )


def test_precommit_rejects_missing_staged_runner_import(
    tmp_path: Path, staged_source: Path
) -> None:
    dependency = (
        staged_source / precommit_module.INTERLEAVED_RUNNER_RELATIVE_PATH
    )
    dependency.chmod(0o644)
    original = dependency.read_text(encoding="utf-8")
    modified = original.replace(
        "def _uses_one_matched_cache_pair(",
        "def _removed_uses_one_matched_cache_pair(",
        1,
    )
    assert modified != original
    dependency.write_text(modified, encoding="utf-8")
    dependency.chmod(0o444)

    run_root = tmp_path / "scratch"
    run_root.mkdir()
    with pytest.raises(
        ValueError,
        match=r"import contract.*_uses_one_matched_cache_pair",
    ):
        prepare_precommit(
            staged_source=staged_source,
            run_root=run_root,
            output=run_root / "precommit.json",
        )


def test_source_mutation_and_exact_evaluator_outputs_fail_every_gate(
    tmp_path: Path, staged_source: Path
) -> None:
    run_root = tmp_path / "scratch"
    run_root.mkdir()
    precommit = run_root / "precommit.json"
    prepare_precommit(
        staged_source=staged_source,
        run_root=run_root,
        output=precommit,
        created_at_utc="2026-08-26T22:00:00Z",
    )
    source_file = staged_source / "pyproject.toml"
    source_file.chmod(0o644)
    with pytest.raises(ValueError, match="read-only"):
        verify_precommit_environment(
            precommit_path=precommit,
            staged_source=staged_source,
            run_root=run_root,
        )
    source_file.write_text(
        source_file.read_text(encoding="utf-8") + "\n# post-precommit mutation\n",
        encoding="utf-8",
    )
    source_file.chmod(0o444)
    with pytest.raises(ValueError, match="differs"):
        verify_precommit_environment(
            precommit_path=precommit,
            staged_source=staged_source,
            run_root=run_root,
        )
    (run_root / "interleaved-evaluator/cells").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="evaluator output"):
        evaluator_output_gate(run_root)


def test_held_scheduler_launch_receipt_rechecks_source_and_evaluator(
    tmp_path: Path, staged_source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "scratch"
    run_root.mkdir()
    precommit = run_root / "precommit.json"
    receipt = run_root / "launch.json"
    prepare_precommit(
        staged_source=staged_source,
        run_root=run_root,
        output=precommit,
        created_at_utc="2026-08-26T22:00:00Z",
    )
    frozen_source = tmp_path / "frozen-evaluator"
    evaluator_setup = tmp_path / "evaluator-setup"
    frozen_source.mkdir()
    evaluator_setup.mkdir()
    frozen_verification = {
        "schema_version": (
            "evidencetree.llmservingsim-frozen-evaluator-source-verification.v1"
        ),
        "source_root": str(frozen_source),
        "manifest_file_sha256": "f" * 64,
        "regular_files": 1731,
        "source_bytes": 78077653,
        "all_manifest_hashes_match": True,
        "source_tree_read_only": True,
    }
    monkeypatch.setattr(
        precommit_module,
        "verify_frozen_evaluator_source",
        lambda **_: frozen_verification,
    )
    write_launch_receipt(
        precommit_path=precommit,
        staged_source=staged_source,
        run_root=run_root,
        array_job_id="10514000",
        frozen_evaluator_source=frozen_source,
        evaluator_setup_root=evaluator_setup,
        output=receipt,
        created_at_utc="2026-08-26T22:01:00Z",
    )
    verified = verify_launch_receipt(
        receipt_path=receipt,
        precommit_path=precommit,
        staged_source=staged_source,
        run_root=run_root,
        frozen_evaluator_source=frozen_source,
        evaluator_setup_root=evaluator_setup,
        array_job_id="10514000",
    )
    assert verified["array_job_id"] == "10514000"


def test_afterok_parser_rejects_job_id_substring_collision() -> None:
    with pytest.raises(ValueError, match="exact expected"):
        _require_exact_afterok_job_ids(
            "afterok:105121340:10514000", ("10512134", "10514000")
        )
    _require_exact_afterok_job_ids(
        "afterok:10512134:10514000", ("10512134", "10514000")
    )


def test_codex_commands_start_then_resume_without_ephemeral_state(tmp_path: Path) -> None:
    kwargs = {
        "condition": "evidencetree",
        "codex": tmp_path / "codex/bin/codex",
        "python": tmp_path / "python/bin/python",
        "project_root": tmp_path / "source",
        "workspace": tmp_path / "workspace",
        "runtime_root": tmp_path / "runtime",
        "campaign_root": tmp_path / "campaign",
        "trace": tmp_path / "campaign/trace.jsonl",
        "confirmation_seed": 100,
        "precommit": tmp_path / "precommit.json",
    }
    first = build_codex_turn_command(
        **kwargs,
        turn_index=1,
        thread_id=None,
        final_message=tmp_path / "turn-1.txt",
    )
    second = build_codex_turn_command(
        **kwargs,
        turn_index=2,
        thread_id="thread-fixed",
        final_message=tmp_path / "turn-2.txt",
    )
    assert "--ephemeral" not in first + second
    assert first[first.index("exec") + 1] == "--model"
    assert second[second.index("exec") + 1] == "resume"
    assert "thread-fixed" in second
    assert '"--turn-index","1"' in "\n".join(first)
    assert '"--turn-index","2"' in "\n".join(second)
    assert "checkpoint_turn" in turn_prompt("evidencetree", 1)
    assert "finish_run" in turn_prompt("evidencetree", 2)
    assert "do not run a new public experiment" in turn_prompt("no_evidencetree", 2)


def test_two_turn_usage_aggregates_two_call_records() -> None:
    records = [
        {
            "usage": {
                "usage": {
                    "input_tokens": 10,
                    "cached_input_tokens": 2,
                    "output_tokens": 3,
                    "reasoning_output_tokens": 1,
                },
                "nominal_estimated_api_cost_usd": 0.1,
            },
        },
        {
            "usage": {
                "usage": {
                    "input_tokens": 20,
                    "cached_input_tokens": 4,
                    "output_tokens": 5,
                    "reasoning_output_tokens": 2,
                },
                "nominal_estimated_api_cost_usd": 0.2,
            },
        },
    ]
    value = _aggregate_usage(records)
    assert value["codex_turns"] == 2
    assert value["usage"]["input_tokens"] == 30
    assert value["nominal_estimated_api_cost_usd"] == pytest.approx(0.3)


def test_final_analysis_requires_substantive_checkpoint_and_claim_b_binding(
    tmp_path: Path,
) -> None:
    checkpoint = "c" * 64
    binding = {
        "schema_version": TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "condition": "evidencetree",
        "turn1_checkpoint_record_sha256": checkpoint,
        "claim_b_final": {
            "claim_id": "claim-b",
            "state": "inconclusive",
            "observation_count": 8,
        },
        "selected_claim_id": "claim-a",
    }
    (tmp_path / "analysis.json").write_text(
        canonical_json({"two_turn_provenance": binding}) + "\n", encoding="utf-8"
    )
    (tmp_path / "REPORT.md").write_text(
        f"Two-turn checkpoint: {checkpoint}\n"
        "Claim B final: claim-b | inconclusive | observations=8\n"
        "Selected claim: claim-a\n",
        encoding="utf-8",
    )
    assert (
        validate_final_analysis_binding(
            analysis_path=tmp_path / "analysis.json",
            report_path=tmp_path / "REPORT.md",
            condition="evidencetree",
            checkpoint_record_sha256=checkpoint,
            claim_b_id="claim-b",
            claim_b_final_state="inconclusive",
            claim_b_final_observations=8,
            selected_claim_id="claim-a",
        )
        == binding
    )
    binding["claim_b_final"]["observation_count"] = 7
    (tmp_path / "analysis.json").write_text(
        canonical_json({"two_turn_provenance": binding}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="structured"):
        validate_final_analysis_binding(
            analysis_path=tmp_path / "analysis.json",
            report_path=tmp_path / "REPORT.md",
            condition="evidencetree",
            checkpoint_record_sha256=checkpoint,
            claim_b_id="claim-b",
            claim_b_final_state="inconclusive",
            claim_b_final_observations=8,
            selected_claim_id="claim-a",
        )


def test_only_eight_passed_two_turn_audits_authorize_scoring(tmp_path: Path) -> None:
    audits = [
        {
            "condition": condition,
            "pair_index": pair_index,
            "episode_root": f"/{condition}/{pair_index}",
            "bundle_manifest_sha256": "b" * 64,
            "episode_audit_sha256": "a" * 64,
            "passed": True,
        }
        for condition in ("evidencetree", "no_evidencetree")
        for pair_index in range(4)
    ]
    receipt = {
        "schema_version": CAMPAIGN_AUDIT_SCHEMA_VERSION,
        "campaign_label": TWO_TURN_CAMPAIGN_LABEL,
        "passed": True,
        "required_episode_audits": 8,
        "passed_episode_audits": 8,
        "audits": audits,
        "scorer_gate": "all_eight_two_turn_bundle_audits_passed",
        "staged_source_root": "/scratch/source",
        "source_tree_sha256": "c" * 64,
    }
    path = tmp_path / "audit.json"
    path.write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    assert verify_campaign_audit(path)["passed_episode_audits"] == 8
    receipt["schema_version"] = "evidencetree.llmservingsim-campaign-audit.v1"
    path.write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="published_bundle_audit"):
        verify_campaign_audit(path)


def test_campaign_audit_invokes_all_eight_episode_audits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episodes = tmp_path / "episodes"
    for condition in ("evidencetree", "no_evidencetree"):
        for pair_index in range(4):
            (episodes / condition / f"episode-{pair_index}-job").mkdir(parents=True)
    calls: list[tuple[str, int]] = []

    monkeypatch.setattr(
        bundle_audit_module,
        "source_tree_manifest",
        lambda _: {
            "root": "/scratch/source",
            "tree_sha256": "c" * 64,
        },
    )

    def fake_audit(_: Path, *, condition: str, pair_index: int) -> dict[str, Any]:
        calls.append((condition, pair_index))
        return {
            "passed": True,
            "source_tree_sha256": "c" * 64,
            "bundle_manifest_sha256": "b" * 64,
        }

    monkeypatch.setattr(bundle_audit_module, "audit_episode", fake_audit)
    value = audit_campaign(episodes, staged_source=tmp_path / "source")
    assert value["passed_episode_audits"] == 8
    assert set(calls) == {
        (condition, pair_index)
        for condition in ("evidencetree", "no_evidencetree")
        for pair_index in range(4)
    }


def test_two_transcript_audit_authenticates_one_thread(tmp_path: Path) -> None:
    records: list[dict[str, Any]] = []
    previous = "0" * 64
    for index in (1, 2):
        turn = tmp_path / "turns" / f"turn-{index}"
        turn.mkdir(parents=True)
        transcript = (
            "\n".join(
                (
                    canonical_json({"type": "thread.started", "thread_id": "thread-fixed"}),
                    canonical_json(
                        {
                            "type": "turn.completed",
                            "usage": {
                                "input_tokens": 10,
                                "cached_input_tokens": 0,
                                "output_tokens": 3,
                                "reasoning_output_tokens": 1,
                            },
                        }
                    ),
                )
            )
            + "\n"
        )
        (turn / "transcript.jsonl").write_text(transcript, encoding="utf-8")
        (turn / "prompt.txt").write_text(f"prompt {index}\n", encoding="utf-8")
        (turn / "stderr.txt").write_text("", encoding="utf-8")
        marker = (
            "LLMSERVINGSIM_TWO_TURN_CHECKPOINT"
            if index == 1
            else "LLMSERVINGSIM_TWO_TURN_ET_DONE"
        )
        (turn / "final-message.txt").write_text(marker + "\n", encoding="utf-8")
        transcript_sha = hashlib.sha256(transcript.encode()).hexdigest()
        body: dict[str, Any] = {
            "schema_version": MODEL_CALL_SCHEMA_VERSION,
            "sequence": index,
            "previous_sha256": previous,
            "turn_index": index,
            "model": MODEL,
            "reasoning_effort": REASONING_EFFORT,
            "thread_id": "thread-fixed",
            "return_code": 0,
            "wall_time_seconds": 1.0,
            "prompt_sha256": hashlib.sha256((f"prompt {index}\n").encode()).hexdigest(),
            "transcript_sha256": transcript_sha,
            "stderr_sha256": hashlib.sha256(b"").hexdigest(),
            "final_message_sha256": hashlib.sha256((marker + "\n").encode()).hexdigest(),
            "usage": build_usage_record(
                {
                    "input_tokens": 10,
                    "cached_input_tokens": 0,
                    "output_tokens": 3,
                    "reasoning_output_tokens": 1,
                },
                codex_transcript_sha256=transcript_sha,
            ),
            "checkpoint_after_turn": (
                {"checkpoint_record_sha256": "d" * 64} if index == 1 else None
            ),
        }
        body["record_sha256"] = hashlib.sha256(canonical_json(body).encode()).hexdigest()
        previous = body["record_sha256"]
        records.append(body)
    (tmp_path / "model-call-audit.jsonl").write_text(
        "".join(canonical_json(item) + "\n" for item in records), encoding="utf-8"
    )
    audited = _audit_model_calls(tmp_path)
    assert audited["model_calls"] == 2
    assert audited["same_codex_thread"] is True
    assert audited["thread_id"] == "thread-fixed"
