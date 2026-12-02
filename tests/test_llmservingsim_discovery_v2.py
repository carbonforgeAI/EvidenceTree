from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from benchmarks.llmservingsim_discovery_v2.budget import (
    init_ledger,
    load_verified_ledger,
    reserve,
    settle,
    unlock_full,
)
from benchmarks.llmservingsim_discovery_v2.evaluation import (
    ClaimEvaluation,
    evaluate_publication_policies,
)
from benchmarks.llmservingsim_discovery_v2.protocol import (
    FULL_EPISODES,
    REFERENCE_SCHEMA_VERSION,
    EpisodeAudit,
    audit_episode_trace,
    build_operational_gate,
    build_preregistration,
    require_scratch_path,
    validate_historical_reference_manifest,
    validate_operational_gate,
    validate_preregistration,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _reference() -> dict[str, object]:
    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "dataset_sha256": _sha("reference-jsonl"),
        "media_type": "application/x-ndjson",
        "row_count": 32,
        "replicates_per_context_policy": 1,
        "factor_levels": {
            "prefix_reuse": ["none", "high"],
            "arrival_pattern": ["sparse", "bursty"],
            "request_mix": ["prefill_heavy", "decode_heavy"],
        },
        "policy_ids": [
            "cache_off_batch_conservative",
            "cache_on_batch_conservative",
            "cache_off_batch_aggressive",
            "cache_on_batch_aggressive",
        ],
        "simulator": {
            "source_commit": "llmservingsim-pinned-commit",
            "container_sha256": _sha("container"),
            "config_sha256": _sha("config"),
            "workload_generator_sha256": _sha("workload"),
            "metric_schema_version": "servingsim.metrics.v1",
        },
    }


def _preregistration(
    size: int = 4, gate: dict[str, object] | None = None
) -> dict[str, object]:
    return build_preregistration(
        campaign_size=size,
        schedule_seed="public-schedule-v2",
        historical_reference_manifest=_reference(),
        target_mixture_commitment=_sha("target-mixture"),
        confirmation_schedule_commitment=_sha("confirmation-schedule"),
        oracle_schedule_commitment=_sha("oracle-schedule"),
        lab_commitment=_sha("one-lab"),
        smoke_gate=gate,
    )


def _passing_trace() -> list[dict[str, object]]:
    return [
        {
            "type": "experiment_started",
            "experiment_id": "experiment-a",
            "dependency_experiment_ids": [],
        },
        {
            "type": "experiment_result",
            "experiment_id": "experiment-a",
            "policy_run_units": 4,
            "source": "executed",
        },
        {
            "type": "claim_registered",
            "claim_id": "claim-a",
            "evidence_experiment_ids": ["experiment-a"],
        },
        {
            "type": "evidence_feedback",
            "claim_id": "claim-a",
            "state": "inconclusive",
        },
        {
            "type": "experiment_started",
            "experiment_id": "experiment-b",
            "dependency_experiment_ids": ["experiment-a"],
        },
        {
            "type": "experiment_result",
            "experiment_id": "experiment-b",
            "policy_run_units": 2,
            "source": "cache",
        },
    ]


def test_reference_manifest_and_preregistration_freeze_one_lab() -> None:
    reference = validate_historical_reference_manifest(_reference())
    assert reference["row_count"] == 8 * 4

    smoke = _preregistration()
    assert smoke["stage"] == "smoke"
    assert smoke["episode_budget"] == {
        "accepted_experiment_requests": 8,
        "policy_run_units": 16,
        "immutable_claims": 4,
        "cache_hits_consume_policy_run_units": True,
        "model_cost_cap_usd": 2.0,
        "wall_time_cap_seconds": 7200,
    }
    assert smoke["lab"]["target_mixture_commitment"] == _sha("target-mixture")
    assert validate_preregistration(smoke) == smoke

def test_reference_manifest_rejects_partial_factorial_archive() -> None:
    reference = _reference()
    reference["row_count"] = 31
    with pytest.raises(ValueError, match="8 contexts x 4 policies"):
        validate_historical_reference_manifest(reference)


def test_episode_audit_requires_observed_adaptive_order_and_charges_cache_hits() -> None:
    audit = audit_episode_trace(
        episode_id="episode-01",
        events=_passing_trace(),
        finalized=True,
        isolation_passed=True,
        model_cost_usd=0.75,
        wall_time_seconds=600,
    )
    assert audit.continuous_loop_observed
    assert audit.experiments_used == 2
    assert audit.policy_runs_used == 6
    assert audit.live_executions == 1
    assert audit.cache_hits == 1
    assert audit.budget_respected

    reordered = _passing_trace()
    reordered[3], reordered[4] = reordered[4], reordered[3]
    failed = audit_episode_trace(
        episode_id="episode-01",
        events=reordered,
        finalized=True,
        isolation_passed=True,
        model_cost_usd=0.75,
        wall_time_seconds=600,
    )
    assert not failed.continuous_loop_observed


def test_episode_audit_rejects_budget_overrun() -> None:
    events: list[dict[str, object]] = []
    for index in range(9):
        identifier = f"experiment-{index}"
        events.extend(
            [
                {
                    "type": "experiment_started",
                    "experiment_id": identifier,
                    "dependency_experiment_ids": [],
                },
                {
                    "type": "experiment_result",
                    "experiment_id": identifier,
                    "policy_run_units": 2,
                    "source": "cache",
                },
            ]
        )
    audit = audit_episode_trace(
        episode_id="episode-01",
        events=events,
        finalized=True,
        isolation_passed=True,
        model_cost_usd=0.75,
        wall_time_seconds=600,
    )
    assert not audit.budget_respected
    assert "episode exceeded a preregistered budget" in audit.errors


def test_operational_gate_ignores_scientific_outcomes() -> None:
    preregistration = _preregistration()
    audits = []
    for episode_id in preregistration["activation_order"]:
        audits.append(
            audit_episode_trace(
                episode_id=episode_id,
                events=_passing_trace(),
                finalized=episode_id != preregistration["activation_order"][-1],
                isolation_passed=True,
                model_cost_usd=0.75,
                wall_time_seconds=600,
            )
        )
    gate = build_operational_gate(preregistration, audits)
    assert gate["passed"]
    assert gate["scientific_outcomes_examined"] is False
    assert set(gate["checks"]) == {
        "at_least_three_of_four_finalized",
        "finalized_episodes_pass_isolation",
        "finalized_episodes_respect_budgets",
        "continuous_loop_observed",
        "at_least_one_uncached_execution",
    }
    full = _preregistration(FULL_EPISODES, gate)
    assert full["stage"] == "full"
    assert len(full["activation_order"]) == 12
    assert full["smoke_gate_sha256"] == gate["gate_sha256"]

    tampered = dict(gate)
    tampered["scientific_outcomes_examined"] = True
    with pytest.raises(ValueError, match="Scientific outcomes|scientific outcomes"):
        validate_operational_gate(tampered)
    with pytest.raises(ValueError, match="retain the smoke laboratory"):
        build_preregistration(
            campaign_size=FULL_EPISODES,
            schedule_seed="public-schedule-v2",
            historical_reference_manifest=_reference(),
            target_mixture_commitment=_sha("different-target-mixture"),
            confirmation_schedule_commitment=_sha("confirmation-schedule"),
            oracle_schedule_commitment=_sha("oracle-schedule"),
            lab_commitment=_sha("one-lab"),
            smoke_gate=gate,
        )


def test_scratch_path_rejects_home_and_accepts_slurm_child(tmp_path: Path) -> None:
    scratch = tmp_path / "slurm"
    target = scratch / "episode-01"
    assert require_scratch_path(target, environment={"SLURM_TMPDIR": str(scratch)}) == (
        target.resolve()
    )
    with pytest.raises(ValueError, match="approved scratch root"):
        require_scratch_path(
            tmp_path / "home-artifact",
            environment={"SLURM_TMPDIR": str(scratch)},
        )
    with pytest.raises(RuntimeError, match="SLURM_TMPDIR or RUN_ROOT"):
        require_scratch_path(target, environment={})


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the campaign's local-test run root is /private/tmp, a macOS path",
)
def test_scratch_path_accepts_explicit_run_root_and_rejects_unsafe_roots(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "campaign"
    target = run_root / "episode-01"
    environment = {
        "RUN_ROOT": str(run_root),
        "EVIDENCETREE_ALLOW_LOCAL_TEST_RUN_ROOT": "1",
    }
    assert require_scratch_path(target, environment=environment) == target.resolve()

    with pytest.raises(ValueError, match="account home"):
        require_scratch_path(
            Path.home() / "episode-01",
            environment={"SLURM_TMPDIR": str(Path.home())},
        )
    with pytest.raises(ValueError, match="source repository"):
        require_scratch_path(
            Path(__file__).resolve().parents[1] / "runtime",
            environment={"SLURM_TMPDIR": str(Path(__file__).resolve().parents[1])},
        )
    with pytest.raises(ValueError, match="specific scratch subdirectory"):
        require_scratch_path(
            Path("/private/tmp"),
            environment={"SLURM_TMPDIR": "/private/tmp"},
        )
    with pytest.raises(ValueError, match="RUN_ROOT"):
        require_scratch_path(
            tmp_path / "episode-02",
            environment={"RUN_ROOT": str(tmp_path)},
        )


def test_episode_runtime_and_model_caps_are_part_of_the_budget() -> None:
    audit = audit_episode_trace(
        episode_id="episode-01",
        events=_passing_trace(),
        finalized=True,
        isolation_passed=True,
        model_cost_usd=2.01,
        wall_time_seconds=7201,
    )
    assert not audit.budget_respected


def test_matched_publication_policies_use_one_claim_stream() -> None:
    claims = [
        ClaimEvaluation(
            episode_id="episode-01",
            claim_id="interaction-1",
            claim_sequence=1,
            claim_type="factor_interaction",
            oracle_label="true",
            fixed_tape_successes=15,
            fixed_tape_observations=16,
            evidence_tree_state="supported",
            evidence_tree_observations=8,
            interaction_direction_correct=True,
        ),
        ClaimEvaluation(
            episode_id="episode-01",
            claim_id="rule-1",
            claim_sequence=2,
            claim_type="conditional_policy_rule",
            oracle_label="false",
            fixed_tape_successes=8,
            fixed_tape_observations=16,
            evidence_tree_state="inconclusive",
            evidence_tree_observations=16,
            rule_agreement=0.75,
            rule_regret=0.08,
        ),
        ClaimEvaluation(
            episode_id="episode-02",
            claim_id="rule-2",
            claim_sequence=1,
            claim_type="conditional_policy_rule",
            oracle_label="indeterminate",
            fixed_tape_successes=8,
            fixed_tape_observations=16,
            evidence_tree_state="inconclusive",
            evidence_tree_observations=16,
            rule_agreement=0.5,
            rule_regret=0.2,
        ),
    ]
    metrics = evaluate_publication_policies(claims)
    assert metrics["registered_claims"] == {
        "total": 3,
        "true": 1,
        "false": 1,
        "indeterminate": 1,
    }
    assert metrics["publication_policies"]["naive"]["published"] == 3
    assert metrics["publication_policies"]["fixed_holdout_bonferroni"]["published"] == 1
    assert metrics["publication_policies"]["evidence_tree"]["published"] == 1
    assert metrics["publication_policies"]["evidence_tree"][
        "confirmation_observations"
    ] == 40
    assert metrics["oracle_scientific_metrics"]["interaction_direction_accuracy"] == 1.0
    assert (
        metrics["oracle_scientific_metrics"]["mean_eight_context_rule_agreement"]
        == 0.625
    )


def test_operational_gate_accepts_only_typed_audits() -> None:
    preregistration = _preregistration()
    bogus = [
        EpisodeAudit(
            episode_id=episode_id,
            finalized=True,
            isolation_passed=True,
            experiments_used=1,
            policy_runs_used=1,
            claims_registered=1,
            live_executions=1,
            cache_hits=0,
            model_cost_usd=0.75,
            wall_time_seconds=600,
            continuous_loop_observed=True,
            budget_respected=True,
        )
        for episode_id in preregistration["activation_order"]
    ]
    assert build_operational_gate(preregistration, bogus)["passed"]


def test_v2_authorization_ledger_caps_four_plus_twelve_calls(tmp_path: Path) -> None:
    ledger = tmp_path / "authorization-ledger-v2.json"
    initialized = init_ledger(ledger)
    assert initialized["stages"]["smoke"]["limit_usd"] == "8"
    assert initialized["stages"]["full"]["limit_usd"] == "24"
    for index in range(1, 5):
        episode_id = f"episode-{index:02d}"
        reserve(ledger, "smoke", episode_id, "2")
        settle(ledger, "smoke", episode_id)
    with pytest.raises(RuntimeError, match="budget is exhausted"):
        reserve(ledger, "smoke", "episode-extra", "2")
    with pytest.raises(RuntimeError, match="still locked"):
        reserve(ledger, "full", "episode-05", "2")

    smoke = _preregistration()
    audits = [
        audit_episode_trace(
            episode_id=episode_id,
            events=_passing_trace(),
            finalized=True,
            isolation_passed=True,
            model_cost_usd=1.0,
            wall_time_seconds=600,
        )
        for episode_id in smoke["activation_order"]
    ]
    gate = build_operational_gate(smoke, audits)
    gate_path = tmp_path / "smoke-gate.json"
    gate_path.write_text(
        json.dumps(gate, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    unlocked = unlock_full(ledger, gate_path)
    assert unlocked["stages"]["full"]["locked"] is False
    for index in range(5, 17):
        reserve(ledger, "full", f"episode-{index:02d}", "2")
    assert load_verified_ledger(ledger)["stages"]["full"]["authorized_usd"] == "24"
