from __future__ import annotations

import threading
from pathlib import Path

from benchmarks.llmservingsim_discovery_v2.evaluation import (
    ClaimEvaluation,
    adjudicate_claim_against_oracle,
    evaluate_publication_policies,
    exact_binomial_greater,
)
from benchmarks.llmservingsim_discovery_v2.oracle import (
    ORACLE_BANK_SCHEMA_VERSION,
    build_oracle_cell_record,
    oracle_workloads,
)
from benchmarks.llmservingsim_discovery_v2.protocol import digest_json
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ExecutionPlan,
    ExperimentOutput,
    PolicyRunOutput,
)
from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    LLMSERVINGSIM_COMMIT,
    LLMSERVINGSIM_TAG,
    PrefixReuse,
    PublicRunMeasurements,
    ServingPolicyId,
    canonical_factor_grid,
)
from tests.test_llmservingsim_design_v2 import _design


def _measurements(energy: float) -> PublicRunMeasurements:
    return PublicRunMeasurements(
        total_energy_j=energy * 64,
        simulated_makespan_s=8.0,
        attempted_requests=64,
        completed_requests=64,
        energy_per_completed_request_j=energy,
        p95_latency_ms=100.0,
        p95_ttft_ms=20.0,
        p95_tpot_ms=2.0,
        throughput_requests_per_s=8.0,
    )


class _StructuredOracleExecutor:
    simulator_fingerprint = "d" * 64

    def execute(
        self, plan: ExecutionPlan, cancel_requested: threading.Event
    ) -> ExperimentOutput:
        assert not cancel_requested.is_set()
        high = plan.workload.public_context.prefix_reuse is PrefixReuse.HIGH
        energies = {
            ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE: 100.0,
            ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE: 70.0 if high else 100.0,
            ServingPolicyId.CACHE_OFF_BATCH_AGGRESSIVE: 90.0 if high else 70.0,
            ServingPolicyId.CACHE_ON_BATCH_AGGRESSIVE: 75.0,
        }
        return ExperimentOutput(
            tuple(
                PolicyRunOutput(
                    policy,
                    _measurements(energies[policy]),
                    {
                        "llmservingsim_tag": LLMSERVINGSIM_TAG,
                        "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
                        "container_digest": ASTRASIM_CONTAINER_DIGEST,
                        "policy_id": policy.value,
                        "profile_sha256": {"model": "a" * 64},
                    },
                )
                for policy in ServingPolicyId
            )
        )


def _oracle_bank(design: dict[str, object]) -> dict[str, object]:
    executor = _StructuredOracleExecutor()
    cells = [
        build_oracle_cell_record(design=design, cell_index=index, executor=executor)
        for index in range(len(oracle_workloads(design)))
    ]
    bank: dict[str, object] = {
        "schema_version": ORACLE_BANK_SCHEMA_VERSION,
        "private_design_sha256": design["design_sha256"],
        "oracle_schedule_commitment": design["commitments"][
            "oracle_schedule_commitment"
        ],
        "cell_count": len(cells),
        "cells": cells,
    }
    bank["bank_sha256"] = digest_json(bank)
    return bank


def test_oracle_adjudicates_rule_and_interaction_claims(tmp_path: Path) -> None:
    _, _, design = _design(tmp_path)
    bank = _oracle_bank(design)
    rule = {
        "claim_type": "conditional_policy_rule",
        "rule": [
            {
                "context": context.to_dict(),
                "policy_id": (
                    ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE.value
                    if context.prefix_reuse is PrefixReuse.HIGH
                    else ServingPolicyId.CACHE_OFF_BATCH_AGGRESSIVE.value
                ),
            }
            for context in canonical_factor_grid()
        ],
    }
    rule_result = adjudicate_claim_against_oracle(
        rule, oracle_bank=bank, private_design=design
    )
    assert rule_result["oracle_label"] == "true"
    assert rule_result["oracle_target_probability"] == 1.0
    assert rule_result["rule_agreement"] == 1.0
    assert rule_result["rule_regret"] == 0.0

    interaction = {
        "claim_type": "factor_interaction",
        "factor": "prefix_reuse",
        "favored_level": "high",
        "reference_level": "none",
        "candidate_policy_id": (
            ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE.value
        ),
        "baseline_policy_id": (
            ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE.value
        ),
    }
    interaction_result = adjudicate_claim_against_oracle(
        interaction, oracle_bank=bank, private_design=design
    )
    assert interaction_result["oracle_label"] == "true"
    assert interaction_result["oracle_interaction_effect"] == 1.0
    assert interaction_result["oracle_interaction_observations"] == 32


def test_interaction_fixed_holdout_uses_a_sign_test_and_records_ties() -> None:
    assert exact_binomial_greater(0, 0) == 1.0
    claim = ClaimEvaluation(
        episode_id="episode-01",
        claim_id="claim-1",
        claim_sequence=1,
        claim_type="factor_interaction",
        oracle_label="true",
        fixed_tape_successes=8,
        fixed_tape_observations=8,
        fixed_tape_total=16,
        fixed_tape_ties=8,
        evidence_tree_state="inconclusive",
        evidence_tree_observations=4,
        interaction_direction_correct=True,
    )
    metrics = evaluate_publication_policies([claim])
    assert metrics["fixed_holdout_accounting"] == {
        "tape_observations": 16,
        "effective_non_tie_trials": 8,
        "interaction_ties": 8,
    }
    assert metrics["publication_policies"]["fixed_holdout_bonferroni"][
        "published"
    ] == 1
