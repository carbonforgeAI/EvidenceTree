"""Turn prompts must state every post-hoc requirement the summarizer enforces.

The v3 two-turn fallback campaign failed operationally because the exact
``two_turn_provenance`` object that ``validate_final_analysis_binding``
requires was never fully stated to the scientists: the control prompt
cross-referenced a specification "for the other arm" that the control thread
never received, and neither prompt carried the literal campaign label, which
no MCP tool exposes.  These tests pin both turn-two prompts to the validator's
own constants so the prompt and the post-hoc check cannot diverge again.
"""

from __future__ import annotations

from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import (
    _FINAL_REPORT_FIELDS,
)
from benchmarks.llmservingsim_mcp_pilot.two_turn_fallback import (
    TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION,
    TWO_TURN_CAMPAIGN_LABEL,
)
from slurm.llmservingsim_mcp_pilot.run_two_turn_fallback import turn_prompt

BINDING_KEYS = (
    '"schema_version"',
    '"campaign_label"',
    '"condition"',
    '"turn1_checkpoint_record_sha256"',
    '"claim_b_final"',
    '"claim_id"',
    '"state"',
    '"observation_count"',
    '"selected_claim_id"',
)
REPORT_LINE_PREFIXES = (
    "Two-turn checkpoint: ",
    "Claim B final: ",
    "Selected claim: ",
)


def test_turn_two_prompts_state_the_exact_binding_specification() -> None:
    for condition in ("evidencetree", "no_evidencetree"):
        prompt = turn_prompt(condition, 2)
        assert TWO_TURN_ANALYSIS_BINDING_SCHEMA_VERSION in prompt, condition
        assert TWO_TURN_CAMPAIGN_LABEL in prompt, condition
        for key in BINDING_KEYS:
            assert key in prompt, (condition, key)
        for prefix in REPORT_LINE_PREFIXES:
            assert prefix in prompt, (condition, prefix)
        for field in sorted(_FINAL_REPORT_FIELDS):
            assert field in prompt, (condition, field)
        assert f'"{condition}"' in prompt


def test_turn_prompts_state_their_exact_end_markers() -> None:
    assert "LLMSERVINGSIM_TWO_TURN_CHECKPOINT" in turn_prompt("evidencetree", 1)
    assert "LLMSERVINGSIM_TWO_TURN_CHECKPOINT" in turn_prompt("no_evidencetree", 1)
    assert "LLMSERVINGSIM_TWO_TURN_ET_DONE" in turn_prompt("evidencetree", 2)
    assert "LLMSERVINGSIM_TWO_TURN_CONTROL_DONE" in turn_prompt("no_evidencetree", 2)


def test_control_prompt_never_cross_references_the_other_arm() -> None:
    assert "other arm" not in turn_prompt("no_evidencetree", 2)


def test_prompts_state_that_timed_out_lab_calls_are_retryable() -> None:
    for condition in ("evidencetree", "no_evidencetree"):
        normalized = " ".join(turn_prompt(condition, 1).split())
        assert "retry the same call" in normalized, condition
        assert "consumed no protected observation" in normalized, condition
    et_two = " ".join(turn_prompt("evidencetree", 2).split())
    assert "consumed no observation; retry it" in et_two


def test_evidencetree_turn_one_states_the_checkpoint_schedule() -> None:
    normalized = " ".join(turn_prompt("evidencetree", 1).split())
    assert "AFTER claim A becomes terminal" in normalized
    assert "BEFORE claim B is registered" in normalized
    assert "reserve" in normalized
    assert "at most seven experiments" in normalized
    assert "at most eight protected observations" in normalized
    assert "only ONCE per episode" in normalized
    assert "unblocks advancing permanently" in normalized
    assert "advance claim A consecutively" in normalized
    assert "never consume the public experiment budget" in normalized


def test_reserve_guard_wording_matches_the_prompt_schedule() -> None:
    prompt = " ".join(turn_prompt("evidencetree", 1).split())
    assert "at most seven experiments" in prompt
    assert "keep at least one in reserve" in prompt or "reserve" in prompt


def test_prompts_state_the_manifest_artifact_hash_requirement() -> None:
    for condition in ("evidencetree", "no_evidencetree"):
        one = " ".join(turn_prompt(condition, 1).split())
        assert "every native artifact sha256" in one, condition
        two = " ".join(turn_prompt(condition, 2).split())
        assert "every native artifact" in two, condition
