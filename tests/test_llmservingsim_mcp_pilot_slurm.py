from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "slurm" / "llmservingsim_mcp_pilot"


def test_pilot_shell_scripts_are_syntax_valid_and_scratch_only() -> None:
    scripts = sorted(PILOT.glob("*.sh")) + sorted(PILOT.glob("*.sbatch"))
    assert {path.name for path in scripts} == {
        "audit_two_turn_fallback.sbatch",
        "interleaved_evaluator_cell.sbatch",
        "reduce_interleaved_evaluator.sbatch",
        "reduce_two_turn_fallback_evaluator.sbatch",
        "score_two_turn_fallback.sbatch",
        "submit_two_turn_fallback.sh",
        "submit_two_turn_fallback_evaluation.sh",
        "two_turn_fallback.sbatch",
    }
    for script in scripts:
        subprocess.run(("bash", "-n", str(script)), check=True)
        text = script.read_text(encoding="utf-8")
        assert 'require_persistent_run_root "$RUN_ROOT"' in text
        assert "$HOME" not in text
        assert "${HOME" not in text
        assert "/.cache" not in text


def test_two_turn_fallback_is_separate_bounded_and_unlaunched_by_default() -> None:
    job = (PILOT / "two_turn_fallback.sbatch").read_text(encoding="utf-8")
    submit = (PILOT / "submit_two_turn_fallback.sh").read_text(encoding="utf-8")
    runner = (PILOT / "run_two_turn_fallback.py").read_text(encoding="utf-8")
    assert "#SBATCH --array=0-7%8" in job
    assert "#SBATCH --time=18:00:00" in job
    assert 'ROOT="$EVIDENCETREE_TASK_TMPDIR/two-turn-fallback"' in job
    assert 'PUBLISH_ROOT="$RUN_ROOT/two-turn-fallback/$CONDITION/' in job
    assert 'stage_simulator_setup "$SETUP_ROOT" "$LOCAL_RUNTIME"' in job
    assert '--precommit "$PRECOMMIT"' in job
    assert '--launch-receipt "$LAUNCH_RECEIPT"' in job
    assert 'publish_tree "$TURNS_ROOT" "$PUBLISH_ROOT/turns"' in job
    assert 'publish_once "$ROOT/model-call-audit.jsonl"' in job
    assert '--array="0-7%${MAX_PARALLEL}"' in submit
    assert "sbatch --parsable --hold" in submit
    assert 'scontrol update JobId="$EVALUATOR_JOB_ID"' not in submit
    assert "10512803" not in submit
    assert 'scontrol release "$ARRAY_JOB_ID"' in submit
    assert "TWO_TURN_MODEL_CALLS" in runner
    assert "for turn_index in (1, 2):" in runner
    assert 'command.append("resume")' in runner
    assert '"model_calls": TWO_TURN_MODEL_CALLS' in runner
    assert "--ephemeral" not in runner


def test_two_turn_fallback_submits_fresh_evaluator_and_audits_before_scorer() -> None:
    audit = (PILOT / "audit_two_turn_fallback.sbatch").read_text(encoding="utf-8")
    score = (PILOT / "score_two_turn_fallback.sbatch").read_text(encoding="utf-8")
    submit = (PILOT / "submit_two_turn_fallback_evaluation.sh").read_text(encoding="utf-8")
    assert "two_turn_bundle_audit" in audit
    assert '--episodes-root "$EPISODES_ROOT"' in audit
    assert '--staged-source "$PROJECT_ROOT"' in audit
    assert "two_turn_bundle_audit" in score
    assert "published_bundle_audit schema" in score
    assert '--verify-campaign-audit "$FALLBACK_AUDIT"' in score
    assert "interleaved_oracle score-campaign" in score
    assert 'FALLBACK_DEPENDENCY="afterok:$FALLBACK_ARRAY_JOB_ID"' in submit
    assert 'REDUCER_DEPENDENCY="afterok:$EVALUATOR_JOB_ID"' in submit
    assert 'SCORE_DEPENDENCY="afterok:$REDUCER_JOB_ID:$AUDIT_JOB_ID"' in submit
    assert "10512804" not in submit
    assert "write-evaluation-launch-receipt" in submit
