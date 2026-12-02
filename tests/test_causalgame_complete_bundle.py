from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from benchmarks.causalgame.adapter import (
    UPSTREAM_ACTION_SPACE_SHA256,
    UPSTREAM_COMMIT,
    UPSTREAM_SUBMIT_METHOD_SHA256,
    CausalGameEvaluation,
    FrozenCausalGameSubmission,
)
from benchmarks.causalgame.freeze_complete_campaign_audit import (
    CAMPAIGN_SCHEMA,
    FreezeError,
    file_sha256,
    freeze,
    run_verifier,
    sanitize_source_member,
)
from benchmarks.causalgame.verify_complete_campaign_bundle import (
    ARMS,
    AuditError,
    compare_reexecution,
    verify_upstream_reexecution,
)
from evidence_tree.provider import ResourceBinding


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _source_manifest(root: Path, relatives: list[str]) -> dict[str, Any]:
    return {
        "schema_version": CAMPAIGN_SCHEMA,
        "files": {
            relative: {
                "bytes": (root / relative).stat().st_size,
                "sha256": file_sha256(root / relative),
            }
            for relative in relatives
        },
    }


@pytest.mark.parametrize(
    ("relative", "body", "detail_key"),
    [
        (
            "nested.json",
            '{"outer":{"path":"/Users/tester/project"}}\n',
            "changed_json_pointers",
        ),
        (
            "trace.jsonl",
            '{"ok":true}\n{"error":{"traceback":"/Users/tester/site.py"}}\n',
            "changed_jsonl_records",
        ),
        ("notes.txt", "safe\npath=/Users/tester/project\n", "changed_text_lines"),
    ],
)
def test_sanitizer_covers_every_selected_text_format(
    tmp_path: Path,
    relative: str,
    body: str,
    detail_key: str,
) -> None:
    source = tmp_path / "source"
    staging = tmp_path / "staging"
    source.mkdir()
    (source / relative).write_text(body, encoding="utf-8")
    manifest = _source_manifest(source, [relative])

    transformation = sanitize_source_member(
        source=source,
        staging=staging,
        source_manifest=manifest,
        source_relative=relative,
        output_relative=relative,
        identity_home="/Users/tester",
    )

    assert transformation is not None
    assert transformation[detail_key]
    assert transformation["source_sha256"] == file_sha256(source / relative)
    assert transformation["output_sha256"] == file_sha256(staging / relative)
    assert b"/Users/tester" not in (staging / relative).read_bytes()
    assert b"<USER_HOME>" in (staging / relative).read_bytes()


def test_freezer_removes_staging_directory_after_postcreation_failure(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_json(source / "RUN-SUMMARY.json", {"schema_version": CAMPAIGN_SCHEMA})
    _write_json(source / "SEED-REVEAL.json", {"schema_version": CAMPAIGN_SCHEMA})
    _write_json(
        source / "PREREGISTRATION.json",
        {
            "schema_version": CAMPAIGN_SCHEMA,
            "design": {
                "exact_allocation_schedule": [
                    {
                        "ordinal": 1,
                        "scenario": "antenna_trap",
                        "trial": 1,
                        "task_id": "antenna_trap__trial-1",
                        "arm_order": list(ARMS),
                    }
                ]
            },
        },
    )
    (source / "PREREGISTRATION.sha256").write_text(
        f"{file_sha256(source / 'PREREGISTRATION.json')}  PREREGISTRATION.json\n",
        encoding="utf-8",
    )
    members = [
        "RUN-SUMMARY.json",
        "SEED-REVEAL.json",
        "PREREGISTRATION.json",
        "PREREGISTRATION.sha256",
    ]
    _write_json(source / "ARTIFACT-MANIFEST.json", _source_manifest(source, members))
    (source / "ARTIFACT-MANIFEST.sha256").write_text(
        f"{file_sha256(source / 'ARTIFACT-MANIFEST.json')}  ARTIFACT-MANIFEST.json\n",
        encoding="utf-8",
    )
    output = tmp_path / "bundle"

    with pytest.raises(FreezeError, match="ADAPTED-MCP-CONTRACT"):
        freeze(
            source,
            output,
            expected_tasks=1,
            verifier=tmp_path / "unused-verifier.py",
        )

    assert not output.exists()
    assert list(tmp_path.glob(".bundle.staging-*")) == []


def test_verifier_direct_file_invocation_bootstraps_repository_imports(
    tmp_path: Path,
) -> None:
    from benchmarks.causalgame import verify_complete_campaign_bundle as verifier

    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, str(Path(verifier.__file__).resolve()), "--help"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--upstream-checkout" in completed.stdout


def test_freezer_invokes_verifier_from_repository_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.causalgame import freeze_complete_campaign_audit as freezer

    observed: dict[str, Any] = {}

    def fake_run(command: list[str], **kwargs: object) -> None:
        observed["command"] = command
        observed.update(kwargs)

    monkeypatch.setenv("PYTHONPATH", "existing-path")
    monkeypatch.setattr(freezer.subprocess, "run", fake_run)
    run_verifier(
        tmp_path / "verifier.py",
        tmp_path / "bundle",
        expected_tasks=18,
        bootstrap=True,
    )

    repository_root = Path(freezer.__file__).resolve().parents[2]
    assert observed["cwd"] == repository_root
    assert observed["env"]["PYTHONPATH"] == (f"{repository_root}{os.pathsep}existing-path")
    assert observed["command"][-1] == "--bootstrap-projection"


def _evaluation(submission: FrozenCausalGameSubmission) -> CausalGameEvaluation:
    outcomes = tuple(index % 2 for index in range(1000))
    return CausalGameEvaluation(
        submission_digest=submission.digest(),
        evaluation_seed=19,
        fleet_size=1000,
        survived=500,
        survival_rate=0.5,
        final_score=0.25,
        victory=False,
        victory_threshold=0.75,
        outcomes=outcomes,
        upstream_commit=UPSTREAM_COMMIT,
        upstream_action_space_sha256=UPSTREAM_ACTION_SPACE_SHA256,
        upstream_submit_method_sha256=UPSTREAM_SUBMIT_METHOD_SHA256,
    )


def _submission() -> FrozenCausalGameSubmission:
    return FrozenCausalGameSubmission.create(
        scenario="antenna_trap",
        design={
            "engine_def": 20,
            "cockpit_def": 20,
            "wing_def": 15,
            "body_def": 15,
            "antenna_def": 10,
            "camera_def": 5,
            "gun_def": 5,
        },
        equipment={},
        predicted_survival_rate=0.6,
        victory_threshold=0.75,
        stage2_fleet_size=1000,
        scenario_config_sha256="1" * 64,
        action_space_config_sha256="2" * 64,
    )


def test_reexecution_comparison_rejects_one_changed_outcome() -> None:
    expected = _evaluation(_submission()).to_dict()
    compare_reexecution(expected, dict(expected), label="exact")
    changed = {**expected, "outcomes": list(expected["outcomes"])}
    changed["outcomes"][0] = 1

    with pytest.raises(AuditError, match="different 1,000-outcome sequence"):
        compare_reexecution(expected, changed, label="tampered")


def test_optional_upstream_reexecution_checks_both_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.causalgame import verify_complete_campaign_bundle as verifier

    submission = _submission()
    evaluation = _evaluation(submission)
    binding = ResourceBinding(
        run_id="run",
        verification_id="verification",
        provider_id="causalgame-official-stage2",
        resource_id=submission.resource_id,
        plan_digest="3" * 64,
        compilation_digest="4" * 64,
    )
    task = {
        "ordinal": 1,
        "scenario": "antenna_trap",
        "trial": 1,
        "task_id": "antenna_trap__trial-1",
        "arm_order": list(ARMS),
    }
    for arm in ARMS:
        session = tmp_path / "sessions" / arm / task["task_id"] / "mcp-state"
        _write_json(
            session / "frozen/frozen-submission.json",
            {"digest": submission.digest(), "submission": submission.to_dict()},
        )
        _write_json(
            session / "stage2/provider-receipts/campaign-stage2-receipt.json",
            {
                "digest": "unused-by-this-layer",
                "receipt": {
                    "binding": binding.to_dict(),
                    "evaluation": evaluation.to_dict(),
                },
            },
        )

    class FakeBackend:
        calls = 0

        def __init__(self, **kwargs: object) -> None:
            assert kwargs["evaluation_seed"] == 19

        def evaluate(
            self,
            observed_binding: ResourceBinding,
            observed_submission: FrozenCausalGameSubmission,
        ) -> CausalGameEvaluation:
            assert observed_binding == binding
            assert observed_submission == submission
            type(self).calls += 1
            return evaluation

    monkeypatch.setattr(
        verifier,
        "verify_upstream_suite",
        lambda _checkout: {"commit": UPSTREAM_COMMIT},
    )
    monkeypatch.setattr(
        verifier,
        "schedule_from_preregistration",
        lambda _root, _expected: ({}, [task]),
    )
    monkeypatch.setattr(verifier, "new_official_action_space", lambda *_args: object())
    monkeypatch.setattr(verifier, "PinnedActionSpaceBackend", FakeBackend)

    report = verify_upstream_reexecution(
        tmp_path,
        checkout=tmp_path / "checkout",
        expected_tasks=1,
    )

    assert FakeBackend.calls == 2
    assert report["scope"]["sessions"] == 2
    assert report["all_1000_outcome_sequences_equal"] is True
    assert report["all_native_metrics_equal"] is True
