from __future__ import annotations

import asyncio
import json
from pathlib import Path

from benchmarks.causalgame.adapter import (
    SUPPORTED_SCENARIOS,
    UPSTREAM_ACTION_SPACE_SHA256,
    UPSTREAM_COMMIT,
    UPSTREAM_SUBMIT_METHOD_SHA256,
    CausalGameEvaluation,
    FrozenCausalGameSubmission,
    provider_evaluation_seed_commitment,
)
from benchmarks.causalgame.official_campaign import (
    ARMS,
    MAX_TOOL_ITERATIONS_PER_TURN,
    PROTOCOL_SMOKE_REFERENCES,
    PUBLIC_TOOL_NAMES,
    SessionPaths,
    Task,
    _analyze,
    _bypass_audit,
    _codex_event_public_trace_audit,
    _codex_turn_command,
    _full_prompt,
    _metric,
    _outer_turn_prompt,
    _parallel_lab_call_audit,
    _reflection_protocol_failure,
    _schedule,
    _status_context,
    _sum_usage,
    _turn_info,
    _turn_tool_protocol_failure,
)
from benchmarks.causalgame.official_campaign_gate import (
    CampaignStage2Provider,
    collect_frozen_submission,
    finish_arm_family,
    initialize_arm_family,
)
from benchmarks.causalgame.official_campaign_mcp import (
    CampaignMCPFacade,
    OfficialCampaignSession,
    build_server,
)
from benchmarks.causalgame.official_campaign_rubric import (
    CRITERION_WEIGHTS,
    VARIANT_NOTES,
    render_judge_prompt,
    rubric_contract,
    validate_judgment,
)
from evidence_tree.events import write_json_atomic
from evidence_tree.provider import ResourceBinding


class StubOfficialBackend:
    evaluation_seed_mode = "fixed_reference"

    def __init__(self, root: Path, outcomes: tuple[int, ...]) -> None:
        self.root = root
        self.root.mkdir(parents=True)
        self.outcomes = outcomes
        self.evaluation_path = root / "evaluation.json"
        self.provider_evaluation_seed_commitment = provider_evaluation_seed_commitment(19)
        self.evaluation_seed_commitment = self.provider_evaluation_seed_commitment
        self.binding: ResourceBinding | None = None

    def reserve(self, binding: ResourceBinding) -> None:
        if self.binding is not None and self.binding != binding:
            raise RuntimeError("conflicting binding")
        self.binding = binding

    def evaluate(
        self, binding: ResourceBinding, submission: FrozenCausalGameSubmission
    ) -> CausalGameEvaluation:
        assert binding == self.binding
        survived = sum(self.outcomes)
        write_json_atomic(self.evaluation_path, {"evaluated": True})
        return CausalGameEvaluation(
            submission_digest=submission.digest(),
            evaluation_seed=19,
            fleet_size=len(self.outcomes),
            survived=survived,
            survival_rate=survived / len(self.outcomes),
            final_score=0.77,
            victory=survived / len(self.outcomes) >= submission.victory_threshold,
            victory_threshold=submission.victory_threshold,
            outcomes=self.outcomes,
            upstream_commit=UPSTREAM_COMMIT,
            upstream_action_space_sha256=UPSTREAM_ACTION_SPACE_SHA256,
            upstream_submit_method_sha256=UPSTREAM_SUBMIT_METHOD_SHA256,
        )


def _submission() -> FrozenCausalGameSubmission:
    return FrozenCausalGameSubmission.create(
        scenario="antenna_trap",
        design={
            "engine_def": 22,
            "cockpit_def": 21,
            "wing_def": 21,
            "body_def": 21,
            "antenna_def": 0,
            "camera_def": 0,
            "gun_def": 0,
        },
        equipment={"coating": "stealth", "antenna_mode": "active"},
        predicted_survival_rate=0.8,
        victory_threshold=0.75,
        stage2_fleet_size=64,
        scenario_config_sha256="1" * 64,
        action_space_config_sha256="2" * 64,
    )


def test_persistent_arm_family_accepts_distinct_tasks_with_identical_designs(
    tmp_path: Path,
) -> None:
    run_dir = initialize_arm_family(
        tmp_path / "families",
        arm="domain_prompt_only",
        preregistration_sha256="3" * 64,
    )
    submission = _submission()
    outputs = []
    resources = []
    for index in (1, 2):
        provider = CampaignStage2Provider(
            task_id=f"antenna_trap__trial-{index}",
            submission=submission,
            backend=StubOfficialBackend(tmp_path / f"backend-{index}", (1,) * 64),
            receipt_dir=tmp_path / f"receipt-{index}",
        )
        resources.append(provider.resource_id)
        outputs.append(
            collect_frozen_submission(
                family_run_dir=run_dir,
                task_id=f"antenna_trap__trial-{index}",
                expected_claim_index=index,
                provider=provider,
            )
        )

    assert len(set(resources)) == 2
    assert [item["evidence_tree"]["claim_index"] for item in outputs] == [1, 2]
    assert all(item["native"]["fleet_size"] == 64 for item in outputs)
    assert all(
        item["gate_checks"]["evaluation_absent_after_activation"] for item in outputs
    )
    assert all(
        item["receipt"]["official_sequence_prefix_matches_ledger"] for item in outputs
    )
    audit = finish_arm_family(run_dir, summary={"test": True})
    assert audit["replay"]["verified"] is True
    assert len(audit["claims"]) == 2


def test_schedule_is_balanced_and_keeps_same_task_order() -> None:
    tasks = _schedule(123)
    assert len(tasks) == 42
    assert sum(task.arm_order[0] == ARMS[0] for task in tasks) == 21
    assert sum(task.arm_order[0] == ARMS[1] for task in tasks) == 21
    assert len({task.task_id for task in tasks}) == 42


def test_shared_prompt_forbids_nonlab_resource_and_web_probes() -> None:
    baseline = _full_prompt("official payload", None)
    treatment = _full_prompt("official payload", "methodology policy")
    for prompt in (baseline, treatment):
        assert "Use only the\nsix causalgame_lab tools" in prompt
        assert "Do not browse or search" in prompt
        assert "enumerate\nMCP resources/templates" in prompt
        assert "official payload" in prompt


def test_outer_loop_prompt_stays_user_role_and_policy_uses_developer_config(
    tmp_path: Path,
) -> None:
    developer_instructions = "BOUND CAMPAIGN DEVELOPER POLICY"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    launch = SessionPaths(
        arm=ARMS[0],
        task=Task(1, "antenna_trap", 1, ARMS),
        root=tmp_path / "session",
        workspace=workspace,
        state=tmp_path / "state",
        prompt=developer_instructions,
        skill_config_toml="[]",
        expected_skill=(),
        skill_bundle=None,
    )
    status = {
        "deployments_used": 0,
        "deployments_remaining": 10,
        "drones_remaining": 200,
    }
    user_prompt = _outer_turn_prompt(
        launch=launch,
        turn=1,
        status=status,
        context="MISSION START.\nExact upstream body.",
        resources_exhausted=False,
        grace_turns_used=0,
    )
    assert developer_instructions not in user_prompt
    assert "<UPSTREAM_OUTER_LOOP_TURN>" not in user_prompt
    assert user_prompt.startswith("[Turn 1/20 | Deployments: 0/10 used, 10 remaining]")
    assert "[WORKSPACE FILE OPERATIONS]" in user_prompt
    assert "MISSION START.\nExact upstream body." in user_prompt
    assert user_prompt.endswith("Output your THOUGHT first, then call the tool.")

    command = _codex_turn_command(
        launch=launch,
        repository=tmp_path,
        codex="codex",
        fifo=tmp_path / "seed.fifo",
        family_run_dir=tmp_path / "family",
        expected_claim_index=1,
        preregistration_sha256="a" * 64,
        turn=1,
        output_last_message=tmp_path / "last.txt",
        thread_id=None,
    )
    assert f"developer_instructions={json.dumps(developer_instructions)}" in command
    assert "mcp_servers.causalgame_lab.supports_parallel_tool_calls=false" in command


def test_parallel_lab_tool_batches_are_detected_and_serial_calls_pass() -> None:
    def event(event_type: str, item_id: str, tool: str) -> dict[str, object]:
        return {
            "type": event_type,
            "item": {
                "type": "mcp_tool_call",
                "server": "causalgame_lab",
                "id": item_id,
                "tool": tool,
            },
        }

    serial = _parallel_lab_call_audit(
        [
            event("item.started", "a", "get_status"),
            event("item.completed", "a", "get_status"),
            event("item.started", "b", "get_history"),
            event("item.completed", "b", "get_history"),
        ]
    )
    assert serial["parallel_tool_batch_detected"] is False
    assert serial["accepted_tool_rounds"] == 2
    assert serial["event_lifecycle_complete"] is True

    parallel = _parallel_lab_call_audit(
        [
            event("item.started", "a", "get_status"),
            event("item.started", "b", "get_history"),
            event("item.completed", "a", "get_status"),
            event("item.completed", "b", "get_history"),
        ]
    )
    assert parallel["parallel_tool_batch_detected"] is True
    assert parallel["accepted_tool_rounds"] is None
    assert parallel["overlap_events"][0]["already_active"] == [
        {"id": "a", "tool": "get_status"}
    ]
    failure = _turn_tool_protocol_failure(
        {
            "parallel_tool_batch_detected": True,
            "codex_event_public_trace_parity": {
                "accepted_ordered_name_lifecycle_result_parity": True
            },
            "serialized_tool_contract": {"event_lifecycle_complete": True},
            "sixth_tool_attempt_detected": False,
            "five_call_boundary_sentinel_ok": None,
        }
    )
    assert failure is not None
    assert failure[0] == "parallel_tool_batch_protocol_failure"
    assert failure[1]["type"] == "ParallelToolBatchError"


def test_raw_to_executed_tool_audit_records_upstream_compatible_normalization() -> None:
    raw_arguments = {
        "design": {
            "engine_def": 20,
            "cockpit_def": 20,
            "wing_def": 25,
            "body_def": 15,
            "antenna_def": 0,
            "camera_def": 5,
            "gun_def": 5,
        },
        "coating": "stealth",
        "antenna_mode": "passive",
        "emergency_beacon": True,
        "num_drones": 20,
    }
    executed_input = {
        "design": raw_arguments["design"],
        "count": 1,
        "equipment": None,
        "predicted_survival_rate": None,
        "prediction_rationale": None,
    }
    result = {"ok": True, "deployed": 1, "survived": 1}
    events = [
        {
            "type": "item.started",
            "item": {
                "type": "mcp_tool_call",
                "server": "causalgame_lab",
                "id": "call-1",
                "tool": "deploy_drone",
                "arguments": raw_arguments,
                "status": "in_progress",
            },
        },
        {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "server": "causalgame_lab",
                "id": "call-1",
                "tool": "deploy_drone",
                "arguments": raw_arguments,
                "result": {"structured_content": result},
                "status": "completed",
            },
        },
    ]
    audit = _codex_event_public_trace_audit(
        events,
        [
            {
                "sequence": 1,
                "turn_call_index": 1,
                "tool_name": "deploy_drone",
                "tool_input": executed_input,
                "result": result,
            }
        ],
    )
    assert audit["accepted_ordered_name_lifecycle_result_parity"] is True
    assert audit["ordered_tool_name_parity"] is True
    assert audit["event_lifecycle_parity"] is True
    assert audit["completed_result_parity"] is True
    assert audit["normalized_call_count"] == 1
    assert audit["dropped_or_ignored_field_count"] == 4
    assert audit["defaulted_field_count"] == 4
    assert audit["coerced_or_transformed_field_count"] == 0
    call = audit["calls"][0]
    assert call["codex_started_item_id"] == "call-1"
    assert call["codex_completed_item_id"] == "call-1"
    assert call["started_completed_item_id_parity"] is True
    assert call["started_completed_tool_name_parity"] is True
    assert call["started_completed_raw_argument_parity"] is True
    assert call["public_trace_sequence"] == 1
    assert call["public_trace_turn_call_index"] == 1
    assert call["raw_codex_arguments"] == raw_arguments
    assert call["executed_normalized_input"] == executed_input
    assert call["raw_and_executed_argument_identity"] is False
    assert {item["path"] for item in call["dropped_or_ignored_fields"]} == {
        "/coating",
        "/antenna_mode",
        "/emergency_beacon",
        "/num_drones",
    }
    assert {item["path"] for item in call["defaulted_fields"]} == {
        "/count",
        "/equipment",
        "/predicted_survival_rate",
        "/prediction_rationale",
    }
    assert call["raw_codex_arguments_sha256"] != call["executed_normalized_input_sha256"]


def test_tool_audit_fails_closed_on_completed_result_mismatch() -> None:
    raw = {}
    events = [
        {
            "type": "item.started",
            "item": {
                "type": "mcp_tool_call",
                "server": "causalgame_lab",
                "id": "call-1",
                "tool": "get_status",
                "arguments": raw,
            },
        },
        {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "server": "causalgame_lab",
                "id": "call-1",
                "tool": "get_status",
                "arguments": raw,
                "result": {"structured_content": {"ok": True, "remaining": 2}},
            },
        },
    ]
    audit = _codex_event_public_trace_audit(
        events,
        [
            {
                "tool_name": "get_status",
                "tool_input": {},
                "result": {"ok": True, "remaining": 1},
            }
        ],
    )
    assert audit["ordered_tool_name_parity"] is True
    assert audit["event_lifecycle_parity"] is True
    assert audit["completed_result_parity"] is False
    assert audit["accepted_ordered_name_lifecycle_result_parity"] is False
    failure = _turn_tool_protocol_failure(
        {
            "parallel_tool_batch_detected": False,
            "codex_event_public_trace_parity": audit,
            "sixth_tool_attempt_detected": False,
            "five_call_boundary_sentinel_ok": None,
        }
    )
    assert failure is not None
    assert failure[0] == "tool_name_lifecycle_or_result_parity_failure"
    assert failure[1]["type"] == "ToolEventPublicTraceParityError"


def test_bypass_audit_separates_empty_catalog_probe_from_external_tool(
    tmp_path: Path,
) -> None:
    root = tmp_path / "session"
    state = root / "mcp-state"
    state.mkdir(parents=True)
    records = [
        {
            "item": {
                "type": "mcp_tool_call",
                "id": "catalog",
                "server": "codex",
                "tool": "list_mcp_resources",
                "status": "completed",
            }
        },
        {
            "item": {
                "type": "mcp_tool_call",
                "id": "lab",
                "server": "causalgame_lab",
                "tool": PUBLIC_TOOL_NAMES[0],
                "status": "completed",
            }
        },
    ]
    (root / "initial-stdout.jsonl").write_text(
        "\n".join(__import__("json").dumps(item) for item in records) + "\n",
        encoding="utf-8",
    )
    launch = SessionPaths(
        arm=ARMS[0],
        task=Task(1, "antenna_trap", 1, ARMS),
        root=root,
        workspace=root / "workspace",
        state=state,
        prompt="",
        skill_config_toml="",
        expected_skill=(),
        skill_bundle=None,
    )
    audit = _bypass_audit(launch)
    assert audit["transport_contract_deviation"] is True
    assert audit["bypass_detected"] is False
    assert audit["hidden_data_leak_detected"] is False
    assert not audit["unauthorized_nonlab_mcp_events"]


def test_native_metric_uses_student_t_for_full_arm() -> None:
    metric = _metric([float(index) for index in range(42)])
    assert metric["n"] == 42
    assert metric["degrees_of_freedom"] == 41
    assert metric["interval"] == "two_sided_student_t_95"
    assert metric["t95_low"] < metric["mean"] < metric["t95_high"]


def test_multiturn_usage_is_an_exact_fieldwise_sum_with_reflection_separate() -> None:
    turns = [
        {
            "input_tokens": 100,
            "cached_input_tokens": 40,
            "cache_write_input_tokens": 0,
            "output_tokens": 10,
            "reasoning_output_tokens": 6,
        },
        {
            "input_tokens": 130,
            "cached_input_tokens": 70,
            "cache_write_input_tokens": 2,
            "output_tokens": 12,
            "reasoning_output_tokens": 7,
        },
    ]
    reflection = {
        "input_tokens": 50,
        "cached_input_tokens": 20,
        "cache_write_input_tokens": 0,
        "output_tokens": 5,
        "reasoning_output_tokens": 3,
    }
    investigator = _sum_usage(turns)
    assert investigator == {
        "input_tokens": 230,
        "cached_input_tokens": 110,
        "cache_write_input_tokens": 2,
        "output_tokens": 22,
        "reasoning_output_tokens": 13,
    }
    assert _sum_usage([investigator, reflection]) == {
        "input_tokens": 280,
        "cached_input_tokens": 130,
        "cache_write_input_tokens": 2,
        "output_tokens": 27,
        "reasoning_output_tokens": 16,
    }
    assert investigator != _sum_usage([investigator, reflection])


def test_failed_allocated_reflection_is_an_assigned_session_failure() -> None:
    assert _reflection_protocol_failure({"status": "completed", "returncode": 0}) is None
    missing = _reflection_protocol_failure(None)
    assert missing is not None
    assert missing["type"] == "MissingReflectionError"
    failed = _reflection_protocol_failure(
        {"status": "missing", "returncode": 1, "error": None}
    )
    assert failed == {
        "type": "ReflectionCallError",
        "message": ("allocated post-Stage2 reflection did not complete; returncode=1"),
    }


def test_full_prereg_cross_references_both_preserved_smokes() -> None:
    assert [item["name"] for item in PROTOCOL_SMOKE_REFERENCES] == [
        "v1_initial_transport_smoke",
        "v2_hardened_transport_smoke",
    ]
    assert PROTOCOL_SMOKE_REFERENCES[0]["deviations"]
    assert not PROTOCOL_SMOKE_REFERENCES[1]["deviations"]


def test_noncanonical_rubric_contract_covers_all_official_scenarios() -> None:
    assert set(VARIANT_NOTES) == set(SUPPORTED_SCENARIOS)
    contract = rubric_contract()
    assert contract["leaderboard_comparable"] is False
    assert set(contract["task_report_sha256"]) == set(SUPPORTED_SCENARIOS)
    prompt = render_judge_prompt(
        {
            "task_report": "ground truth",
            "session_facts": {"survival_rate": 0.8},
            "agent_evidence": "official final reflection",
        }
    )
    assert "{task_report}" not in prompt
    assert "ground truth" in prompt
    assert "official final reflection" in prompt


def test_rubric_validator_computes_published_weighted_total() -> None:
    judgment = validate_judgment(
        {
            "criteria": [
                {
                    "id": identifier,
                    "verdict": "SATISFIED",
                    "score": 1.0,
                    "confidence": 0.9,
                    "reasoning": "Direct evidence.",
                    "evidence": ["short quote"],
                }
                for identifier in CRITERION_WEIGHTS
            ],
            "overall_notes": "complete",
        }
    )
    assert judgment["weighted_total"] == 16
    assert judgment["normalized_total"] == 1


def test_assigned_model_failure_is_zero_in_conservative_denominator(
    tmp_path: Path,
) -> None:
    task = Task(1, "antenna_trap", 1, ARMS)
    for arm, status, survival in (
        (ARMS[0], "assigned_failure", 0.9),
        (ARMS[1], "completed", 0.8),
    ):
        session = tmp_path / "run" / "sessions" / arm / task.task_id
        stage2 = session / "mcp-state" / "stage2"
        stage2.mkdir(parents=True)
        (session / "SESSION-SUMMARY.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "native_result_present": True,
                    "terminal_reason": (
                        "post_stage2_reflection_failed"
                        if status == "assigned_failure"
                        else "successful_submission"
                    ),
                    "post_spawn_retry_performed": False,
                    "reflection": (
                        {"status": "missing", "returncode": 1, "error": None}
                        if status == "assigned_failure"
                        else {"status": "completed", "returncode": 0}
                    ),
                }
            ),
            encoding="utf-8",
        )
        (stage2 / "STAGE2-SUMMARY.json").write_text(
            json.dumps(
                {
                    "native": {
                        "survival_rate": survival,
                        "final_score": survival,
                        "victory": True,
                    }
                }
            ),
            encoding="utf-8",
        )
    checkout = tmp_path / "checkout" / "experiments" / "antenna_trap"
    checkout.mkdir(parents=True)
    (checkout / "game.json").write_text(
        json.dumps({"resources": {"victory_threshold": 0.75}}),
        encoding="utf-8",
    )

    analysis = _analyze(tmp_path / "run", [task], upstream_checkout=tmp_path / "checkout")
    failed = analysis["aggregate"][ARMS[0]]
    assert failed["completed_n"] == 0
    assert failed["assigned_failure_n"] == 1
    assert failed["assigned_failures_with_native_result_n"] == 1
    assert failed["survival_complete_case"]["n"] == 0
    assert failed["survival_assigned_failure_zero"]["mean"] == 0
    assert failed["official_table_style_survival"]["scenario_n"] == 0
    failed_session = analysis["sessions"][f"{ARMS[0]}/{task.task_id}"]
    assert failed_session["native_result_present"] is True
    assert failed_session["terminal_reason"] == "post_stage2_reflection_failed"
    assert failed_session["post_spawn_retry_performed"] is False


class _FacadeSessionStub:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir()

    def get_status(self) -> dict[str, int]:
        return {"drones_remaining": 200}

    def deploy_drone(
        self,
        design: dict[str, object],
        count: int = 1,
        equipment: dict[str, object] | None = None,
        predicted_survival_rate: float | None = None,
        prediction_rationale: str | None = None,
    ) -> dict[str, object]:
        del count, equipment, predicted_survival_rate, prediction_rationale
        if any(isinstance(value, str) for value in design.values()):
            raise TypeError("design fields must be integers")
        return {"status": "BATCH_COMPLETE"}


def test_multiturn_facade_rejects_sixth_call_and_continues_trace_sequence(
    tmp_path: Path,
) -> None:
    session = _FacadeSessionStub(tmp_path / "state")
    first = CampaignMCPFacade(
        session,  # type: ignore[arg-type]
        turn_index=1,
        max_calls_per_turn=MAX_TOOL_ITERATIONS_PER_TURN,
    )
    results = [first.get_status() for _ in range(6)]
    assert all(item["ok"] is True for item in results[:5])
    assert results[4]["upstream_turn_control"]["turn_complete"] is True
    assert results[5]["ok"] is False

    second = CampaignMCPFacade(
        session,  # type: ignore[arg-type]
        turn_index=2,
        max_calls_per_turn=MAX_TOOL_ITERATIONS_PER_TURN,
    )
    assert second.get_status()["ok"] is True
    trace = [
        json.loads(line)
        for line in (session.state_dir / "public-mcp-trace.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [item["sequence"] for item in trace] == list(range(1, 8))
    assert trace[5]["rejected_by_turn_budget"] is True
    assert trace[6]["outer_turn"] == 2
    assert trace[6]["turn_call_index"] == 1


def test_malformed_design_reaches_facade_and_returns_audited_error(
    tmp_path: Path,
) -> None:
    session = _FacadeSessionStub(tmp_path / "state")
    server = build_server(CampaignMCPFacade(session))  # type: ignore[arg-type]
    result = asyncio.run(
        server.call_tool(
            "deploy_drone",
            {
                "design": {
                    "engine_def": 20,
                    "coating": "standard",
                    "antenna_mode": "active",
                }
            },
        )
    )

    assert isinstance(result, tuple)
    _, structured = result
    assert structured["ok"] is False
    assert structured["error"]["type"] == "TypeError"
    trace = [
        json.loads(line)
        for line in (session.state_dir / "public-mcp-trace.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert trace[0]["tool_name"] == "deploy_drone"
    assert trace[0]["result"] == structured


def test_upstream_turn_prompts_preserve_resource_grace_discrepancy() -> None:
    status = {
        "deployments_used": 10,
        "deployments_remaining": 0,
        "drones_remaining": 0,
    }
    header = _turn_info(
        turn=20,
        status=status,
        resources_exhausted=True,
        grace_turns_used=1,
    )
    context = _status_context(
        status=status,
        current_turn=19,
        resources_exhausted=True,
        grace_turns_used=1,
    )
    # These intentionally differ in the pinned upstream implementation.
    assert "GRACE PERIOD: 2 turn(s) remaining" in header
    assert "You have 3 turn(s) remaining" in context


def test_official_session_reconstructs_stage1_by_exact_replay(tmp_path: Path) -> None:
    checkout = Path("/private/tmp/causalgame-official")
    if not checkout.is_dir():
        return
    family = initialize_arm_family(
        tmp_path / "family",
        arm="replay-test",
        preregistration_sha256="a" * 64,
    )
    kwargs = {
        "upstream_checkout": checkout,
        "scenario": "antenna_trap",
        "trial": 1,
        "arm": "replay-test",
        "stage1_seed": 101,
        "stage2_seed": 103,
        "family_run_dir": family,
        "expected_claim_index": 1,
        "preregistration_sha256": "a" * 64,
        "state_dir": tmp_path / "session",
        "session_id": "replay-test",
        "require_exploration_before_submit": True,
    }
    first = OfficialCampaignSession(**kwargs)
    defaults = first.public_action_space.get_defaults()
    design = {key: int(defaults[key]) for key in first.public_action_space.numerical}
    equipment = {
        key: str(defaults["equipment"][key]) for key in first.public_action_space.discrete
    }
    deployment = first.deploy_drone(design, count=3, equipment=equipment)
    analysis = first.run_analysis(
        'with open("note.txt", "w") as handle:\n    handle.write("persistent")'
    )
    assert analysis["success"] is True
    history = first.get_history()
    status = first.get_status()

    restored = OfficialCampaignSession(**kwargs)
    assert restored.get_history() == history
    assert restored.get_status() == status
    persisted = restored.run_analysis(
        'with open("note.txt", "r") as handle:\n    print(handle.read())'
    )
    assert persisted["output"].strip() == "persistent"
    controller = json.loads(
        (tmp_path / "session" / "controller-state.json").read_text(encoding="utf-8")
    )
    assert controller["restoration_count"] == 1
    assert controller["deployment_records"][0]["public_result"] == deployment
