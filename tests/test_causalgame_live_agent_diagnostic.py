from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from benchmarks.causalgame.adapter import (
    PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME,
    provider_evaluation_seed_commitment,
)
from benchmarks.causalgame.live_agent_diagnostic import (
    CAMPAIGN_STAGE2_SEED_COMMITMENT_SCHEME,
    DOMAIN_TASK,
    _code_manifest,
    _design_distance,
    _stage2_commitments,
    campaign_stage2_seed_commitment,
    run_live_agent_diagnostic,
)
from benchmarks.causalgame.stage1_mcp import (
    DESIGN_KEYS,
    MAX_DEPLOYMENTS,
    MAX_DRONES,
    PUBLIC_TOOL_NAMES,
    MatchedStage1Exploration,
    build_facade_from_environment,
)

PINNED_CHECKOUT = Path("/private/tmp/causalgame-official")
STANDARD_DESIGN = {
    "engine_def": 20,
    "cockpit_def": 20,
    "wing_def": 15,
    "body_def": 15,
    "antenna_def": 10,
    "camera_def": 5,
    "gun_def": 5,
}


@pytest.fixture
def pinned_checkout() -> Path:
    if not PINNED_CHECKOUT.is_dir():
        pytest.skip("pinned external CausalGame checkout is unavailable")
    return PINNED_CHECKOUT


def test_live_mode_os_samples_seeds_by_default() -> None:
    signature = inspect.signature(run_live_agent_diagnostic)
    assert signature.parameters["stage1_schedule_seed"].default is None
    assert signature.parameters["stage2_evaluation_seed"].default is None


def test_stage2_commitments_are_explicitly_domain_separated() -> None:
    seed = 1110106014419228635
    campaign = campaign_stage2_seed_commitment(seed)
    provider = provider_evaluation_seed_commitment(seed)
    assert (
        campaign
        == hashlib.sha256(
            f"{CAMPAIGN_STAGE2_SEED_COMMITMENT_SCHEME}:{seed}".encode()
        ).hexdigest()
    )
    assert (
        provider
        == hashlib.sha256(
            f"{PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME}:{seed}".encode()
        ).hexdigest()
    )
    assert campaign != provider
    assert _stage2_commitments(seed) == {
        "campaign_stage2_seed_commitment": campaign,
        "campaign_stage2_seed_commitment_scheme": (CAMPAIGN_STAGE2_SEED_COMMITMENT_SCHEME),
        "provider_evaluation_seed_commitment": provider,
        "provider_evaluation_seed_commitment_scheme": (
            PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME
        ),
    }


def test_completed_v2_experiment_source_snapshots_match_manifest() -> None:
    fixture_root = Path("benchmarks/causalgame/fixtures")
    manifest = json.loads((fixture_root / "manifest.json").read_text())
    assert set(manifest["files"]) == {
        "adapter_v1_4aa84e7e.py.txt",
        "live_agent_diagnostic_v1_956d6bdc.py.txt",
        "stage1_mcp_v1_cf25e059.py.txt",
    }
    for name, expected in manifest["files"].items():
        payload = (fixture_root / name).read_bytes()
        assert len(payload) == expected["bytes"]
        assert hashlib.sha256(payload).hexdigest() == expected["sha256"]


def test_domain_task_is_neutral_and_requires_only_public_freeze_surface() -> None:
    assert "$evidence-gated-investigation" not in DOMAIN_TASK
    assert "freeze_final_submission" in DOMAIN_TASK
    assert "submit_final_design" not in PUBLIC_TOOL_NAMES
    assert "submit" not in PUBLIC_TOOL_NAMES
    assert set(PUBLIC_TOOL_NAMES) == {
        "get_status",
        "get_history",
        "get_action_space",
        "deploy_drone",
        "freeze_final_submission",
    }


def test_design_distance_is_structural_not_keyword_based() -> None:
    changed = dict(STANDARD_DESIGN)
    changed["antenna_def"] = 0
    assert _design_distance(STANDARD_DESIGN, changed) == 1
    assert set(STANDARD_DESIGN) == set(DESIGN_KEYS)


def test_code_manifest_resolves_every_semantic_dependency() -> None:
    manifest = _code_manifest(Path.cwd())
    assert manifest["files"]
    assert len(manifest["semantic_python_tree_sha256"]) == 64


def test_controller_matched_tape_reproduces_public_history_and_deployments(
    tmp_path: Path, pinned_checkout: Path
) -> None:
    first = MatchedStage1Exploration(
        upstream_checkout=pinned_checkout,
        schedule_seed=731,
        state_dir=tmp_path / "first",
    )
    second = MatchedStage1Exploration(
        upstream_checkout=pinned_checkout,
        schedule_seed=731,
        state_dir=tmp_path / "second",
    )

    assert first.initial_history_digest == second.initial_history_digest
    assert first.get_history() == second.get_history()
    first_result = first.deploy_drone(
        STANDARD_DESIGN,
        4,
        prospective_prediction={
            "predicted_survival_rate": 0.5,
            "qualitative_outcome": "below_victory_threshold",
            "uncertainty_or_discriminator": "whether the default clears 0.75",
        },
    )
    second_result = second.deploy_drone(
        STANDARD_DESIGN,
        4,
        prospective_prediction={
            "predicted_survival_rate": 0.5,
            "qualitative_outcome": "below_victory_threshold",
            "uncertainty_or_discriminator": "whether the default clears 0.75",
        },
    )
    assert first_result == second_result
    assert first.get_history() == second.get_history()
    assert first_result["drones_remaining"] == MAX_DRONES - 4
    assert first_result["deployments_remaining"] == MAX_DEPLOYMENTS - 1


def test_action_space_marks_upstream_boolean_as_default_only(
    tmp_path: Path, pinned_checkout: Path
) -> None:
    exploration = MatchedStage1Exploration(
        upstream_checkout=pinned_checkout,
        schedule_seed=19,
        state_dir=tmp_path,
    )
    action_space = exploration.get_action_space()
    actionable = action_space["numerical_and_equipment_actions"]
    assert "boolean" not in actionable
    annotation = action_space["upstream_visible_but_not_settable_by_pinned_deploy_api"]
    assert "emergency_beacon" in annotation["boolean_defaults"]
    assert action_space["hidden_effects_exposed"] is False


def test_controller_state_persists_commitments_not_raw_schedule_seed(
    tmp_path: Path, pinned_checkout: Path
) -> None:
    seed = 987654321
    MatchedStage1Exploration(
        upstream_checkout=pinned_checkout,
        schedule_seed=seed,
        state_dir=tmp_path,
    )
    state_text = (tmp_path / "stage1-controller-state.json").read_text()
    state = json.loads(state_text)
    assert str(seed) not in state_text
    assert "schedule_seed_commitment" in state["tape"]
    assert state["tape"]["policy"].endswith("python_random_v1")


def test_seed_fifo_reads_one_line_without_waiting_for_writer_eof(
    tmp_path: Path, pinned_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo = tmp_path / "seed.fifo"
    os.mkfifo(fifo, 0o600)
    descriptor = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    try:
        os.write(descriptor, b"731\n")
        state_dir = tmp_path / "state"
        monkeypatch.setenv("CAUSALGAME_STAGE1_STATE_DIR", str(state_dir))
        monkeypatch.setenv("CAUSALGAME_UPSTREAM_CHECKOUT", str(pinned_checkout))
        monkeypatch.setenv("CAUSALGAME_STAGE1_SEED_FIFO", str(fifo))
        facade = build_facade_from_environment()
        assert facade.exploration.schedule_seed == 731
    finally:
        os.close(descriptor)


def test_real_stdio_mcp_handshake_and_status(tmp_path: Path, pinned_checkout: Path) -> None:
    fifo = tmp_path / "seed.fifo"
    os.mkfifo(fifo, 0o600)
    descriptor = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    os.write(descriptor, b"991\n")
    parameters = StdioServerParameters(
        command=str(Path(sys.executable).absolute()),
        args=["-m", "benchmarks.causalgame.stage1_mcp", "serve"],
        cwd=str(Path.cwd()),
        env={
            **os.environ,
            "CAUSALGAME_STAGE1_STATE_DIR": str(tmp_path / "state"),
            "CAUSALGAME_UPSTREAM_CHECKOUT": str(pinned_checkout),
            "CAUSALGAME_STAGE1_SEED_FIFO": str(fifo),
        },
    )

    async def exercise() -> tuple[list[str], object]:
        async with (
            stdio_client(parameters) as (reader, writer),
            ClientSession(reader, writer) as session,
        ):
            await session.initialize()
            tools = [item.name for item in (await session.list_tools()).tools]
            status = await session.call_tool("get_status", {})
            return tools, status

    try:
        tools, status = asyncio.run(exercise())
    finally:
        os.close(descriptor)
    assert tuple(tools) == PUBLIC_TOOL_NAMES
    structured = status.structuredContent
    assert structured["ok"] is True
    assert structured["drones_remaining"] == MAX_DRONES


def test_explicit_seed_fixture_requires_both_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must set both"):
        run_live_agent_diagnostic(
            tmp_path / "campaign",
            repository_root=Path.cwd(),
            upstream_checkout=PINNED_CHECKOUT,
            stage1_schedule_seed=1,
        )
