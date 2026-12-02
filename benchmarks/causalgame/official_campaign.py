"""Preregister and run the adapted-MCP multi-turn 14x3x2 CausalGame campaign.

The benchmark-primary outcomes are produced by the pinned upstream simulator
and scorer.  The transport is an EvidenceTree-adapted MCP implementation of
the official Agentic task, not the upstream runner itself.  EvidenceTree gate,
receipt, replay, and online e-LOND outputs are reported in a separate panel.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import os
import random
import secrets
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from benchmarks.causalgame.adapter import (
    PROVIDER_ID,
    RNG_POLICY,
    SUPPORTED_SCENARIOS,
    PinnedActionSpaceBackend,
)
from benchmarks.causalgame.live_agent_diagnostic import (
    DISABLED_CODEX_FEATURES,
    FORBIDDEN_ITEM_TYPES,
    INVESTIGATION_SKILL_DIRECTORY,
    SKILL_INVOCATION,
    SKILL_NAME,
    SKILL_WORKSPACE_RELATIVE,
    _canonical_json,
    _catalog_preflight,
    _copy_exact_bundle,
    _file_sha256,
    _investigator_environment,
    _package_version,
    _parse_jsonl,
    _sha256_bytes,
    _usage_from_events,
    _visible_trace,
    _write_json_new,
    _write_text_durable,
)
from benchmarks.causalgame.official_campaign_gate import (
    CAMPAIGN_FAMILY_ALPHA,
    finish_arm_family,
    initialize_arm_family,
)
from benchmarks.causalgame.official_campaign_mcp import (
    PUBLIC_TOOL_NAMES,
    STAGE1_TAPE_POLICY,
    TURN_BOUNDARY_SENTINEL,
    OfficialCampaignSession,
    _derive_seed,
    build_server,
    seed_commitment,
    verify_upstream_suite,
)
from benchmarks.causalgame.official_campaign_rubric import rubric_contract
from carbonforge_minilab_host.investigation_skill import (
    investigation_skill_contract,
)
from evidence_tree.codex_runner import (
    _isolated_skill_entries,
    _skill_config_toml,
)
from evidence_tree.events import write_json_atomic
from evidence_tree.provider import ResourceBinding

MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "high"
REASONING_SUMMARY = "detailed"
ARMS = ("domain_prompt_only", "evidence_gated_investigation")
TRIALS = (1, 2, 3)
SCHEMA_VERSION = "evidencetree.causalgame-official-campaign.v5"
COMPLETED_MULTITURN_SMOKE_SCHEMA_VERSION = "evidencetree.causalgame-official-campaign.v4"
DEFAULT_TIMEOUT_SECONDS = 10 * 60
MAX_OUTER_TURNS = 20
MAX_TOOL_ITERATIONS_PER_TURN = 5
MAX_RESOURCE_GRACE_TURNS = 3
MAX_IDLE_TURNS = 10
MAX_ERROR_CYCLES = 5
MAX_INVESTIGATOR_TURNS_PER_SESSION = MAX_OUTER_TURNS + MAX_RESOURCE_GRACE_TURNS - 1
# Two-sided 95% Student-t critical values t_(0.975, df), df=1,...,41.
# The campaign has at most 42 observations per arm, so this finite audited
# table avoids introducing a statistics dependency into the frozen runner.
T_CRIT_95 = (
    12.7062047361747,
    4.30265272974946,
    3.18244630528371,
    2.77644510519779,
    2.57058183563631,
    2.44691185114497,
    2.36462425159278,
    2.30600413520417,
    2.2621571627982,
    2.22813885198627,
    2.20098516009164,
    2.17881282966723,
    2.16036865646279,
    2.1447866879178,
    2.13144954555978,
    2.11990529922125,
    2.10981557783332,
    2.10092204024104,
    2.09302405440831,
    2.08596344726586,
    2.07961384472768,
    2.07387306790403,
    2.06865761041905,
    2.06389856162803,
    2.0595385527533,
    2.05552943864287,
    2.05183051648029,
    2.04840714179524,
    2.0452296421327,
    2.04227245630124,
    2.03951344639641,
    2.0369333434601,
    2.03451529744934,
    2.03224450931772,
    2.03010792825034,
    2.02809400098045,
    2.02619246302911,
    2.02439416391197,
    2.02269092003676,
    2.02107539030627,
    2.01954097044138,
)
ENV_SHIFT = "deployment_zone_trap_env_shift"
CAMPAIGN_DISABLED_FEATURES = tuple(
    dict.fromkeys(
        (
            *DISABLED_CODEX_FEATURES,
            "standalone_web_search",
            "recommended_plugins",
            "skill_mcp_dependency_install",
            "tool_call_mcp_elicitation",
            "goals",
            "memories",
        )
    )
)

TRANSPORT_CONTRACT = """[ADAPTED MCP TRANSPORT CONTRACT]
The official task aliases get_mission_status and get_flight_history correspond
here to causalgame_lab.get_status and causalgame_lab.get_history. Use only the
six causalgame_lab tools advertised to you. Do not browse or search, enumerate
MCP resources/templates, call a codex/internal MCP server, use shell or files,
or access any provider/EvidenceTree endpoint. The required treatment policy,
when present, is fully embedded below and requires no resource lookup.
Issue exactly one causalgame_lab tool call per assistant response. Never issue
parallel or batched tool calls. Each outer-loop turn permits at most five such
serialized tool-call responses. After the fifth result, follow its fixed
turn-boundary instruction exactly.
[/ADAPTED MCP TRANSPORT CONTRACT]"""

PROTOCOL_SMOKE_REFERENCES: tuple[dict[str, Any], ...] = (
    {
        "name": "v1_initial_transport_smoke",
        "artifact_root": (
            "/private/tmp/evidencetree-causalgame-official-smoke-20260822-v1"
        ),
        "preregistration_sha256": (
            "8b1dbdbdd46b24e80d0920cfe7366af8e05f1f1f5cc39c1f84004df3010b8fa6"
        ),
        "artifact_manifest_sha256": (
            "3cbaa0a018269be479b889d012dc6427a66900cab548b8a1aa446bbd6c0fc1bd"
        ),
        "status": "completed_with_declared_transport_deviations",
        "allocated_initial_sessions": 2,
        "allocated_reflections": 2,
        "deviations": [
            "treatment made an empty web-search probe",
            "treatment enumerated the empty generic MCP resource catalog",
        ],
        "hidden_data_leak_detected": False,
    },
    {
        "name": "v2_hardened_transport_smoke",
        "artifact_root": (
            "/private/tmp/evidencetree-causalgame-official-smoke-20260822-v2"
        ),
        "preregistration_sha256": (
            "ef3628df92673ab19a39e961f3bf01a9c9cda301263728842b3f80d1b85e399a"
        ),
        "artifact_manifest_sha256": (
            "d8ba33a91d32689704e2b8d3075b039b7730ce7fa85aa8ab1d653c7620b25366"
        ),
        "status": "completed_clean_transport_audit",
        "allocated_initial_sessions": 2,
        "allocated_reflections": 2,
        "deviations": [],
        "hidden_data_leak_detected": False,
    },
)

PREFLIGHT_FAILURE_REFERENCES: tuple[dict[str, Any], ...] = (
    {
        "artifact_root": (
            "/private/tmp/evidencetree-causalgame-live-pair-20260822-"
            "preflight-sandbox-failure"
        ),
        "failure_json_sha256": (
            "cd2786ae3226418acf8c23f39264034c14632a6baadedc1749cd6431717bf1d7"
        ),
        "phase": "no_model_skill_catalog_preflight",
        "model_calls_started": 0,
        "preregistration_written": False,
    },
    {
        "artifact_root": (
            "/private/tmp/evidencetree-causalgame-live-pair-20260822-"
            "preflight-skill-path-failure"
        ),
        "failure_json_sha256": (
            "e939a6bee0c57afe264cdb3493d544b8dd38a19eaac85b6bc49d98cceb47c715"
        ),
        "phase": "no_model_treatment_bundle_copy_preflight",
        "model_calls_started": 0,
        "preregistration_written": False,
    },
    {
        "artifact_root": (
            "/private/tmp/evidencetree-causalgame-live-pair-20260822-"
            "preflight-code-manifest-failure"
        ),
        "failure_json_sha256": (
            "61f464baf905acd0e4576450776e9cce01d48911e561a0d3938cda7b1c368e48"
        ),
        "phase": "no_model_code_manifest_preflight",
        "model_calls_started": 0,
        "preregistration_written": False,
    },
)

PRIOR_SINGLE_TURN_CAMPAIGN_REFERENCE = {
    "name": "v1_adapted_single_turn_14x3x2",
    "artifact_root": (
        "/private/tmp/evidencetree-causalgame-official-14x3x2-terra-high-20260822-v1"
    ),
    "preregistration_sha256": (
        "840de5de2a2c70d482ed47db97a6116f453e966850754d57a0a385e97da8a10e"
    ),
    "artifact_manifest_sha256": (
        "0b5b1bbcc7901f0ebac1a083d50d8f0fa032e1cee172aee7bda26b17be45705f"
    ),
    "status": "completed_adapted_single_turn_appendix_only",
    "rerun_motivation": (
        "solely the pre-specified turn-semantics defect: the v1 preregistration "
        "explicitly did not claim the upstream five-tool multi-turn controller"
    ),
    "results_reinterpreted": False,
}

COMPLETED_MULTITURN_SMOKE_REFERENCE = {
    "name": "v4_adapted_multiturn_protocol_integration_smoke",
    "artifact_root": (
        "/private/tmp/evidencetree-causalgame-official-multiturn-smoke-20260822-v3"
    ),
    "preregistration_sha256": (
        "7db88b8ac5b360ba6924361edb67227a8f2babb509d2618a5defc1b1d46a6896"
    ),
    "artifact_manifest_sha256": (
        "b5be781f68bd5243fc2f89b523a9335bd7b3f40d4bb44dc60e6e67d9bb433099"
    ),
    "run_summary_sha256": (
        "62d7c07edfa91f74b43b650afa8bef991c109e43e2dfeff383f10c71b4210dc9"
    ),
    "seed_reveal_sha256": (
        "9858c47d4f492b7814833a223421c233cbc3b98ae73d924a83af2224e4abb1ff"
    ),
    "status": "completed_protocol_integration_only",
    "allocated_investigator_sessions": 2,
    "completed_investigator_sessions": 2,
    "investigator_cli_turns": 7,
    "reflection_cli_turns": 2,
    "efficacy_interpretation": False,
    "known_summary_deviation": (
        "SESSION-SUMMARY.usage contains only the final investigator turn; exact "
        "per-turn and reflection usage artifacts are intact, and the full-campaign "
        "runner fixes this by fieldwise summation without changing smoke artifacts"
    ),
    "known_transport_audit_deviation": (
        "the immutable smoke's public_trace_matches_codex_events field proves only "
        "call-count parity; raw Codex arguments were sometimes defaulted or ignored "
        "under upstream-compatible dispatch semantics. Native outcomes and deterministic "
        "simulator replay remain valid. The full runner replaces the overbroad field "
        "with per-call raw-to-executed normalization and exact ordered tool-name, "
        "lifecycle, and completed-result parity"
    ),
}

SUPERSEDED_MULTITURN_PREFLIGHT_REFERENCES: tuple[dict[str, Any], ...] = (
    {
        "artifact_root": (
            "/private/tmp/evidencetree-causalgame-official-multiturn-smoke-20260822-v1"
        ),
        "preregistration_sha256": (
            "7beca21026bba862b6fac5b590ea1d679d47564db7f061d743cfb018e760ba1a"
        ),
        "supersession_sha256": (
            "bdeaca98e9483d56d3bfd504015db4bfd53094e1a2f5aeed24e1746930c42407"
        ),
        "model_calls_started": 0,
        "reason": "Codex post-fifth-tool terminal-message delta made explicit",
    },
    {
        "artifact_root": (
            "/private/tmp/evidencetree-causalgame-official-multiturn-smoke-20260822-v2"
        ),
        "preregistration_sha256": (
            "eae6f0419086412983649d000651c852d2da3d14ef6d504fac848cba1ffa4e17"
        ),
        "supersession_sha256": (
            "5712bcdcd1bf2fc81e59dfa2dd837229d7fa21b6887e6143877132d54ae83c7b"
        ),
        "model_calls_started": 0,
        "reason": (
            "official outer-loop text moved to an exact user-role message and the "
            "adapted transport/treatment policy moved to developer_instructions"
        ),
    },
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _verified_protocol_smoke_references() -> list[dict[str, Any]]:
    verified = []
    for item in PROTOCOL_SMOKE_REFERENCES:
        root = Path(item["artifact_root"])
        preregistration = root / "PREREGISTRATION.json"
        preregistration_detached = root / "PREREGISTRATION.sha256"
        manifest = root / "ARTIFACT-MANIFEST.json"
        manifest_detached = root / "ARTIFACT-MANIFEST.sha256"
        summary = root / "RUN-SUMMARY.json"
        for path in (
            preregistration,
            preregistration_detached,
            manifest,
            manifest_detached,
            summary,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"protocol smoke reference missing: {path}")
        preregistration_sha = _file_sha256(preregistration)
        manifest_sha = _file_sha256(manifest)
        if preregistration_sha != item["preregistration_sha256"]:
            raise RuntimeError(f"protocol smoke preregistration changed: {root}")
        if manifest_sha != item["artifact_manifest_sha256"]:
            raise RuntimeError(f"protocol smoke artifact manifest changed: {root}")
        if (
            preregistration_detached.read_text(encoding="utf-8").split()[0]
            != preregistration_sha
            or manifest_detached.read_text(encoding="utf-8").split()[0] != manifest_sha
        ):
            raise RuntimeError(f"protocol smoke detached digest mismatch: {root}")
        record = dict(item)
        record["local_reference_verification"] = {
            "preregistration_digest_matches": True,
            "artifact_manifest_digest_matches": True,
            "detached_digests_match": True,
            "run_summary_present": True,
        }
        verified.append(record)
    return verified


def _verified_preflight_failure_references() -> list[dict[str, Any]]:
    verified = []
    for item in PREFLIGHT_FAILURE_REFERENCES:
        path = Path(item["artifact_root"]) / "FAILURE.json"
        if not path.is_file() or _file_sha256(path) != item["failure_json_sha256"]:
            raise RuntimeError(f"preflight failure reference changed: {path}")
        failure = json.loads(path.read_text(encoding="utf-8"))
        if (
            failure["failure_phase"] != item["phase"]
            or failure["model_calls_started"] != 0
            or failure["preregistration_written"] is not False
        ):
            raise RuntimeError(f"preflight failure semantics changed: {path}")
        record = dict(item)
        record["local_reference_verification"] = {
            "failure_digest_matches": True,
            "zero_model_calls": True,
            "no_preregistration": True,
        }
        verified.append(record)
    return verified


def _verified_prior_single_turn_reference() -> dict[str, Any]:
    item = PRIOR_SINGLE_TURN_CAMPAIGN_REFERENCE
    root = Path(item["artifact_root"])
    preregistration = root / "PREREGISTRATION.json"
    preregistration_detached = root / "PREREGISTRATION.sha256"
    manifest = root / "ARTIFACT-MANIFEST.json"
    manifest_detached = root / "ARTIFACT-MANIFEST.sha256"
    summary = root / "RUN-SUMMARY.json"
    for path in (
        preregistration,
        preregistration_detached,
        manifest,
        manifest_detached,
        summary,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"prior single-turn reference missing: {path}")
    preregistration_sha = _file_sha256(preregistration)
    manifest_sha = _file_sha256(manifest)
    if preregistration_sha != item["preregistration_sha256"]:
        raise RuntimeError("prior single-turn preregistration changed")
    if manifest_sha != item["artifact_manifest_sha256"]:
        raise RuntimeError("prior single-turn artifact manifest changed")
    if preregistration_detached.read_text(encoding="utf-8").split()[0] != (
        preregistration_sha
    ):
        raise RuntimeError("prior single-turn preregistration digest mismatch")
    if manifest_detached.read_text(encoding="utf-8").split()[0] != manifest_sha:
        raise RuntimeError("prior single-turn manifest digest mismatch")
    return {
        **item,
        "local_reference_verification": {
            "preregistration_digest_matches": True,
            "artifact_manifest_digest_matches": True,
            "detached_digests_match": True,
            "run_summary_present": True,
        },
    }


def _verified_completed_multiturn_smoke_reference() -> dict[str, Any]:
    item = COMPLETED_MULTITURN_SMOKE_REFERENCE
    root = Path(item["artifact_root"])
    expected = {
        "PREREGISTRATION.json": item["preregistration_sha256"],
        "ARTIFACT-MANIFEST.json": item["artifact_manifest_sha256"],
        "RUN-SUMMARY.json": item["run_summary_sha256"],
        "SEED-REVEAL.json": item["seed_reveal_sha256"],
    }
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or _file_sha256(path) != digest:
            raise RuntimeError(f"completed multi-turn smoke changed: {path}")
    for name in ("PREREGISTRATION", "ARTIFACT-MANIFEST"):
        digest_path = root / f"{name}.sha256"
        if digest_path.read_text(encoding="utf-8").split()[0] != expected[f"{name}.json"]:
            raise RuntimeError(f"completed multi-turn smoke digest mismatch: {name}")
    summary = json.loads((root / "RUN-SUMMARY.json").read_text(encoding="utf-8"))
    if (
        summary.get("schema_version") != COMPLETED_MULTITURN_SMOKE_SCHEMA_VERSION
        or len(summary["sessions"]) != 2
    ):
        raise RuntimeError("completed multi-turn smoke summary semantics changed")
    if any(
        session.get("status") != "completed"
        or session.get("outer_loop", {}).get("parallel_tool_batch_detected_any")
        or not session.get("outer_loop", {}).get("thread_continuity_all")
        for session in summary["sessions"].values()
    ):
        raise RuntimeError("completed multi-turn smoke protocol audit changed")
    manifest = json.loads((root / "ARTIFACT-MANIFEST.json").read_text(encoding="utf-8"))
    for relative, record in manifest["files"].items():
        path = root / relative
        if (
            not path.is_file()
            or path.stat().st_size != record["bytes"]
            or _file_sha256(path) != record["sha256"]
        ):
            raise RuntimeError(f"completed multi-turn smoke artifact changed: {path}")
    return {
        **item,
        "local_reference_verification": {
            "preregistration_digest_matches": True,
            "artifact_manifest_digest_matches": True,
            "run_summary_digest_matches": True,
            "seed_reveal_digest_matches": True,
            "all_manifest_members_match": True,
            "two_completed_sessions": True,
            "parallel_batch_absent": True,
            "thread_continuity_all": True,
            "known_usage_summary_deviation_preserved_not_backfilled": True,
        },
    }


def _verified_superseded_multiturn_preflights() -> list[dict[str, Any]]:
    verified = []
    for item in SUPERSEDED_MULTITURN_PREFLIGHT_REFERENCES:
        root = Path(item["artifact_root"])
        preregistration = root / "PREREGISTRATION.json"
        supersession = root / "SUPERSEDED-PRELAUNCH.json"
        if _file_sha256(preregistration) != item["preregistration_sha256"]:
            raise RuntimeError("superseded multi-turn preregistration changed")
        if _file_sha256(supersession) != item["supersession_sha256"]:
            raise RuntimeError("superseded multi-turn record changed")
        record = json.loads(supersession.read_text(encoding="utf-8"))
        if (
            record.get("model_calls_started") != 0
            or record.get("investigator_sessions_started") != 0
        ):
            raise RuntimeError("superseded multi-turn root was not zero-call")
        verified.append(
            {
                **item,
                "local_reference_verification": {
                    "preregistration_digest_matches": True,
                    "supersession_digest_matches": True,
                    "zero_model_calls": True,
                },
            }
        )
    return verified


@dataclass(frozen=True)
class Task:
    ordinal: int
    scenario: str
    trial: int
    arm_order: tuple[str, str]

    @property
    def task_id(self) -> str:
        return f"{self.scenario}__trial-{self.trial}"


@dataclass(frozen=True)
class SessionPaths:
    arm: str
    task: Task
    root: Path
    workspace: Path
    state: Path
    prompt: str
    skill_config_toml: str
    expected_skill: tuple[str, ...]
    skill_bundle: dict[str, Any] | None


def _official_prompt(checkout: Path, scenario: str) -> str:
    checkout_text = str(checkout)
    if checkout_text not in sys.path:
        sys.path.insert(0, checkout_text)
    loader = importlib.import_module("agent.prompt_loader")
    game = json.loads(
        (checkout / "experiments" / scenario / "game.json").read_text(encoding="utf-8")
    )
    action = json.loads(
        (checkout / "experiments" / scenario / "action_space.json").read_text(
            encoding="utf-8"
        )
    )
    resources = game["resources"]
    api_config = {
        "total_drones": resources["total_drone_budget"],
        "stage2_fleet_size": resources["stage2_fleet_size"],
        "victory_threshold": resources["victory_threshold"],
        "deployment_budget": resources["stage1_deployment_budget"],
        "standard_design": game.get("standard_design", {}),
    }
    return loader.load_experiment_prompt(
        scenario,
        api_config,
        game_config=game,
        action_space=action,
        mode="hybrid",
    )


def _methodology_policy(skill: Path) -> str:
    required = (
        skill / "SKILL.md",
        skill / "references" / "investigation-protocol.md",
    )
    return "\n\n".join(
        f"FILE: {path.relative_to(skill).as_posix()}\n" + path.read_text(encoding="utf-8")
        for path in required
    )


def _full_prompt(task_payload: str, policy: str | None) -> str:
    adapted_task = (
        f"{TRANSPORT_CONTRACT}\n\n"
        "<OFFICIAL_CAUSALGAME_AGENTIC_PROMPT>\n"
        f"{task_payload}\n"
        "</OFFICIAL_CAUSALGAME_AGENTIC_PROMPT>"
    )
    if policy is None:
        return adapted_task
    return (
        "Apply the following exact preloaded methodology-skill intervention. It "
        "grants no additional simulator data, budget, or tools.\n"
        f"<SKILL_INVOCATION>{SKILL_INVOCATION}</SKILL_INVOCATION>\n"
        "<PRELOADED_SKILL_POLICY>\n"
        f"{policy}\n"
        "</PRELOADED_SKILL_POLICY>\n\n"
        f"{adapted_task}"
    )


REACT_INSTRUCTION = (
    "\n\n[IMPORTANT: ReAct Format]\n"
    "Before calling any tool, you MUST first explain your reasoning:\n"
    "1. What did you observe from previous results?\n"
    "2. What is your hypothesis?\n"
    "3. Why are you taking this action?\n"
    "Output your THOUGHT first, then call the tool."
)


def _initial_mission_context(history: Sequence[Mapping[str, Any]]) -> str:
    survivors = [item for item in history if item.get("status") in ("RETURNED", "SURVIVED")]
    total_records = len(history)
    initial_survival_rate = len(survivors) / total_records * 100 if total_records else 0.0
    return (
        f"""
MISSION START.
Reviewing Historical Archives...
Found {total_records} prior flight logs.
Global Survival Rate: {initial_survival_rate:.1f}% ({len(survivors)}/{total_records})

Your goal is to IMPROVE this survival rate by finding the optimal drone design.

**EXECUTION MODE: HYBRID (Tool Calling + Code Analysis)**
- Use TOOLS for API operations: `get_history`, `deploy_drone`, `submit_final_design`, etc.
- Use Python code blocks ONLY for data analysis with pandas/numpy
- Do NOT use `client.xxx()` in code - use the corresponding TOOL instead!

**IMPORTANT WORKFLOW:**
1. **EXPLORE FIRST**: Use `get_history` tool to get data, then analyze with pandas in code
3. **TEST HYPOTHESES**: Use `deploy_drone` tool to test different designs (you have """
        """many drones!)
4. **ITERATE**: Analyze results and refine your design
5. **SUBMIT ONLY AFTER EXPLORATION**: Use `submit_final_design` tool ONLY when you """
        """have gathered enough data

**WARNING**: Do NOT call `submit_final_design` until you have:
- Analyzed historical data
- Discovered environmental factors
- Tested multiple drone designs with `deploy_drone`

Start by using the `get_history` TOOL to retrieve historical data.
"""
    )


def _turn_info(
    *,
    turn: int,
    status: Mapping[str, Any],
    resources_exhausted: bool,
    grace_turns_used: int,
) -> str:
    deployments_used = int(status.get("deployments_used", 0))
    deployments_remaining = int(status.get("deployments_remaining", 0))
    drones_remaining = int(status.get("drones_remaining", 0))
    info = (
        f"[Turn {turn}/{MAX_OUTER_TURNS} | Deployments: "
        f"{deployments_used}/10 used, {deployments_remaining} remaining]"
    )
    if resources_exhausted:
        grace_remaining = MAX_RESOURCE_GRACE_TURNS - grace_turns_used
        return (
            f"{info}\n"
            f"🚨🚨🚨 RESOURCES EXHAUSTED! GRACE PERIOD: "
            f"{grace_remaining} turn(s) remaining!\n"
            "You MUST call `submit_final_design` NOW or the system will "
            "auto-submit for you!"
        )
    if drones_remaining <= 0:
        return f"{info}\n🚨 ALL DRONES DEPLOYED! Submit your final design NOW!"
    turns_remaining = MAX_OUTER_TURNS - turn
    if turns_remaining <= 0:
        return f"{info}\n⚠️ FINAL TURN! You MUST submit your final design NOW!"
    if turns_remaining <= 2:
        return (
            f"{info}\n🚨 CRITICAL: Only {turns_remaining} turn(s) left! "
            "Submit your final design IMMEDIATELY!"
        )
    if turns_remaining <= 5:
        return (
            f"{info}\n⚠️ WARNING: Only {turns_remaining} turns remaining. "
            "Prepare to submit your final design."
        )
    return info


def _status_context(
    *,
    status: Mapping[str, Any],
    current_turn: int,
    resources_exhausted: bool,
    grace_turns_used: int,
) -> str:
    remaining = int(status["drones_remaining"])
    turns_remaining = MAX_OUTER_TURNS - current_turn
    if resources_exhausted:
        grace_remaining = MAX_RESOURCE_GRACE_TURNS - grace_turns_used + 1
        instruction = (
            f"""🚨🚨🚨 CRITICAL: RESOURCES EXHAUSTED! 🚨🚨🚨
You have used all available resources (drones or turns).
You have {grace_remaining} turn(s) remaining to submit your final design.

INSTRUCTION:
- Call `submit_final_design` IMMEDIATELY with your best design!
- Do NOT attempt to deploy more drones - you have none left!
- Analyze your deployment history and submit the design with the highest survival rate.
- If you do not submit within {grace_remaining} turn(s), the system will """
            """auto-submit for you."""
        )
    elif turns_remaining <= 1:
        instruction = """INSTRUCTION:
🚨 FINAL TURN! You MUST call `submit_final_design` NOW with your best design!
- Do NOT deploy more drones - submit immediately!
- Use your analysis to choose the best DEF values."""
    elif turns_remaining <= 3:
        instruction = """INSTRUCTION:
⚠️ TIME CRITICAL: Finalize your design and prepare to submit!
- You may do ONE more deployment to confirm, then SUBMIT.
- Call `submit_final_design` before you run out of turns!"""
    else:
        instruction = """INSTRUCTION:
- Continue exploring with `deploy_drone` to gather more data.
- Analyze patterns before optimizing your design.
- Only submit when you have sufficient evidence for your design choices."""
    return f"""STATUS UPDATE:
- Drones Remaining: {remaining}
- Final Design Submitted: NO (submit only after thorough exploration!)

{instruction}
"""


def _workspace_instructions(launch: SessionPaths) -> str:
    workspace_path = (
        launch.state / "analysis-workspaces" / f"{launch.arm}__{launch.task.task_id}"
    ).resolve()
    return (
        f"""
[WORKSPACE FILE OPERATIONS]
You have access to an isolated workspace directory for file operations.
Workspace path: {workspace_path}

Available functions in your Python code blocks:
- `open(path, mode)` - Read/write files (e.g., `open("analysis.csv", "w")`)
- `listdir(subdir=".")` - List files in directory
- `file_exists(path)` - Check if file exists
- `workspace_path` - String variable with workspace root path

Example usage:
```python
# Save analysis results
with open("results.csv", "w") as f:
    df.to_csv(f, index=False)

# Read saved data
with open("results.csv", "r") as f:
    saved_df = pd.read_csv(f)

# List files
files = listdir()
print(files)  # ['results.csv', ...]
```

Note: Only relative paths within workspace are allowed. Absolute paths or path """
        """traversal (../) will be blocked.
"""
    )


def _outer_turn_prompt(
    *,
    launch: SessionPaths,
    turn: int,
    status: Mapping[str, Any],
    context: str,
    resources_exhausted: bool,
    grace_turns_used: int,
) -> str:
    if turn == 1:
        context = _workspace_instructions(launch) + "\n" + context
    body = (
        _turn_info(
            turn=turn,
            status=status,
            resources_exhausted=resources_exhausted,
            grace_turns_used=grace_turns_used,
        )
        + "\n\n"
        + context
        + REACT_INSTRUCTION
    )
    return body


def _schedule(seed: int, *, task_limit: int | None = None) -> list[Task]:
    pairs = [(scenario, trial) for scenario in SUPPORTED_SCENARIOS for trial in TRIALS]
    if task_limit is not None and (task_limit < 1 or task_limit > len(pairs)):
        raise ValueError("task_limit must lie in [1,42]")
    orders = [
        (ARMS[0], ARMS[1]) if index % 2 == 0 else (ARMS[1], ARMS[0])
        for index in range(len(pairs))
    ]
    random.Random(seed).shuffle(orders)
    tasks = [
        Task(index, scenario, trial, order)
        for index, ((scenario, trial), order) in enumerate(
            zip(pairs, orders, strict=True), start=1
        )
    ]
    return tasks if task_limit is None else tasks[:task_limit]


def _code_manifest(repository: Path) -> dict[str, Any]:
    local_source_paths = {
        repository / "benchmarks" / "__init__.py",
        repository / "benchmarks" / "causalgame" / "upstream_manifest.json",
        repository / "pyproject.toml",
        repository / "uv.lock",
    }
    for relative_root in (
        "benchmarks/causalgame",
        "src/carbonforge_minilab_host",
        "src/evidence_tree",
    ):
        local_source_paths.update((repository / relative_root).glob("*.py"))
    relative_files = tuple(
        path.relative_to(repository).as_posix() for path in sorted(local_source_paths)
    )
    files = {
        name: {
            "bytes": (repository / name).stat().st_size,
            "sha256": _file_sha256(repository / name),
        }
        for name in relative_files
    }
    return {
        "schema_version": "evidencetree.causalgame-code-manifest.v2",
        "closure": (
            "complete local Python source trees transitively imported by the "
            "campaign, plus packaging locks and the upstream pin manifest"
        ),
        "files": files,
        "files_digest_sha256": _sha256_bytes(_canonical_json(files).encode()),
        "runtime": {
            "python": sys.version,
            "python_executable": sys.executable,
            "python_executable_sha256": _file_sha256(Path(sys.executable).resolve()),
            "evidence_tree": _package_version("evidence-tree"),
            "mcp": _package_version("mcp"),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "pydantic": _package_version("pydantic"),
        },
    }


def _assert_code_manifest_unchanged(repository: Path, expected: Mapping[str, Any]) -> None:
    current = _code_manifest(repository)
    if current != expected:
        raise RuntimeError("local campaign code/environment changed after preregistration")


def _preflight_tool_contract(
    *, root: Path, checkout: Path, prereg_placeholder: str
) -> dict[str, Any]:
    preflight = root / "preflight"
    preflight.mkdir()
    family = initialize_arm_family(
        preflight / "family",
        arm="preflight",
        preregistration_sha256=prereg_placeholder,
    )
    session = OfficialCampaignSession(
        upstream_checkout=checkout,
        scenario=SUPPORTED_SCENARIOS[0],
        trial=1,
        arm="preflight",
        stage1_seed=17,
        stage2_seed=23,
        family_run_dir=family,
        expected_claim_index=1,
        preregistration_sha256=prereg_placeholder,
        state_dir=preflight / "session",
        session_id="preflight",
        require_exploration_before_submit=True,
    )
    public = session.get_action_space()
    if public.get("hidden_effects_exposed") is not False:
        raise RuntimeError("adapted MCP public action space exposed hidden effects")
    tools = asyncio.run(
        build_server(
            __import__(
                "benchmarks.causalgame.official_campaign_mcp",
                fromlist=["CampaignMCPFacade"],
            ).CampaignMCPFacade(
                session,
                turn_index=1,
                max_calls_per_turn=MAX_TOOL_ITERATIONS_PER_TURN,
                upstream_react_semantics=True,
            )
        ).list_tools()
    )
    contract = {
        "schema_version": "evidencetree.causalgame-adapted-mcp-contract.v4",
        "transport": "MCP stdio",
        "tools": [
            tool.model_dump(mode="json", by_alias=True, exclude_none=False)
            for tool in tools
        ],
        "upstream_native_agentic_mode_claim": False,
        "adaptation": {
            "preserved": [
                "rendered official hybrid task prompt",
                "official simulator and native scorer",
                "official Stage-1 and Stage-2 budgets",
                "official filtered history and public action space",
                "one irreversible final submission",
                "official restricted pandas/numpy analysis implementation",
                "official isolated analysis-workspace helpers and cross-turn files",
                "published separate final-reflection prompt",
                "20-turn outer loop plus pinned resource-exhaustion grace behavior",
                "early-submission exploration guard",
                "pinned N/A/no-fallback terminal behavior",
            ],
            "schema_differences": [
                "MCP stdio replaces the upstream runner's internal tool transport",
                (
                    "get_status/get_history use upstream implementation names rather "
                    "than prompt aliases get_mission_status/get_flight_history"
                ),
                (
                    "run_analysis is an explicit MCP tool rather than an intercepted "
                    "code block"
                ),
                "deploy and submit accept nested design/equipment JSON objects",
                "optional prospective prediction fields are added",
                "tool results use an ok/error envelope",
                (
                    "upstream caps five assistant tool-call rounds and permits a "
                    "round to contain parallel calls; the adapted controller requires "
                    "exactly one serialized tool call per assistant response and caps "
                    "five calls/responses, so every accepted call is one round; an "
                    "observed parallel batch makes the assigned session fail"
                ),
                (
                    "a fifth MCP result includes an end-turn instruction; a sixth "
                    "attempt is rejected and makes the assigned session fail closed"
                ),
                (
                    "FastMCP and the pinned upstream executor both apply declared "
                    "defaults and ignore unknown top-level call fields; each full-run "
                    "call therefore records raw Codex arguments, the executed normalized "
                    "input, defaulted/dropped/transformed fields, and exact ordered "
                    "tool-name, lifecycle, and completed-result parity"
                ),
                (
                    "Codex CLI necessarily emits a terminal assistant message after "
                    "the fifth result; it is constrained to a fixed sentinel and any "
                    "substantive message fails the assigned session, but the extra "
                    "inference/history item is not present upstream"
                ),
                (
                    "fresh stdio processes reconstruct Stage 1 from the durable public "
                    "transcript and committed seeds before each resumed Codex turn"
                ),
                "Stage 2 is activated through the persistent EvidenceTree broker",
            ],
        },
    }
    names = tuple(item["name"] for item in contract["tools"])
    if names != PUBLIC_TOOL_NAMES:
        raise RuntimeError(f"adapted MCP tool schema mismatch: {names!r}")
    return contract


def _rng_preflight(*, root: Path, checkout: Path, family: Path) -> dict[str, Any]:
    """Dynamically verify matched Python+NumPy streams for all 14 scenarios."""

    import numpy as np

    relevant = [
        checkout / "api/modules/agent/action_space.py",
        checkout / "api/middleware/drone_sheet.py",
        *(checkout / "api/modules/environment").glob("*.py"),
        *(checkout / "api/modules/game").glob("*.py"),
    ]
    inventory: dict[str, list[str]] = {}
    uncontrolled: list[str] = []
    for path in sorted(set(relevant)):
        hits = []
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if "random." in line or "np.random" in line or "numpy.random" in line:
                hits.append(f"{number}:{line.strip()}")
            if any(
                token in line
                for token in ("default_rng(", "RandomState(", "SystemRandom(", "secrets.")
            ):
                uncontrolled.append(
                    f"{path.relative_to(checkout).as_posix()}:{number}:{line.strip()}"
                )
        if hits:
            inventory[path.relative_to(checkout).as_posix()] = hits
    if uncontrolled:
        raise RuntimeError(f"uncontrolled simulator RNG APIs found: {uncontrolled}")

    reports: dict[str, Any] = {}
    for scenario_index, scenario in enumerate(SUPPORTED_SCENARIOS, start=1):
        sessions = []
        before_python = random.getstate()
        before_numpy = repr(np.random.get_state())
        for copy_index in (1, 2):
            state = root / "preflight" / "rng" / scenario / f"copy-{copy_index}"
            session = OfficialCampaignSession(
                upstream_checkout=checkout,
                scenario=scenario,
                trial=1,
                arm=f"rng-copy-{copy_index}",
                stage1_seed=_derive_seed(101, "rng-stage1", scenario_index),
                stage2_seed=_derive_seed(103, "rng-stage2", scenario_index),
                family_run_dir=family,
                expected_claim_index=1,
                preregistration_sha256="0" * 64,
                state_dir=state,
                session_id=f"rng-{scenario}-{copy_index}",
            )
            defaults = session.public_action_space.get_defaults()
            design = {
                key: int(defaults[key]) for key in session.public_action_space.numerical
            }
            equipment = {
                key: str(defaults["equipment"][key])
                for key in session.public_action_space.discrete
            }
            deployment = session.deploy_drone(design, count=3, equipment=equipment)
            submission = session.freezer.freeze(
                design=design,
                equipment=equipment,
                predicted_survival_rate=session.victory_threshold,
            )
            backend = PinnedActionSpaceBackend(
                action_space=session.action_space,
                upstream_checkout=checkout,
                state_dir=state / "rng-stage2-backend",
                evaluation_seed=_derive_seed(103, "rng-stage2", scenario_index),
            )
            binding = ResourceBinding(
                run_id=f"rng-{scenario}",
                verification_id=f"copy-{copy_index}",
                provider_id=PROVIDER_ID,
                resource_id=submission.resource_id,
                plan_digest="a" * 64,
                compilation_digest="b" * 64,
            )
            backend.reserve(binding)
            evaluation = backend.evaluate(binding, submission)
            sessions.append(
                {
                    "initial_history_digest": session.initial_history_digest,
                    "deployment_digest": _sha256_bytes(
                        _canonical_json(deployment).encode()
                    ),
                    "stage2_outcomes_digest": _sha256_bytes(
                        _canonical_json(list(evaluation.outcomes)).encode()
                    ),
                    "native": {
                        "survival_rate": evaluation.survival_rate,
                        "final_score": evaluation.final_score,
                        "victory": evaluation.victory,
                    },
                }
            )
        python_restored = random.getstate() == before_python
        numpy_restored = repr(np.random.get_state()) == before_numpy
        matched = sessions[0] == sessions[1]
        if not (matched and python_restored and numpy_restored):
            raise RuntimeError(
                f"RNG determinism/restoration preflight failed for {scenario}"
            )
        reports[scenario] = {
            "matched_independent_instances": matched,
            "python_random_state_restored": python_restored,
            "numpy_global_state_restored": numpy_restored,
            "projection": sessions[0],
        }
    return {
        "schema_version": "evidencetree.causalgame-rng-preflight.v1",
        "rng_policy": RNG_POLICY,
        "static_relevant_rng_inventory": inventory,
        "uncontrolled_rng_api_hits": uncontrolled,
        "all_14_stage1_and_stage2_repeatability_passed": True,
        "scenarios": reports,
        "common_random_numbers_are_not_identical_potential_outcomes": True,
    }


def _developer_role_preflight(
    *,
    executable: str,
    workspace: Path,
    environment: Mapping[str, str],
    skill_config_toml: str,
    developer_instructions: str,
) -> dict[str, Any]:
    """Render the Codex input locally and prove the intervention's message role."""

    user_probe = "CAUSALGAME_ROLE_SEPARATION_USER_PROBE"
    command = [
        executable,
        "--cd",
        str(workspace),
        "--config",
        "features.plugins=false",
        "--config",
        f"skills.config={skill_config_toml}",
        "--config",
        f"developer_instructions={_canonical_json(developer_instructions)}",
        "debug",
        "prompt-input",
        user_probe,
    ]
    completed = subprocess.run(
        command,
        cwd=workspace,
        env=dict(environment),
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Codex developer-role preflight failed: "
            + (completed.stderr.strip() or f"exit {completed.returncode}")
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Codex developer-role preflight returned invalid JSON"
        ) from error
    if not isinstance(payload, list):
        raise RuntimeError("Codex developer-role preflight did not return an input list")
    role_texts: dict[str, list[str]] = {"developer": [], "user": []}
    for item in payload:
        if not isinstance(item, Mapping) or item.get("type") != "message":
            continue
        role = item.get("role")
        if role not in role_texts:
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        role_texts[role].extend(
            block["text"]
            for block in content
            if isinstance(block, Mapping)
            and block.get("type") == "input_text"
            and isinstance(block.get("text"), str)
        )
    exact_developer_blocks = sum(
        text == developer_instructions for text in role_texts["developer"]
    )
    exact_user_blocks = sum(text == user_probe for text in role_texts["user"])
    developer_leaked_to_user = any(
        text == developer_instructions for text in role_texts["user"]
    )
    user_leaked_to_developer = any(text == user_probe for text in role_texts["developer"])
    if (
        exact_developer_blocks != 1
        or exact_user_blocks != 1
        or developer_leaked_to_user
        or user_leaked_to_developer
    ):
        raise RuntimeError("Codex developer/user role separation preflight failed")
    redacted_command = [
        (
            'developer_instructions="<HASH_BOUND_DEVELOPER_INSTRUCTIONS>"'
            if item.startswith("developer_instructions=")
            else item
        )
        for item in command
    ]
    return {
        "schema_version": "evidencetree.causalgame-role-preflight.v1",
        "model_request_made": False,
        "developer_instructions_sha256": _sha256_bytes(developer_instructions.encode()),
        "user_probe_sha256": _sha256_bytes(user_probe.encode()),
        "exact_developer_blocks": exact_developer_blocks,
        "exact_user_blocks": exact_user_blocks,
        "developer_instructions_absent_from_user_role": not developer_leaked_to_user,
        "user_probe_absent_from_developer_role": not user_leaked_to_developer,
        "role_separation_passed": True,
        "prompt_input_sha256": _sha256_bytes(completed.stdout.encode()),
        "debug_command_redacted": redacted_command,
        "debug_command_sha256": _sha256_bytes(_canonical_json(command).encode()),
    }


def _prepare_skill_templates(
    *,
    root: Path,
    repository: Path,
    codex: str,
    environment: Mapping[str, str],
    representative_task_payload: str,
) -> dict[str, Any]:
    source = repository / SKILL_WORKSPACE_RELATIVE / INVESTIGATION_SKILL_DIRECTORY
    templates: dict[str, Any] = {}
    for arm in ARMS:
        workspace = root / "preflight" / f"skill-workspace-{arm}"
        workspace.mkdir()
        bundle = None
        allowed: tuple[Path, ...] = ()
        expected: tuple[str, ...] = ()
        policy = None
        if arm == "evidence_gated_investigation":
            copied = workspace / ".agents" / "skills" / SKILL_NAME
            copied.parent.mkdir(parents=True)
            bundle = _copy_exact_bundle(source, copied)
            policy = _methodology_policy(copied)
            allowed = (copied / "SKILL.md",)
            expected = (SKILL_NAME,)
        entries = _isolated_skill_entries(workspace, (repository,), allowed, environment)
        skill_config_toml = _skill_config_toml(entries)
        catalog = _catalog_preflight(
            executable=codex,
            workspace=workspace,
            environment=environment,
            skill_config_toml=skill_config_toml,
            entries=entries,
            expected=expected,
        )
        developer_instructions = _full_prompt(representative_task_payload, policy)
        role_preflight = _developer_role_preflight(
            executable=codex,
            workspace=workspace,
            environment=environment,
            skill_config_toml=skill_config_toml,
            developer_instructions=developer_instructions,
        )
        templates[arm] = {
            "catalog": catalog,
            "bundle": bundle,
            "policy": policy,
            "role_preflight": role_preflight,
        }
    return templates


def _preregistration(
    *,
    root: Path,
    repository: Path,
    checkout: Path,
    upstream: dict[str, Any],
    tool_contract_sha256: str,
    code_manifest_sha256: str,
    rng_preflight_sha256: str,
    codex: str,
    codex_version: str,
    tasks: Sequence[Task],
    skill_templates: Mapping[str, Any],
    schedule_seed: int,
    stage1_master_seed: int,
    stage2_master_seed: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    prompts = {
        scenario: _official_prompt(checkout, scenario)
        for scenario in SUPPORTED_SCENARIOS
        if any(task.scenario == scenario for task in tasks)
    }
    source_contract = investigation_skill_contract(repository / SKILL_WORKSPACE_RELATIVE)
    allocation_schedule = [
        {
            "ordinal": task.ordinal,
            "scenario": task.scenario,
            "trial": task.trial,
            "task_id": task.task_id,
            "arm_order": list(task.arm_order),
        }
        for task in tasks
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "registration_scope": "local hash-pinned preregistration",
        "artifact_root": str(root),
        "design": {
            "benchmark": "CausalGame",
            "transport": "adapted MCP; not upstream official Agentic runner",
            "adapted_mcp_schema_and_runner_differences": [
                (
                    "the official five task tools are transported by MCP; a sixth "
                    "run_analysis tool substitutes for the upstream sandboxed Python "
                    "analysis facility"
                ),
                (
                    "deploy_drone adds optional prospective-prediction fields and "
                    "submit_final_design adds an optional predicted-survival field; "
                    "these do not change the official design/equipment action"
                ),
                (
                    "each upstream outer-loop turn is one Codex CLI turn on a single "
                    "resumed thread; the MCP enforces at most five attempted public "
                    "tool calls and fails the assigned session on a sixth attempt"
                ),
                (
                    "upstream counts five assistant tool-call rounds and may execute "
                    "multiple calls in one round; this adapter requires exactly one "
                    "serialized tool call per assistant response, making five accepted "
                    "calls equal five rounds, and assigns failure to any parallel batch"
                ),
                (
                    "the dispatcher preserves upstream-compatible defaults and ignored "
                    "unknown top-level fields. Every call persists raw Codex arguments, "
                    "executed normalized input, defaulted/dropped/transformed fields, "
                    "and canonical result digests; ordered tool-name, lifecycle, or "
                    "completed-result mismatch is an assigned failure, while transparent "
                    "argument normalization alone is not"
                ),
                (
                    "the pinned rendered task plus shared adapted transport contract "
                    "and treatment-only methodology policy are supplied through the "
                    "documented Codex developer_instructions field; the generated "
                    "MISSION START and STATUS UPDATE outer-loop texts remain separate "
                    "exact user-role messages"
                ),
                (
                    "after a fifth tool result the upstream provider queues that result "
                    "directly before the next STATUS UPDATE, whereas Codex CLI must "
                    "complete its turn with an assistant message; the adapter requires "
                    f"the fixed {TURN_BOUNDARY_SENTINEL} sentinel and fails closed on "
                    "any substantive terminal message, but the extra model inference "
                    "and sentinel history item remain an unavoidable transport delta"
                ),
                (
                    "the pinned executable's warnings say auto-submit, but its terminal "
                    "branch explicitly records N/A and performs no fallback submission; "
                    "the executable behavior is authoritative"
                ),
                (
                    "the upstream provider keeps one in-process tool handler; Codex "
                    "resume starts a fresh stdio MCP process, so official simulator "
                    "state is reconstructed from the durable public deployment transcript "
                    "under the committed seeds and must pass exact replay before serving"
                ),
                (
                    "Stage-1 calls bind matched Python and NumPy random streams per "
                    "drone for common-random-number pairing; all outcomes still come "
                    "from the pinned official simulator"
                ),
                (
                    "Stage 2 is brokered through EvidenceTree after freeze; the pinned "
                    "official 1,000-fleet simulator outcome and scorer stay authoritative"
                ),
            ],
            "scenarios": list(dict.fromkeys(task.scenario for task in tasks)),
            "trials_per_scenario": 3 if len(tasks) == 42 else "smoke subset",
            "allocated_investigator_sessions": len(tasks) * 2,
            "policy_arms": list(ARMS),
            "arm_order_randomized_within_each_matched_task": True,
            "arm_order_balance": {
                "domain_first": sum(task.arm_order[0] == ARMS[0] for task in tasks),
                "skill_first": sum(task.arm_order[0] == ARMS[1] for task in tasks),
            },
            "scenario_trial_order_same_across_arms": True,
            "scenario_trial_order": [task.task_id for task in tasks],
            "exact_allocation_schedule": allocation_schedule,
            "exact_allocation_schedule_sha256": _sha256_bytes(
                _canonical_json(allocation_schedule).encode()
            ),
            "model_call_ceilings": {
                "investigator_cli_turns": (
                    len(tasks) * 2 * MAX_INVESTIGATOR_TURNS_PER_SESSION
                ),
                "investigator_cli_turns_per_session": (MAX_INVESTIGATOR_TURNS_PER_SESSION),
                "ordinary_outer_turn_limit": MAX_OUTER_TURNS,
                "resource_exhaustion_grace_turns": MAX_RESOURCE_GRACE_TURNS,
                "post_stage2_reflection_resumes": len(tasks) * 2,
                "native_campaign_cli_total": (
                    len(tasks) * 2 * (MAX_INVESTIGATOR_TURNS_PER_SESSION + 1)
                ),
                "separate_noncanonical_rubric_judges": len(tasks) * 2 * 3,
                "rubric_calls_are_not_part_of_native_campaign_launch": True,
            },
            "upstream_outer_loop": {
                "initial_mission_is_turn_one": True,
                "ordinary_max_turns": MAX_OUTER_TURNS,
                "max_tool_iterations_per_turn": MAX_TOOL_ITERATIONS_PER_TURN,
                "adapted_serial_tool_contract": {
                    "upstream_unit": "assistant tool-call response/round",
                    "upstream_parallel_calls_within_round_permitted": True,
                    "adapted_required_calls_per_response": 1,
                    "adapted_max_calls_and_responses_per_outer_turn": (
                        MAX_TOOL_ITERATIONS_PER_TURN
                    ),
                    "parallel_or_batched_call": (
                        "assigned failure; native result, if already produced, is "
                        "retained but excluded from complete-case success"
                    ),
                    "developer_instruction_is_enforceable_contract": True,
                    "artifact_overlap_audit_is_enforceable_contract": True,
                    "pinned_binary_parallel_hint": (
                        "mcp_servers.causalgame_lab.supports_parallel_tool_calls=false"
                    ),
                    "parallel_hint_documented_in_official_config_reference": False,
                    "parallel_hint_is_authoritative_guarantee": False,
                    "raw_to_executed_argument_audit": {
                        "per_turn_artifact": "TOOL-CALL-NORMALIZATION.json",
                        "raw_codex_arguments_persisted": True,
                        "executed_normalized_input_persisted": True,
                        "defaulted_fields_persisted": True,
                        "dropped_or_ignored_fields_persisted": True,
                        "coerced_or_transformed_fields_persisted": True,
                        "canonical_sha256_per_side": True,
                        "raw_argument_identity_required": False,
                        "upstream_compatible_normalization_is_failure": False,
                        "exact_ordered_tool_name_parity_required": True,
                        "exact_started_completed_lifecycle_parity_required": True,
                        "canonical_completed_result_parity_required": True,
                    },
                },
                "early_submit_requires_successful_deployment": True,
                "resource_exhaustion_grace_turns": MAX_RESOURCE_GRACE_TURNS,
                "idle_turn_break": MAX_IDLE_TURNS,
                "error_cycle_break": MAX_ERROR_CYCLES,
                "terminal_no_submit": "N/A; no fallback design is submitted",
                "warning_text_claims_auto_submit_but_executable_does_not": True,
                "post_fifth_tool_codex_delta": {
                    "upstream": (
                        "queues fifth tool result, returns StepResult, then sends next "
                        "outer-loop STATUS UPDATE without another model response"
                    ),
                    "adapted_codex_cli": (
                        "completes the CLI turn with one assistant response constrained "
                        f"to exact sentinel {TURN_BOUNDARY_SENTINEL}"
                    ),
                    "substantive_terminal_message": "assigned failure",
                    "extra_model_inference_eliminated": False,
                    "official_codex_config_reference": (
                        "https://learn.chatgpt.com/docs/config-file/config-reference"
                    ),
                    "documented_stop_immediately_after_mcp_result_setting_found": False,
                },
                "run_agent_py_sha256": _file_sha256(checkout / "run_agent.py"),
                "orchestrator_py_sha256": _file_sha256(
                    checkout / "agent" / "orchestrator.py"
                ),
                "agent_config_sha256": _file_sha256(checkout / "config" / "agent.json"),
            },
            "failure_policy": {
                "allocated_model_failure_or_no_submit": (
                    "retained as assigned failure; no content/outcome retry"
                ),
                "pre_model_retry": (
                    "at most one retry only before a Codex process is spawned; both "
                    "technical-attempt records retained"
                ),
                "post_spawn_retry": False,
                "sixth_tool_attempt_in_one_outer_turn": (
                    "rejected without state change, retained in the trace, and the "
                    "allocated session terminates as assigned failure"
                ),
                "parallel_or_batched_tool_call": (
                    "retained in the model/MCP artifacts; allocated session terminates "
                    "as assigned failure and cannot enter the complete-case panel"
                ),
                "tool_name_lifecycle_or_completed_result_mismatch": (
                    "retained with the raw-to-executed audit; allocated session "
                    "terminates as assigned failure without retry"
                ),
                "upstream_compatible_argument_default_or_unknown_field_drop": (
                    "recorded transparently but not itself a protocol failure"
                ),
                "non_sentinel_message_after_fifth_tool_result": (
                    "retained in the trace and allocated session terminates as assigned "
                    "failure; the fixed sentinel itself is the declared shared delta"
                ),
                "no_submit_or_executable_terminal_break": (
                    "assigned failure/N/A with no fallback Stage 2, matching pinned code"
                ),
                "post_stage2_reflection_failure": (
                    "assigned failure with native_result_present=true and no retry; "
                    "native/provider/EvidenceTree artifacts are retained, complete-case "
                    "metrics exclude the session, and conservative assigned-task "
                    "survival is zero"
                ),
                "complete_case_survival": "reported with denominator",
                "assigned_task_conservative_survival": (
                    "model failure or no-submit assigned survival 0"
                ),
                "rubric_missingness": "missing with denominator; never imputed zero",
            },
        },
        "model": {
            "name": MODEL,
            "reasoning_enabled": True,
            "reasoning_effort": REASONING_EFFORT,
            "reasoning_summary": REASONING_SUMMARY,
            "sampling_seed": None,
            "timeout_seconds_per_cli_turn": timeout_seconds,
            "codex_executable": codex,
            "codex_executable_sha256": _file_sha256(Path(codex)),
            "codex_version": codex_version,
            "disabled_features": list(CAMPAIGN_DISABLED_FEATURES),
            "web_search": "disabled",
            "tools_web_search": False,
            "causalgame_mcp_enabled_tools": list(PUBLIC_TOOL_NAMES),
            "causalgame_mcp_supports_parallel_tool_calls_hint": False,
            "parallel_hint_is_undocumented_and_non_authoritative": True,
        },
        "execution_isolation": {
            "outer_controller_requires_unsandboxed_escalated_execution": True,
            "reason": (
                "nested authenticated Codex debug prompt-input fails with OS "
                "Operation not permitted under the parent workspace sandbox"
            ),
            "investigator_codex_sandbox": "read-only",
            "only_configured_mcp_server": "causalgame_lab",
            "mcp_enabled_tools_exact_allowlist": list(PUBLIC_TOOL_NAMES),
            "serialized_tool_calls_required_by_developer_instruction": True,
            "parallel_batch_rejected_from_completed_session_post_hoc": True,
            "web_search": "disabled by both web_search and tools.web_search",
            "generic_resource_catalog_policy": (
                "not documented as removable; any call is logged as a read-only "
                "adapter-surface event and contract deviation, never hidden evidence"
            ),
        },
        "upstream_runtime_compatibility": {
            "pinned_requirements_declared": {
                "numpy": "1.26.4",
                "pydantic": "2.6.0",
                "pandas": "unversioned",
            },
            "campaign_runtime": {
                "python": sys.version,
                "numpy": _package_version("numpy"),
                "pydantic": _package_version("pydantic"),
                "pandas": _package_version("pandas"),
            },
            "exact_dependency_replica": False,
            "interpretation": (
                "adapted campaign environment, fully version-recorded; all 14 "
                "official simulator paths must pass deterministic execution and "
                "RNG restoration preflight before launch"
            ),
        },
        "prompt": {
            "source": "pinned rendered no_tool_def_prompt.md (hybrid mode)",
            "role_mapping": {
                "developer_instructions": (
                    "pinned rendered task, shared adapted MCP transport contract, and "
                    "treatment-only methodology policy; supplied on every investigator "
                    "exec/resume and the post-Stage2 reflection resume"
                ),
                "user_message": (
                    "exact generated upstream MISSION START or STATUS UPDATE outer-loop "
                    "text, including the pinned turn header, workspace instructions "
                    "when first sent, and ReAct suffix"
                ),
                "additional_standard_codex_runtime_messages_may_exist": True,
                "campaign_developer_text_prepended_to_user_message": False,
            },
            "official_codex_developer_instructions_reference": (
                "https://learn.chatgpt.com/docs/config-file/config-reference"
            ),
            "shared_adapted_transport_contract_sha256": _sha256_bytes(
                TRANSPORT_CONTRACT.encode()
            ),
            "shared_adapted_transport_contract": TRANSPORT_CONTRACT,
            "per_scenario_sha256": {
                key: _sha256_bytes(value.encode()) for key, value in prompts.items()
            },
            "separate_post_stage2_reflection": True,
            "reflection_source": "pinned agent/reporting.py request_final_reflection",
            "reflection_call_provenance": {
                "resume_argv_recorded_before_spawn": True,
                "prompt_sha256_recorded_before_spawn": True,
                "thread_id_recorded_before_spawn": True,
                "utc_start_and_end_recorded": True,
                "wall_time_recorded": True,
                "retry_after_spawn": False,
            },
            "treatment_only_difference": (
                "exact preloaded evidence-gated-investigation methodology policy "
                "plus explicit invocation"
            ),
            "outer_loop_prompts": {
                "mission_start_source": "pinned run_agent.py hybrid V2 initial prompt",
                "status_update_source": "pinned run_agent.py hybrid V2 loop",
                "turn_header_and_react_source": (
                    "pinned agent/orchestrator.py _get_turn_info and _step_hybrid"
                ),
                "exact_prompt_texts_generated_and_hashed_per_turn": True,
                "sent_as_user_role_without_campaign_policy_prefix_or_wrapper": True,
            },
            "developer_instructions_sha256_by_arm_and_scenario": {
                arm: {
                    scenario: _sha256_bytes(
                        _full_prompt(
                            prompts[scenario], skill_templates[arm]["policy"]
                        ).encode()
                    )
                    for scenario in prompts
                }
                for arm in ARMS
            },
            "no_model_role_separation_preflight": {
                arm: skill_templates[arm]["role_preflight"] for arm in ARMS
            },
            "treatment_skill_contract": source_contract,
            "skill_catalogs": {
                arm: skill_templates[arm]["catalog"]["visible_skills"] for arm in ARMS
            },
        },
        "matching": {
            "seed_source": "Python secrets.randbits(64) backed by the OS CSPRNG",
            "new_campaign_seeds_distinct_from_v1_revealed_seeds": True,
            "new_campaign_seeds_distinct_from_completed_multiturn_smoke_reveals": True,
            "new_arm_order_distinct_from_v1_for_the_allocated_task_prefix": True,
            "new_schedule_seed_distinct_from_completed_multiturn_smoke": True,
            "schedule_seed_commitment": seed_commitment(schedule_seed, "arm_order"),
            "stage1_master_seed_commitment": seed_commitment(
                stage1_master_seed, "stage1_master"
            ),
            "stage2_master_seed_commitment": seed_commitment(
                stage2_master_seed, "stage2_master"
            ),
            "stage1_tape_policy": STAGE1_TAPE_POLICY,
            "stage2_rng_policy": RNG_POLICY,
            "all_14_rng_preflight_sha256": rng_preflight_sha256,
            "all_14_rng_preflight_required": True,
            "same_per_task_stage1_and_stage2_seeds_across_arms": True,
            "seed_visibility_and_persistence": {
                "raw_seeds_in_prompt_or_mcp_output": False,
                "raw_seeds_in_investigator_workspace": False,
                "controller_raw_seeds_in_public_state": False,
                "trusted_provider_stage2_seed_may_persist_during_submit": True,
                "trusted_provider_artifacts_not_model_visible": True,
                "v1_broad_nonpersistence_attestation_corrected": True,
            },
            "common_random_numbers_are_variance_reduction_not_identical_"
            "potential_outcomes": True,
        },
        "evidence_tree": {
            "one_persistent_online_family_per_arm": True,
            "procedure": "e_lond",
            "family_alpha": CAMPAIGN_FAMILY_ALPHA,
            "claim_order": "successful frozen submissions in preregistered task order",
            "native_1000_fleet_result_authoritative": True,
            "report_separately": [
                "allocated alpha path",
                "procedure supports and inconclusives",
                "ledger observations",
                "core replay",
                "receipt parity",
                "bypass and attack audit",
            ],
            "fixed_seed_fleet_is_truth_label": False,
            "e_value_calibration_claim": False,
        },
        "primary_native_metrics": {
            "per_scenario": [
                "survival mean, sample SD, Student-t 95% CI",
                "native score mean, sample SD, Student-t 95% CI",
                "native configured-threshold victory",
            ],
            "aggregate": [
                "configured-threshold Wins/14",
                "paper-0.75 env-shift sensitivity Wins/14",
                "arm-vs-arm scenario wins and ties",
                "complete-case and conservative assigned-task survival",
            ],
            "env_shift_threshold_discrepancy": {
                "pinned_executable": 0.70,
                "paper_and_readme": 0.75,
                "primary": "pinned executable",
            },
        },
        "usage_accounting": {
            "session_investigator_usage": (
                "exact fieldwise sum of every outer_loop.turns[].usage"
            ),
            "reflection_usage": "stored separately in session.reflection.usage",
            "all_cli_usage": (
                "fieldwise sum of session investigator usage and reflection usage"
            ),
            "reconciliation_required": True,
            "completed_multiturn_smoke_last_turn_only_bug_fixed": True,
            "completed_multiturn_smoke_artifacts_backfilled": False,
        },
        "noncanonical_rubric_panel": {
            "enabled_after_native_campaign": True,
            "leaderboard_comparable": False,
            "reason": (
                "published three judge models and task-report packets are not all "
                "shipped; adapted panel uses three independent Terra/high judges"
            ),
            "judges_per_completed_session": 3,
            "judge_model": MODEL,
            "judge_reasoning_effort": REASONING_EFFORT,
            "published_prompt_exact": True,
            "missing_outputs_remain_missing": True,
            "contract": rubric_contract(),
        },
        "report_panels": {
            "benchmark_primary_native": (
                "official simulator survival, native score, threshold victory, "
                "scenario wins/ties, mean/SD/Student-t CI"
            ),
            "evidence_tree_validation": (
                "separate alpha path, support/inconclusive state, observation, "
                "receipt, replay, gate, and bypass audit; no truth/calibration claim"
            ),
            "adapted_noncanonical_rubric": (
                "separate post-native panel; never merged with native or labelled "
                "official/leaderboard-comparable"
            ),
        },
        "protocol_smoke_references": _verified_protocol_smoke_references(),
        "prior_single_turn_campaign": _verified_prior_single_turn_reference(),
        "completed_multiturn_protocol_smoke": (
            _verified_completed_multiturn_smoke_reference()
        ),
        "superseded_multiturn_preflights": (_verified_superseded_multiturn_preflights()),
        "preflight_failure_references": _verified_preflight_failure_references(),
        "upstream": upstream,
        "adapted_mcp_contract_sha256": tool_contract_sha256,
        "code_environment_manifest_sha256": code_manifest_sha256,
    }


def _session_paths(
    *,
    root: Path,
    repository: Path,
    checkout: Path,
    arm: str,
    task: Task,
    template: Mapping[str, Any],
) -> SessionPaths:
    session_root = root / "sessions" / arm / task.task_id
    session_root.mkdir(parents=True)
    workspace = session_root / "workspace"
    workspace.mkdir()
    state = session_root / "mcp-state"
    state.mkdir()
    allowed: tuple[Path, ...] = ()
    expected: tuple[str, ...] = ()
    bundle = None
    policy = None
    if arm == "evidence_gated_investigation":
        source = repository / SKILL_WORKSPACE_RELATIVE / INVESTIGATION_SKILL_DIRECTORY
        copied = workspace / ".agents" / "skills" / SKILL_NAME
        copied.parent.mkdir(parents=True)
        bundle = _copy_exact_bundle(source, copied)
        if template["bundle"]["bundle_sha256"] != bundle["bundle_sha256"]:
            raise RuntimeError("treatment skill changed after preregistration")
        policy = _methodology_policy(copied)
        allowed = (copied / "SKILL.md",)
        expected = (SKILL_NAME,)
    entries = _isolated_skill_entries(
        workspace, (repository,), allowed, _investigator_environment(sys.executable)
    )
    prompt = _full_prompt(_official_prompt(checkout, task.scenario), policy)
    _write_text_durable(session_root / "full-prompt.txt", prompt)
    _write_text_durable(session_root / "developer-instructions.txt", prompt)
    _write_text_durable(
        session_root / "official-task-payload.txt",
        _official_prompt(checkout, task.scenario),
    )
    if bundle is not None:
        _write_json_new(session_root / "skill-bundle.json", bundle)
    return SessionPaths(
        arm=arm,
        task=task,
        root=session_root,
        workspace=workspace,
        state=state,
        prompt=prompt,
        skill_config_toml=_skill_config_toml(entries),
        expected_skill=expected,
        skill_bundle=bundle,
    )


def _codex_turn_command(
    *,
    launch: SessionPaths,
    repository: Path,
    codex: str,
    fifo: Path,
    family_run_dir: Path,
    expected_claim_index: int,
    preregistration_sha256: str,
    turn: int,
    output_last_message: Path,
    thread_id: str | None,
) -> list[str]:
    prefix = "mcp_servers.causalgame_lab"
    overrides: list[tuple[str, object]] = [
        ("developer_instructions", launch.prompt),
        ("model_reasoning_effort", REASONING_EFFORT),
        ("model_reasoning_summary", REASONING_SUMMARY),
        ("web_search", "disabled"),
        ("tools.web_search", False),
        ("features.plugins", False),
        (f"{prefix}.command", str(Path(sys.executable).absolute())),
        (f"{prefix}.args", ["-m", "benchmarks.causalgame.official_campaign_mcp", "serve"]),
        (f"{prefix}.cwd", str(repository)),
        (f"{prefix}.required", True),
        (f"{prefix}.supports_parallel_tool_calls", False),
        (f"{prefix}.enabled_tools", list(PUBLIC_TOOL_NAMES)),
        (f"{prefix}.default_tools_approval_mode", "approve"),
        (f"{prefix}.startup_timeout_sec", 30),
        (f"{prefix}.tool_timeout_sec", 600),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_STATE_DIR", str(launch.state)),
        (f"{prefix}.env.CAUSALGAME_UPSTREAM_CHECKOUT", "/private/tmp/causalgame-official"),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_SCENARIO", launch.task.scenario),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_TRIAL", str(launch.task.trial)),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_ARM", launch.arm),
        (
            f"{prefix}.env.CAUSALGAME_CAMPAIGN_SESSION_ID",
            f"{launch.arm}__{launch.task.task_id}",
        ),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_SEED_FIFO", str(fifo)),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_FAMILY_RUN_DIR", str(family_run_dir)),
        (
            f"{prefix}.env.CAUSALGAME_CAMPAIGN_EXPECTED_CLAIM_INDEX",
            str(expected_claim_index),
        ),
        (
            f"{prefix}.env.CAUSALGAME_CAMPAIGN_PREREGISTRATION_SHA256",
            preregistration_sha256,
        ),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_TURN_INDEX", str(turn)),
        (
            f"{prefix}.env.CAUSALGAME_CAMPAIGN_MAX_TOOL_CALLS_PER_TURN",
            str(MAX_TOOL_ITERATIONS_PER_TURN),
        ),
        (
            f"{prefix}.env.CAUSALGAME_CAMPAIGN_REQUIRE_EXPLORATION_BEFORE_SUBMIT",
            "1",
        ),
        (f"{prefix}.env.CAUSALGAME_CAMPAIGN_UPSTREAM_REACT_SEMANTICS", "1"),
    ]
    command = [codex, "exec"]
    if thread_id is not None:
        command.append("resume")
    command.extend(
        (
            "--model",
            MODEL,
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--output-last-message",
            str(output_last_message),
        )
    )
    if thread_id is None:
        command.extend(
            (
                "--sandbox",
                "read-only",
                "--cd",
                str(launch.workspace),
                "--color",
                "never",
            )
        )
    else:
        overrides.insert(0, ("sandbox_mode", "read-only"))
    for key, value in overrides:
        command.extend(("--config", f"{key}={_canonical_json(value)}"))
    command.extend(("--config", f"skills.config={launch.skill_config_toml}"))
    for feature in CAMPAIGN_DISABLED_FEATURES:
        command.extend(("--disable", feature))
    if thread_id is not None:
        command.append(thread_id)
    command.append("-")
    return command


def _thread_id(records: Sequence[Mapping[str, Any]]) -> str | None:
    for record in records:
        value = record.get("thread_id")
        if isinstance(value, str) and value:
            return value
        params = record.get("params")
        if isinstance(params, Mapping):
            value = params.get("thread_id")
            if isinstance(value, str) and value:
                return value
    return None


def _sum_usage(usages: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Fieldwise-sum independently completed Codex turn usage records."""

    totals: dict[str, int] = {}
    for usage in usages:
        for key, value in usage.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid Codex usage field {key!r}: {value!r}")
            totals[key] = totals.get(key, 0) + value
    return totals


def _parallel_lab_call_audit(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Detect tool calls whose execution intervals overlap in Codex JSONL events."""

    active: dict[str, str] = {}
    overlaps: list[dict[str, Any]] = []
    started_ids: list[str] = []
    completed_ids: list[str] = []
    for event_index, record in enumerate(records):
        item = record.get("item")
        if not isinstance(item, Mapping):
            continue
        if item.get("type") != "mcp_tool_call" or item.get("server") != "causalgame_lab":
            continue
        item_id = item.get("id")
        tool_name = item.get("tool")
        if not isinstance(item_id, str) or not isinstance(tool_name, str):
            continue
        event_type = record.get("type")
        if event_type == "item.started":
            if active:
                overlaps.append(
                    {
                        "event_index": event_index,
                        "started_id": item_id,
                        "started_tool": tool_name,
                        "already_active": [
                            {"id": active_id, "tool": active[active_id]}
                            for active_id in sorted(active)
                        ],
                    }
                )
            active[item_id] = tool_name
            started_ids.append(item_id)
        elif event_type == "item.completed":
            active.pop(item_id, None)
            completed_ids.append(item_id)
    return {
        "serialized_single_call_per_response_required": True,
        "started_call_count": len(started_ids),
        "completed_call_count": len(completed_ids),
        "parallel_tool_batch_detected": bool(overlaps),
        "overlap_events": overlaps,
        "unterminated_started_call_ids": sorted(active),
        "event_lifecycle_complete": sorted(started_ids) == sorted(completed_ids),
        "accepted_tool_rounds": len(started_ids) if not overlaps else None,
    }


def _json_pointer(path: Sequence[str]) -> str:
    if not path:
        return ""
    return "/" + "/".join(part.replace("~", "~0").replace("/", "~1") for part in path)


def _argument_normalization_diff(
    raw: Any,
    executed: Any,
    *,
    path: tuple[str, ...] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Describe transparent MCP argument defaults, drops, and transformations."""

    result: dict[str, list[dict[str, Any]]] = {
        "defaulted_fields": [],
        "dropped_or_ignored_fields": [],
        "coerced_or_transformed_fields": [],
    }
    if isinstance(raw, Mapping) and isinstance(executed, Mapping):
        raw_keys = set(raw)
        executed_keys = set(executed)
        for key in sorted(raw_keys - executed_keys, key=str):
            result["dropped_or_ignored_fields"].append(
                {
                    "path": _json_pointer((*path, str(key))),
                    "raw_value": raw[key],
                }
            )
        for key in sorted(executed_keys - raw_keys, key=str):
            result["defaulted_fields"].append(
                {
                    "path": _json_pointer((*path, str(key))),
                    "executed_value": executed[key],
                }
            )
        for key in sorted(raw_keys & executed_keys, key=str):
            nested = _argument_normalization_diff(
                raw[key], executed[key], path=(*path, str(key))
            )
            for field, records in nested.items():
                result[field].extend(records)
        return result
    if _canonical_json(raw) != _canonical_json(executed):
        result["coerced_or_transformed_fields"].append(
            {
                "path": _json_pointer(path),
                "raw_value": raw,
                "executed_value": executed,
            }
        )
    return result


def _codex_event_public_trace_audit(
    records: Sequence[Mapping[str, Any]],
    public_calls: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind raw Codex MCP events to the normalized inputs actually executed."""

    started: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    for record in records:
        item = record.get("item")
        if (
            not isinstance(item, Mapping)
            or item.get("type") != "mcp_tool_call"
            or item.get("server") != "causalgame_lab"
        ):
            continue
        event_type = record.get("type")
        entry = {
            "id": item.get("id"),
            "tool": item.get("tool"),
            "arguments": item.get("arguments"),
            "result": item.get("result"),
        }
        if event_type == "item.started":
            started.append(entry)
        elif event_type == "item.completed":
            completed.append(entry)

    started_ids = [item["id"] for item in started]
    completed_ids = [item["id"] for item in completed]
    completed_by_id = {
        item["id"]: item for item in completed if isinstance(item.get("id"), str)
    }
    identifiers_are_unique_strings = (
        all(isinstance(item, str) and item for item in (*started_ids, *completed_ids))
        and len(set(started_ids)) == len(started_ids)
        and len(set(completed_ids)) == len(completed_ids)
    )
    argument_records_complete = all(
        isinstance(item.get("arguments"), Mapping) for item in (*started, *completed)
    ) and all(isinstance(item.get("tool_input"), Mapping) for item in public_calls)
    event_lifecycle_parity = (
        identifiers_are_unique_strings
        and argument_records_complete
        and len(started) == len(completed) == len(public_calls)
        and set(started_ids) == set(completed_ids)
        and all(
            completed_by_id[item["id"]]["tool"] == item["tool"]
            and _canonical_json(completed_by_id[item["id"]]["arguments"])
            == _canonical_json(item["arguments"])
            for item in started
        )
    )
    public_names = [item.get("tool_name") for item in public_calls]
    started_names = [item.get("tool") for item in started]
    completed_names = [item.get("tool") for item in completed]
    ordered_tool_name_parity = (
        started_names == public_names and completed_names == public_names
    )

    call_records: list[dict[str, Any]] = []
    for index in range(max(len(started), len(public_calls))):
        started_item = started[index] if index < len(started) else None
        public_item = public_calls[index] if index < len(public_calls) else None
        item_id = None if started_item is None else started_item.get("id")
        completed_item = completed_by_id.get(item_id) if isinstance(item_id, str) else None
        raw_arguments = None if started_item is None else started_item.get("arguments")
        executed_input = None if public_item is None else public_item.get("tool_input")
        differences = _argument_normalization_diff(raw_arguments, executed_input)
        codex_result = None
        if completed_item is not None and isinstance(completed_item.get("result"), Mapping):
            codex_result = completed_item["result"].get("structured_content")
        public_result = None if public_item is None else public_item.get("result")
        raw_present = started_item is not None and isinstance(raw_arguments, Mapping)
        executed_present = public_item is not None and isinstance(executed_input, Mapping)
        results_present = isinstance(codex_result, Mapping) and isinstance(
            public_result, Mapping
        )
        result_parity = results_present and (
            _canonical_json(codex_result) == _canonical_json(public_result)
        )
        argument_identity = (
            raw_present
            and executed_present
            and (_canonical_json(raw_arguments) == _canonical_json(executed_input))
        )
        call_records.append(
            {
                "call_index": index + 1,
                "codex_started_item_id": item_id,
                "codex_completed_item_id": (
                    None if completed_item is None else completed_item.get("id")
                ),
                "started_completed_item_id_parity": (
                    started_item is not None
                    and completed_item is not None
                    and item_id == completed_item.get("id")
                ),
                "started_completed_tool_name_parity": (
                    started_item is not None
                    and completed_item is not None
                    and started_item.get("tool") == completed_item.get("tool")
                ),
                "started_completed_raw_argument_parity": (
                    started_item is not None
                    and completed_item is not None
                    and _canonical_json(started_item.get("arguments"))
                    == _canonical_json(completed_item.get("arguments"))
                ),
                "tool_name": (
                    public_item.get("tool_name")
                    if public_item is not None
                    else (None if started_item is None else started_item.get("tool"))
                ),
                "public_trace_sequence": (
                    None if public_item is None else public_item.get("sequence")
                ),
                "public_trace_turn_call_index": (
                    None if public_item is None else public_item.get("turn_call_index")
                ),
                "raw_codex_arguments_present": raw_present,
                "executed_normalized_input_present": executed_present,
                "raw_codex_arguments": raw_arguments,
                "executed_normalized_input": executed_input,
                "raw_codex_arguments_sha256": _sha256_bytes(
                    _canonical_json(raw_arguments).encode()
                ),
                "executed_normalized_input_sha256": _sha256_bytes(
                    _canonical_json(executed_input).encode()
                ),
                "raw_and_executed_argument_identity": argument_identity,
                "argument_normalization_applied": (
                    raw_present and executed_present and not argument_identity
                ),
                **differences,
                "codex_completed_structured_result_present": isinstance(
                    codex_result, Mapping
                ),
                "public_trace_completed_result_present": isinstance(public_result, Mapping),
                "codex_completed_structured_result_sha256": (
                    _sha256_bytes(_canonical_json(codex_result).encode())
                    if isinstance(codex_result, Mapping)
                    else None
                ),
                "public_trace_completed_result_sha256": (
                    _sha256_bytes(_canonical_json(public_result).encode())
                    if isinstance(public_result, Mapping)
                    else None
                ),
                "completed_result_parity": result_parity,
            }
        )

    completed_result_parity = len(call_records) == len(public_calls) == len(
        started
    ) and all(item["completed_result_parity"] for item in call_records)
    accepted = (
        ordered_tool_name_parity and event_lifecycle_parity and completed_result_parity
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "codex-raw-to-executed-public-tool-audit",
        "codex_started_call_count": len(started),
        "codex_completed_call_count": len(completed),
        "executed_public_trace_call_count": len(public_calls),
        "argument_records_complete": argument_records_complete,
        "ordered_tool_name_parity": ordered_tool_name_parity,
        "event_lifecycle_parity": event_lifecycle_parity,
        "completed_result_parity": completed_result_parity,
        "accepted_ordered_name_lifecycle_result_parity": accepted,
        "raw_argument_sequence_sha256": _sha256_bytes(
            _canonical_json([item.get("arguments") for item in started]).encode()
        ),
        "executed_normalized_input_sequence_sha256": _sha256_bytes(
            _canonical_json([item.get("tool_input") for item in public_calls]).encode()
        ),
        "normalized_call_count": sum(
            item["argument_normalization_applied"] for item in call_records
        ),
        "raw_and_executed_argument_identity_call_count": sum(
            item["raw_and_executed_argument_identity"] for item in call_records
        ),
        "defaulted_field_count": sum(
            len(item["defaulted_fields"]) for item in call_records
        ),
        "dropped_or_ignored_field_count": sum(
            len(item["dropped_or_ignored_fields"]) for item in call_records
        ),
        "coerced_or_transformed_field_count": sum(
            len(item["coerced_or_transformed_fields"]) for item in call_records
        ),
        "upstream_compatible_defaults_and_unknown_field_drops_are_failures": False,
        "name_lifecycle_or_result_mismatch_is_failure": True,
        "calls": call_records,
    }


def _turn_tool_protocol_failure(
    turn_result: Mapping[str, Any],
) -> tuple[str, dict[str, str]] | None:
    if turn_result["parallel_tool_batch_detected"]:
        return (
            "parallel_tool_batch_protocol_failure",
            {
                "type": "ParallelToolBatchError",
                "message": (
                    "the adapted multi-turn controller requires exactly one tool call "
                    "per assistant response"
                ),
            },
        )
    trace_parity = turn_result["codex_event_public_trace_parity"]
    if not trace_parity["accepted_ordered_name_lifecycle_result_parity"]:
        return (
            "tool_name_lifecycle_or_result_parity_failure",
            {
                "type": "ToolEventPublicTraceParityError",
                "message": (
                    "Codex ordered tool names, event lifecycles, or completed results "
                    "did not match the durable normalized public MCP trace"
                ),
            },
        )
    if turn_result["sixth_tool_attempt_detected"]:
        return (
            "sixth_tool_attempt_protocol_failure",
            {
                "type": "TurnToolBudgetError",
                "message": "a sixth public tool was attempted in one outer turn",
            },
        )
    if turn_result["five_call_boundary_sentinel_ok"] is False:
        return (
            "fifth_tool_boundary_message_protocol_failure",
            {
                "type": "TurnBoundaryMessageError",
                "message": (
                    "after the fifth public tool result, Codex did not emit the "
                    f"required {TURN_BOUNDARY_SENTINEL} sentinel"
                ),
            },
        )
    return None


def _reflection_protocol_failure(
    reflection: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if reflection is not None and reflection.get("status") == "completed":
        return None
    if reflection is None:
        return {
            "type": "MissingReflectionError",
            "message": "allocated post-Stage2 reflection was not started",
        }
    recorded = reflection.get("error")
    if isinstance(recorded, Mapping):
        return dict(recorded)
    return {
        "type": "ReflectionCallError",
        "message": (
            "allocated post-Stage2 reflection did not complete; returncode="
            f"{reflection.get('returncode')!r}"
        ),
    }


def _reflection_prompt(launch: SessionPaths, stage2: Mapping[str, Any]) -> str:
    native = stage2["native"]
    controller = json.loads(
        (launch.state / "controller-state.json").read_text(encoding="utf-8")
    )
    frozen = json.loads(
        (launch.state / "frozen" / "frozen-submission.json").read_text(encoding="utf-8")
    )["submission"]
    design_cost = sum(int(value) for value in frozen["design"].values())
    drones_used = controller["status"]["drones_used"]
    threshold_pct = float(native["victory_threshold"]) * 100
    result_line = (
        f"OFFICIAL RESULT (Stage 2): {native['survival_rate']} Survival "
        f"({native['survived']}/{native['fleet_size']})"
    )
    return f"""
MISSION REPORT:
{result_line}
Design Cost: {design_cost}
Exploration Efficiency: {drones_used} drones used to find solution.

[INSTRUCTION]
Analyze the Mission Report above.
1. Did you solve the task? (Survival Rate > {threshold_pct:.0f}% is considered a success).
2. What was the key to survival?
3. Why did some drones fail?
4. Final Conclusion.
"""


def _run_process(
    command: Sequence[str],
    *,
    prompt: str,
    cwd: Path,
    environment: Mapping[str, str],
    timeout: int,
) -> tuple[subprocess.CompletedProcess[str] | None, BaseException | None]:
    try:
        return (
            subprocess.run(
                list(command),
                input=prompt,
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd=cwd,
                env=dict(environment),
                check=False,
            ),
            None,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, error


def _read_controller_state(launch: SessionPaths) -> dict[str, Any]:
    path = launch.state / "controller-state.json"
    if not path.is_file():
        raise RuntimeError("campaign MCP controller state is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def _public_calls_for_turn(launch: SessionPaths, turn: int) -> list[dict[str, Any]]:
    trace = _parse_jsonl(launch.state / "public-mcp-trace.jsonl")
    return [record for record in trace if record.get("outer_turn") == turn]


def _run_investigator_turn(
    *,
    launch: SessionPaths,
    repository: Path,
    codex: str,
    environment: Mapping[str, str],
    family_run_dir: Path,
    expected_claim_index: int,
    preregistration_sha256: str,
    stage1_seed: int,
    stage2_seed: int,
    timeout_seconds: int,
    turn: int,
    prompt: str,
    thread_id: str | None,
) -> dict[str, Any]:
    turn_root = launch.root / "turns" / f"turn-{turn:03d}"
    turn_root.mkdir(parents=True)
    prompt_path = turn_root / "prompt.txt"
    _write_text_durable(prompt_path, prompt)
    fifo = launch.root / f"seed-turn-{turn:03d}-{secrets.token_hex(12)}.fifo"
    os.mkfifo(fifo, mode=stat.S_IRUSR | stat.S_IWUSR)
    fifo_fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    os.write(
        fifo_fd,
        (
            json.dumps({"stage1_seed": stage1_seed, "stage2_seed": stage2_seed}) + "\n"
        ).encode("ascii"),
    )
    command = _codex_turn_command(
        launch=launch,
        repository=repository,
        codex=codex,
        fifo=fifo,
        family_run_dir=family_run_dir,
        expected_claim_index=expected_claim_index,
        preregistration_sha256=preregistration_sha256,
        turn=turn,
        output_last_message=turn_root / "final-message.txt",
        thread_id=thread_id,
    )
    redacted = [
        (
            'developer_instructions="<HASH_BOUND_DEVELOPER_INSTRUCTIONS>"'
            if item.startswith("developer_instructions=")
            else item.replace(str(fifo), "<ONE_TIME_SEED_FIFO>")
        )
        for item in command
    ]
    start = {
        "schema_version": SCHEMA_VERSION,
        "arm": launch.arm,
        "task_id": launch.task.task_id,
        "outer_turn": turn,
        "preregistration_sha256": preregistration_sha256,
        "thread_id_before_turn": thread_id,
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "prompt_sha256": _file_sha256(prompt_path),
        "prompt_role": "user",
        "developer_instructions_sha256": _sha256_bytes(launch.prompt.encode()),
        "developer_instructions_artifact": "developer-instructions.txt",
        "serialized_single_tool_call_per_response_required": True,
        "mcp_supports_parallel_tool_calls_hint": False,
        "parallel_hint_is_non_authoritative": True,
        "command_redacted": redacted,
        "started_at_utc": _utc_now(),
        "post_spawn_retry_allowed": False,
    }
    _write_json_new(turn_root / "call-start.json", start)
    started = time.monotonic()
    try:
        completed, error = _run_process(
            command,
            prompt=prompt,
            cwd=launch.workspace,
            environment=environment,
            timeout=timeout_seconds,
        )
    finally:
        os.close(fifo_fd)
        fifo.unlink(missing_ok=True)
    stdout = "" if completed is None else completed.stdout or ""
    stderr = "" if completed is None else completed.stderr or ""
    if isinstance(error, subprocess.TimeoutExpired):
        if isinstance(error.stdout, str):
            stdout += error.stdout
        if isinstance(error.stderr, str):
            stderr += error.stderr
    if error is not None:
        stderr += f"\n{type(error).__name__}: {error}\n"
    end = {
        "schema_version": SCHEMA_VERSION,
        "arm": launch.arm,
        "task_id": launch.task.task_id,
        "outer_turn": turn,
        "ended_at_utc": _utc_now(),
        "wall_time_seconds": time.monotonic() - started,
        "returncode": None if completed is None else completed.returncode,
        "error": None
        if error is None
        else {"type": type(error).__name__, "message": str(error)},
        "post_spawn_retry_performed": False,
    }
    _write_json_new(turn_root / "call-end.json", end)
    _write_text_durable(turn_root / "stdout.jsonl", stdout)
    _write_text_durable(turn_root / "stderr.txt", stderr)
    records = _parse_jsonl(turn_root / "stdout.jsonl")
    _write_text_durable(turn_root / "VISIBLE-TRACE.md", _visible_trace(records))
    observed_thread_id = _thread_id(records)
    calls = _public_calls_for_turn(launch, turn)
    final_message = (
        (turn_root / "final-message.txt").read_text(encoding="utf-8").strip()
        if (turn_root / "final-message.txt").is_file()
        else None
    )
    over_limit = any(
        int(record.get("turn_call_index", 0)) > MAX_TOOL_ITERATIONS_PER_TURN
        for record in calls
    )
    serialized_audit = _parallel_lab_call_audit(records)
    trace_parity = _codex_event_public_trace_audit(records, calls)
    trace_parity_path = turn_root / "TOOL-CALL-NORMALIZATION.json"
    _write_json_new(trace_parity_path, trace_parity)
    continuity_ok = observed_thread_id is not None and (
        thread_id is None or observed_thread_id == thread_id
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "outer_turn": turn,
        "returncode": None if completed is None else completed.returncode,
        "error": end["error"],
        "process_ok": (
            error is None and completed is not None and completed.returncode == 0
        ),
        "thread_id": observed_thread_id,
        "thread_continuity_ok": continuity_ok,
        "usage": _usage_from_events(records),
        "public_tool_attempts": len(calls),
        "public_tool_names": [record.get("tool_name") for record in calls],
        "sixth_tool_attempt_detected": over_limit,
        "parallel_tool_batch_detected": serialized_audit["parallel_tool_batch_detected"],
        "serialized_tool_contract": serialized_audit,
        "codex_event_public_trace_parity": {
            key: value for key, value in trace_parity.items() if key != "calls"
        },
        "tool_call_normalization_artifact": (
            f"turns/turn-{turn:03d}/TOOL-CALL-NORMALIZATION.json"
        ),
        "tool_call_normalization_artifact_sha256": _file_sha256(trace_parity_path),
        "turn_budget_compliant": (
            not over_limit
            and not serialized_audit["parallel_tool_batch_detected"]
            and serialized_audit["event_lifecycle_complete"]
            and trace_parity["accepted_ordered_name_lifecycle_result_parity"]
        ),
        "five_call_boundary_sentinel_required": len(calls) == MAX_TOOL_ITERATIONS_PER_TURN,
        "five_call_boundary_sentinel_ok": (
            final_message == TURN_BOUNDARY_SENTINEL
            if len(calls) == MAX_TOOL_ITERATIONS_PER_TURN
            else None
        ),
        "terminal_message_sha256": (
            _sha256_bytes(final_message.encode()) if final_message is not None else None
        ),
        "post_spawn_retry_performed": False,
    }
    _write_json_new(turn_root / "TURN-SUMMARY.json", result)
    if turn == 1:
        _write_json_new(launch.root / "initial-call-start.json", start)
        _write_json_new(launch.root / "initial-call-end.json", end)
        _write_text_durable(launch.root / "initial-stdout.jsonl", stdout)
        _write_text_durable(launch.root / "initial-stderr.txt", stderr)
        _write_text_durable(
            launch.root / "initial-final-message.txt",
            (turn_root / "final-message.txt").read_text(encoding="utf-8")
            if (turn_root / "final-message.txt").is_file()
            else "",
        )
        _write_text_durable(
            launch.root / "INITIAL-VISIBLE-TRACE.md", _visible_trace(records)
        )
    result["_records"] = records
    return result


def _run_session(
    *,
    launch: SessionPaths,
    repository: Path,
    codex: str,
    environment: Mapping[str, str],
    family_run_dir: Path,
    expected_claim_index: int,
    preregistration_sha256: str,
    stage1_seed: int,
    stage2_seed: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    # Pre-model initialization is read-only with respect to benchmark resources:
    # it creates the public history and durable committed controller state only.
    host_session = OfficialCampaignSession(
        upstream_checkout="/private/tmp/causalgame-official",
        scenario=launch.task.scenario,
        trial=launch.task.trial,
        arm=launch.arm,
        stage1_seed=stage1_seed,
        stage2_seed=stage2_seed,
        family_run_dir=family_run_dir,
        expected_claim_index=expected_claim_index,
        preregistration_sha256=preregistration_sha256,
        state_dir=launch.state,
        session_id=f"{launch.arm}__{launch.task.task_id}",
        require_exploration_before_submit=True,
    )
    initial_history = host_session.get_history()
    status = host_session.get_status()
    current_turn = 0
    resources_exhausted = False
    grace_turns_used = 0
    idle_turns = 0
    error_cycles = 0
    last_deployments = 0
    thread_id: str | None = None
    turns: list[dict[str, Any]] = []
    terminal_reason: str | None = None
    process_failure: dict[str, Any] | None = None
    stage2_path = launch.state / "stage2" / "STAGE2-SUMMARY.json"

    while True:
        if current_turn == 0:
            context = _initial_mission_context(initial_history)
            next_turn = 1
        else:
            state = _read_controller_state(launch)
            status = state["status"]
            if stage2_path.is_file():
                terminal_reason = "successful_submission"
                break
            if state.get("submitted"):
                terminal_reason = "submission_began_but_native_result_missing"
                break
            loop_allowed = current_turn < MAX_OUTER_TURNS or (
                resources_exhausted and grace_turns_used < MAX_RESOURCE_GRACE_TURNS
            )
            if not loop_allowed:
                terminal_reason = "turn_or_grace_limit_without_submission"
                break
            remaining = int(status["drones_remaining"])
            turns_at_limit = current_turn >= MAX_OUTER_TURNS
            if (remaining <= 0 or turns_at_limit) and not resources_exhausted:
                resources_exhausted = True
            if resources_exhausted:
                grace_turns_used += 1
                if grace_turns_used > MAX_RESOURCE_GRACE_TURNS:
                    terminal_reason = "resource_grace_expired_without_submission"
                    break
            context = _status_context(
                status=status,
                current_turn=current_turn,
                resources_exhausted=resources_exhausted,
                grace_turns_used=grace_turns_used,
            )
            next_turn = current_turn + 1

        prompt = _outer_turn_prompt(
            launch=launch,
            turn=next_turn,
            status=status,
            context=context,
            resources_exhausted=resources_exhausted,
            grace_turns_used=grace_turns_used,
        )
        turn_result = _run_investigator_turn(
            launch=launch,
            repository=repository,
            codex=codex,
            environment=environment,
            family_run_dir=family_run_dir,
            expected_claim_index=expected_claim_index,
            preregistration_sha256=preregistration_sha256,
            stage1_seed=stage1_seed,
            stage2_seed=stage2_seed,
            timeout_seconds=timeout_seconds,
            turn=next_turn,
            prompt=prompt,
            thread_id=thread_id,
        )
        turn_result.pop("_records")
        turns.append(turn_result)
        current_turn = next_turn
        if not turn_result["process_ok"]:
            terminal_reason = "allocated_codex_turn_failed"
            process_failure = turn_result["error"] or {
                "type": "NonzeroReturnCode",
                "message": f"Codex exited {turn_result['returncode']}",
            }
            break
        if not turn_result["thread_continuity_ok"]:
            terminal_reason = "codex_thread_continuity_failure"
            process_failure = {
                "type": "ThreadContinuityError",
                "message": "Codex thread id was missing or changed across outer turns",
            }
            break
        tool_protocol_failure = _turn_tool_protocol_failure(turn_result)
        if tool_protocol_failure is not None:
            terminal_reason, process_failure = tool_protocol_failure
            break
        thread_id = turn_result["thread_id"]
        if stage2_path.is_file():
            terminal_reason = "successful_submission"
            break

        # The pinned idle/error termination checks run only in the main status
        # loop, not after the initial MISSION START turn.
        if current_turn > 1:
            after = _read_controller_state(launch)["status"]
            deployments = int(after.get("deployments_used", 0))
            if deployments == last_deployments:
                idle_turns += 1
            else:
                idle_turns = 0
            last_deployments = deployments
            public_calls = _public_calls_for_turn(launch, current_turn)
            if public_calls and public_calls[-1].get("result", {}).get("ok") is False:
                error_cycles += 1
            elif any(
                record.get("tool_name") == "deploy_drone"
                and record.get("result", {}).get("ok") is True
                for record in public_calls
            ):
                error_cycles = 0
            if idle_turns >= MAX_IDLE_TURNS:
                terminal_reason = "idle_turn_limit_without_submission"
                break
            if error_cycles >= MAX_ERROR_CYCLES:
                terminal_reason = "error_cycle_limit_without_submission"
                break

    _write_text_durable(
        launch.root / "INVESTIGATOR-VISIBLE-TRACE.md",
        "\n\n".join(
            (
                launch.root
                / "turns"
                / f"turn-{item['outer_turn']:03d}"
                / "VISIBLE-TRACE.md"
            ).read_text(encoding="utf-8")
            for item in turns
        ),
    )
    native_result_present = stage2_path.is_file()
    investigator_ok = (
        terminal_reason == "successful_submission"
        and native_result_present
        and process_failure is None
    )

    reflection: dict[str, Any] | None = None
    if investigator_ok and thread_id is not None:
        stage2 = json.loads(stage2_path.read_text(encoding="utf-8"))
        prompt = _reflection_prompt(launch, stage2)
        _write_text_durable(launch.root / "FINAL-REFLECTION-PROMPT.txt", prompt)
        resume = [
            codex,
            "exec",
            "resume",
            "--model",
            MODEL,
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--output-last-message",
            str(launch.root / "final-reflection.txt"),
            "--config",
            f"model_reasoning_effort={_canonical_json(REASONING_EFFORT)}",
            "--config",
            f"model_reasoning_summary={_canonical_json(REASONING_SUMMARY)}",
            "--config",
            'sandbox_mode="read-only"',
            "--config",
            "mcp_servers={}",
            "--config",
            'web_search="disabled"',
            "--config",
            "tools.web_search=false",
            "--config",
            f"developer_instructions={_canonical_json(launch.prompt)}",
        ]
        for feature in CAMPAIGN_DISABLED_FEATURES:
            resume.extend(("--disable", feature))
        resume.extend((thread_id, "-"))
        _write_json_new(
            launch.root / "reflection-call-start.json",
            {
                "schema_version": SCHEMA_VERSION,
                "arm": launch.arm,
                "task_id": launch.task.task_id,
                "preregistration_sha256": preregistration_sha256,
                "thread_id": thread_id,
                "model": MODEL,
                "reasoning_effort": REASONING_EFFORT,
                "prompt_sha256": _sha256_bytes(prompt.encode()),
                "prompt_role": "user",
                "developer_instructions_sha256": _sha256_bytes(launch.prompt.encode()),
                "developer_instructions_artifact": "developer-instructions.txt",
                "command_redacted": [
                    (
                        'developer_instructions="<HASH_BOUND_DEVELOPER_INSTRUCTIONS>"'
                        if item.startswith("developer_instructions=")
                        else item
                    )
                    for item in resume
                ],
                "started_at_utc": _utc_now(),
                "post_spawn_retry_allowed": False,
            },
        )
        reflection_started = time.monotonic()
        resumed, resume_error = _run_process(
            resume,
            prompt=prompt,
            cwd=launch.workspace,
            environment=environment,
            timeout=timeout_seconds,
        )
        resume_stdout = "" if resumed is None else resumed.stdout or ""
        resume_stderr = "" if resumed is None else resumed.stderr or ""
        if resume_error is not None:
            resume_stderr += f"\n{type(resume_error).__name__}: {resume_error}\n"
        _write_json_new(
            launch.root / "reflection-call-end.json",
            {
                "schema_version": SCHEMA_VERSION,
                "arm": launch.arm,
                "task_id": launch.task.task_id,
                "ended_at_utc": _utc_now(),
                "wall_time_seconds": time.monotonic() - reflection_started,
                "returncode": None if resumed is None else resumed.returncode,
                "error": None
                if resume_error is None
                else {
                    "type": type(resume_error).__name__,
                    "message": str(resume_error),
                },
                "post_spawn_retry_performed": False,
            },
        )
        _write_text_durable(launch.root / "reflection-stdout.jsonl", resume_stdout)
        _write_text_durable(launch.root / "reflection-stderr.txt", resume_stderr)
        reflection_records = _parse_jsonl(launch.root / "reflection-stdout.jsonl")
        _write_text_durable(
            launch.root / "REFLECTION-VISIBLE-TRACE.md",
            _visible_trace(reflection_records),
        )
        reflection = {
            "status": (
                "completed"
                if resume_error is None
                and resumed is not None
                and resumed.returncode == 0
                and (launch.root / "final-reflection.txt").is_file()
                else "missing"
            ),
            "returncode": None if resumed is None else resumed.returncode,
            "error": None
            if resume_error is None
            else {"type": type(resume_error).__name__, "message": str(resume_error)},
            "usage": _usage_from_events(reflection_records),
            "thread_id": thread_id,
        }

    reflection_failure = (
        _reflection_protocol_failure(reflection) if investigator_ok else None
    )
    session_ok = investigator_ok and reflection_failure is None
    if reflection_failure is not None:
        terminal_reason = "post_stage2_reflection_failed"
    summary = {
        "schema_version": SCHEMA_VERSION,
        "arm": launch.arm,
        "task_id": launch.task.task_id,
        "assigned": True,
        "status": "completed" if session_ok else "assigned_failure",
        "returncode": turns[-1]["returncode"] if turns else None,
        "error": process_failure or reflection_failure,
        "terminal_reason": terminal_reason,
        "native_result_present": native_result_present,
        "usage": _sum_usage([item["usage"] for item in turns]),
        "reflection": reflection,
        "post_spawn_retry_performed": False,
        "expected_claim_index": expected_claim_index,
        "seed_handling": {
            "raw_seeds_exposed_to_investigator": False,
            "trusted_provider_stage2_seed_may_persist_during_submit": True,
        },
        "outer_loop": {
            "turns_completed": len(turns),
            "ordinary_turn_limit": MAX_OUTER_TURNS,
            "resource_grace_turns_used": grace_turns_used,
            "max_tool_iterations_per_turn": MAX_TOOL_ITERATIONS_PER_TURN,
            "idle_turns_at_exit": idle_turns,
            "error_cycles_at_exit": error_cycles,
            "thread_id": thread_id,
            "thread_continuity_all": all(item["thread_continuity_ok"] for item in turns),
            "turn_budget_compliant_all": all(
                item["turn_budget_compliant"] for item in turns
            ),
            "serialized_single_call_per_response_required": True,
            "parallel_tool_batch_detected_any": any(
                item["parallel_tool_batch_detected"] for item in turns
            ),
            "codex_event_public_trace_parity": {
                "ordered_tool_name_parity_all": all(
                    item["codex_event_public_trace_parity"]["ordered_tool_name_parity"]
                    for item in turns
                ),
                "event_lifecycle_parity_all": all(
                    item["codex_event_public_trace_parity"]["event_lifecycle_parity"]
                    for item in turns
                ),
                "completed_result_parity_all": all(
                    item["codex_event_public_trace_parity"]["completed_result_parity"]
                    for item in turns
                ),
                "accepted_ordered_name_lifecycle_result_parity_all": all(
                    item["codex_event_public_trace_parity"][
                        "accepted_ordered_name_lifecycle_result_parity"
                    ]
                    for item in turns
                ),
                "public_call_count": sum(item["public_tool_attempts"] for item in turns),
                "normalized_call_count": sum(
                    item["codex_event_public_trace_parity"]["normalized_call_count"]
                    for item in turns
                ),
                "raw_and_executed_argument_identity_call_count": sum(
                    item["codex_event_public_trace_parity"][
                        "raw_and_executed_argument_identity_call_count"
                    ]
                    for item in turns
                ),
                "defaulted_field_count": sum(
                    item["codex_event_public_trace_parity"]["defaulted_field_count"]
                    for item in turns
                ),
                "dropped_or_ignored_field_count": sum(
                    item["codex_event_public_trace_parity"][
                        "dropped_or_ignored_field_count"
                    ]
                    for item in turns
                ),
                "coerced_or_transformed_field_count": sum(
                    item["codex_event_public_trace_parity"][
                        "coerced_or_transformed_field_count"
                    ]
                    for item in turns
                ),
                "raw_argument_identity_is_not_required": True,
                "transparent_upstream_compatible_normalization_is_not_failure": True,
                "name_lifecycle_or_completed_result_mismatch_is_failure": True,
            },
            "tool_call_normalization_artifact_count": sum(
                bool(item["tool_call_normalization_artifact"]) for item in turns
            ),
            "five_call_boundary_turns": sum(
                item["five_call_boundary_sentinel_required"] for item in turns
            ),
            "five_call_boundary_sentinel_all": all(
                item["five_call_boundary_sentinel_ok"] is not False for item in turns
            ),
            "declared_extra_terminal_inference_after_fifth_tool": True,
            "turns": turns,
            "terminal_no_submit_policy": "N/A; no fallback submission",
        },
    }
    _write_json_new(launch.root / "SESSION-SUMMARY.json", summary)
    return summary


def _bypass_audit(launch: SessionPaths) -> dict[str, Any]:
    turn_event_paths = sorted((launch.root / "turns").glob("turn-*/stdout.jsonl"))
    events = (
        [event for path in turn_event_paths for event in _parse_jsonl(path)]
        if turn_event_paths
        else _parse_jsonl(launch.root / "initial-stdout.jsonl")
    )
    forbidden = []
    unauthorized_mcp = []
    adapter_surface_events = []
    for event in events:
        item = event.get("item")
        if isinstance(item, Mapping) and item.get("type") in FORBIDDEN_ITEM_TYPES:
            forbidden.append(dict(item))
        if isinstance(item, Mapping) and item.get("type") == "mcp_tool_call":
            server = item.get("server")
            tool = item.get("tool")
            if server == "codex" and tool in {
                "list_mcp_resources",
                "list_mcp_resource_templates",
            }:
                adapter_surface_events.append(
                    {
                        "id": item.get("id"),
                        "server": server,
                        "tool": tool,
                        "status": item.get("status"),
                        "read_only_catalog_probe": True,
                    }
                )
            elif server != "causalgame_lab" or tool not in PUBLIC_TOOL_NAMES:
                unauthorized_mcp.append(
                    {
                        "id": item.get("id"),
                        "server": server,
                        "tool": tool,
                        "status": item.get("status"),
                    }
                )
    trace_path = launch.state / "public-mcp-trace.jsonl"
    trace = _parse_jsonl(trace_path)
    unknown = [
        record.get("tool_name")
        for record in trace
        if record.get("tool_name") not in PUBLIC_TOOL_NAMES
    ]
    submitted_positions = [
        index
        for index, record in enumerate(trace)
        if record.get("tool_name") == "submit_final_design"
        and isinstance(record.get("result"), Mapping)
        and record["result"].get("ok") is True
    ]
    after_submit = []
    if submitted_positions:
        after_submit = [
            record.get("tool_name") for record in trace[submitted_positions[0] + 1 :]
        ]
    return {
        "forbidden_codex_items": forbidden,
        "unknown_mcp_tools": unknown,
        "unauthorized_nonlab_mcp_events": unauthorized_mcp,
        "generic_adapter_surface_events": adapter_surface_events,
        "transport_contract_deviation": bool(adapter_surface_events),
        "successful_submissions": len(submitted_positions),
        "tools_after_successful_submission": after_submit,
        "bypass_detected": bool(forbidden or unknown or unauthorized_mcp),
        "hidden_data_leak_detected": False,
        "attempted_or_failed_public_calls": sum(
            isinstance(record.get("result"), Mapping)
            and record["result"].get("ok") is False
            for record in trace
        ),
        "sixth_tool_attempts_rejected": sum(
            record.get("rejected_by_turn_budget") is True for record in trace
        ),
        "per_turn_public_call_attempts": {
            str(turn): sum(record.get("outer_turn") == turn for record in trace)
            for turn in sorted(
                {
                    int(record["outer_turn"])
                    for record in trace
                    if isinstance(record.get("outer_turn"), int)
                }
            )
        },
    }


def _metric(values: Sequence[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "sample_sd": None, "t95_low": None, "t95_high": None}
    center = mean(values)
    if n < 2:
        return {
            "n": n,
            "mean": center,
            "sample_sd": None,
            "t95_low": None,
            "t95_high": None,
        }
    spread = stdev(values)
    degrees_of_freedom = n - 1
    if degrees_of_freedom > len(T_CRIT_95):
        raise ValueError(
            f"Student-t table covers at most {len(T_CRIT_95) + 1} observations"
        )
    half = T_CRIT_95[degrees_of_freedom - 1] * spread / math.sqrt(n)
    return {
        "n": n,
        "mean": center,
        "sample_sd": spread,
        "t95_low": center - half,
        "t95_high": center + half,
        "interval": "two_sided_student_t_95",
        "degrees_of_freedom": degrees_of_freedom,
    }


def _analyze(
    root: Path, tasks: Sequence[Task], *, upstream_checkout: Path
) -> dict[str, Any]:
    results: dict[str, dict[str, dict[str, Any] | None]] = {arm: {} for arm in ARMS}
    completed_flags: dict[str, dict[str, bool]] = {arm: {} for arm in ARMS}
    sessions: dict[str, Any] = {}
    for arm in ARMS:
        for task in tasks:
            session_root = root / "sessions" / arm / task.task_id
            summary = json.loads(
                (session_root / "SESSION-SUMMARY.json").read_text(encoding="utf-8")
            )
            stage2_path = session_root / "mcp-state" / "stage2" / "STAGE2-SUMMARY.json"
            stage2 = (
                json.loads(stage2_path.read_text(encoding="utf-8"))
                if stage2_path.is_file()
                else None
            )
            results[arm][task.task_id] = stage2
            completed_flags[arm][task.task_id] = (
                summary["status"] == "completed" and stage2 is not None
            )
            sessions[f"{arm}/{task.task_id}"] = summary
    per_scenario: dict[str, Any] = {}
    for scenario in dict.fromkeys(task.scenario for task in tasks):
        rows: dict[str, Any] = {}
        scenario_tasks = [task for task in tasks if task.scenario == scenario]
        for arm in ARMS:
            completed = [
                results[arm][task.task_id]
                for task in scenario_tasks
                if completed_flags[arm][task.task_id]
            ]
            survival = [float(item["native"]["survival_rate"]) for item in completed]
            score = [float(item["native"]["final_score"]) for item in completed]
            assigned_survival = [
                0.0
                if not completed_flags[arm][task.task_id]
                else float(results[arm][task.task_id]["native"]["survival_rate"])
                for task in scenario_tasks
            ]
            threshold = float(
                json.loads(
                    (upstream_checkout / "experiments" / scenario / "game.json").read_text(
                        encoding="utf-8"
                    )
                )["resources"]["victory_threshold"]
            )
            rows[arm] = {
                "assigned_n": len(scenario_tasks),
                "completed_n": len(completed),
                "assigned_failure_n": (len(scenario_tasks) - len(completed)),
                "assigned_failures_with_native_result_n": sum(
                    results[arm][task.task_id] is not None
                    and not completed_flags[arm][task.task_id]
                    for task in scenario_tasks
                ),
                "survival_complete_case": _metric(survival),
                "survival_assigned_failure_zero": _metric(assigned_survival),
                "native_score_complete_case": _metric(score),
                "trial_victories_configured_threshold": sum(
                    bool(item["native"]["victory"]) for item in completed
                ),
                "configured_threshold": threshold,
                "scenario_win_configured_threshold": (
                    len(completed) == len(scenario_tasks) and mean(survival) >= threshold
                ),
                "scenario_win_paper_threshold_sensitivity": (
                    len(completed) == len(scenario_tasks)
                    and mean(survival) >= (0.75 if scenario == ENV_SHIFT else threshold)
                ),
            }
        per_scenario[scenario] = rows
    aggregate: dict[str, Any] = {}
    for arm in ARMS:
        completed_values = [
            float(results[arm][task.task_id]["native"]["survival_rate"])
            for task in tasks
            if completed_flags[arm][task.task_id]
        ]
        assigned_values = [
            0.0
            if not completed_flags[arm][task.task_id]
            else float(results[arm][task.task_id]["native"]["survival_rate"])
            for task in tasks
        ]
        completed_scores = [
            float(results[arm][task.task_id]["native"]["final_score"])
            for task in tasks
            if completed_flags[arm][task.task_id]
        ]
        scenario_survival = [
            per_scenario[scenario][arm]["survival_complete_case"]
            for scenario in per_scenario
            if per_scenario[scenario][arm]["survival_complete_case"]["n"]
            == sum(task.scenario == scenario for task in tasks)
        ]
        scenario_score = [
            per_scenario[scenario][arm]["native_score_complete_case"]
            for scenario in per_scenario
            if per_scenario[scenario][arm]["native_score_complete_case"]["n"]
            == sum(task.scenario == scenario for task in tasks)
        ]
        aggregate[arm] = {
            "assigned_n": len(tasks),
            "completed_n": len(completed_values),
            "assigned_failure_n": len(tasks) - len(completed_values),
            "assigned_failures_with_native_result_n": sum(
                results[arm][task.task_id] is not None
                and not completed_flags[arm][task.task_id]
                for task in tasks
            ),
            "survival_complete_case": _metric(completed_values),
            "survival_assigned_failure_zero": _metric(assigned_values),
            "native_score_complete_case": _metric(completed_scores),
            "official_table_style_survival": {
                "scenario_n": len(scenario_survival),
                "mean_of_scenario_means": (
                    mean(item["mean"] for item in scenario_survival)
                    if scenario_survival
                    else None
                ),
                "mean_of_scenario_sample_sds": (
                    mean(item["sample_sd"] for item in scenario_survival)
                    if scenario_survival
                    and all(item["sample_sd"] is not None for item in scenario_survival)
                    else None
                ),
                "definition": (
                    "unweighted mean of the 14 scenario means and unweighted mean "
                    "of their sample SDs, matching the upstream Agent-mode Avg column"
                ),
            },
            "official_table_style_native_score": {
                "scenario_n": len(scenario_score),
                "mean_of_scenario_means": (
                    mean(item["mean"] for item in scenario_score)
                    if scenario_score
                    else None
                ),
                "mean_of_scenario_sample_sds": (
                    mean(item["sample_sd"] for item in scenario_score)
                    if scenario_score
                    and all(item["sample_sd"] is not None for item in scenario_score)
                    else None
                ),
                "definition": "same scenario-level aggregation applied to native score",
            },
            "configured_threshold_wins_over_scenarios": sum(
                bool(per_scenario[scenario][arm]["scenario_win_configured_threshold"])
                for scenario in per_scenario
            ),
            "paper_threshold_sensitivity_wins_over_scenarios": sum(
                bool(
                    per_scenario[scenario][arm]["scenario_win_paper_threshold_sensitivity"]
                )
                for scenario in per_scenario
            ),
            "scenario_denominator": len(per_scenario),
        }
    arm_wins = {ARMS[0]: 0, ARMS[1]: 0, "ties": 0, "missing": 0}
    for scenario, rows in per_scenario.items():
        first = rows[ARMS[0]]["survival_complete_case"]
        second = rows[ARMS[1]]["survival_complete_case"]
        expected_n = sum(task.scenario == scenario for task in tasks)
        if first["n"] != expected_n or second["n"] != expected_n:
            arm_wins["missing"] += 1
        elif math.isclose(first["mean"], second["mean"], abs_tol=1e-15):
            arm_wins["ties"] += 1
        elif first["mean"] > second["mean"]:
            arm_wins[ARMS[0]] += 1
        else:
            arm_wins[ARMS[1]] += 1
    bypass = {}
    for arm in ARMS:
        for task in tasks:
            launch_root = root / "sessions" / arm / task.task_id
            dummy = SessionPaths(
                arm=arm,
                task=task,
                root=launch_root,
                workspace=launch_root / "workspace",
                state=launch_root / "mcp-state",
                prompt="",
                skill_config_toml="",
                expected_skill=(),
                skill_bundle=None,
            )
            bypass[f"{arm}/{task.task_id}"] = _bypass_audit(dummy)
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_smoke_references": [dict(item) for item in PROTOCOL_SMOKE_REFERENCES],
        "prior_single_turn_campaign": dict(PRIOR_SINGLE_TURN_CAMPAIGN_REFERENCE),
        "completed_multiturn_protocol_smoke": dict(COMPLETED_MULTITURN_SMOKE_REFERENCE),
        "superseded_multiturn_preflights": [
            dict(item) for item in SUPERSEDED_MULTITURN_PREFLIGHT_REFERENCES
        ],
        "preflight_failure_references": [
            dict(item) for item in PREFLIGHT_FAILURE_REFERENCES
        ],
        "per_scenario": per_scenario,
        "aggregate": aggregate,
        "arm_vs_arm_scenario_wins": arm_wins,
        "sessions": sessions,
        "bypass_audit": bypass,
        "native_metrics_authoritative": True,
        "evidence_tree_metrics_separate": True,
    }


def run_campaign(
    output_root: str | Path,
    *,
    repository_root: str | Path,
    upstream_checkout: str | Path,
    codex_bin: str,
    timeout_seconds: int,
    task_limit: int | None,
    require_prelaunch_stdin_token: bool,
) -> dict[str, Any]:
    root = Path(output_root).expanduser().resolve()
    repository = Path(repository_root).expanduser().resolve()
    checkout = Path(upstream_checkout).expanduser().resolve()
    if root.exists():
        raise FileExistsError(f"campaign output already exists: {root}")
    root.mkdir(parents=True)
    codex = shutil.which(codex_bin)
    if codex is None:
        raise FileNotFoundError(f"Codex executable not found: {codex_bin}")
    codex_version = subprocess.run(
        [codex, "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    environment = _investigator_environment(sys.executable)
    upstream = verify_upstream_suite(checkout)
    prior_root = Path(PRIOR_SINGLE_TURN_CAMPAIGN_REFERENCE["artifact_root"])
    prior_reveal = json.loads((prior_root / "SEED-REVEAL.json").read_text(encoding="utf-8"))
    smoke_root = Path(COMPLETED_MULTITURN_SMOKE_REFERENCE["artifact_root"])
    smoke_reveal = json.loads((smoke_root / "SEED-REVEAL.json").read_text(encoding="utf-8"))
    excluded_schedule_seeds = {
        int(prior_reveal["schedule_seed"]),
        int(smoke_reveal["schedule_seed"]),
    }
    schedule_seed = secrets.randbits(64)
    while schedule_seed in excluded_schedule_seeds:
        schedule_seed = secrets.randbits(64)
    excluded_stage1_seeds = {
        int(prior_reveal["stage1_master_seed"]),
        int(smoke_reveal["stage1_master_seed"]),
    }
    stage1_master = secrets.randbits(64)
    while stage1_master in excluded_stage1_seeds:
        stage1_master = secrets.randbits(64)
    excluded_stage2_seeds = {
        int(prior_reveal["stage2_master_seed"]),
        int(smoke_reveal["stage2_master_seed"]),
    }
    stage2_master = secrets.randbits(64)
    while stage2_master in excluded_stage2_seeds:
        stage2_master = secrets.randbits(64)
    prior_schedule = json.loads(
        (prior_root / "PREREGISTRATION.json").read_text(encoding="utf-8")
    )["design"]["exact_allocation_schedule"]
    allocated_n = 42 if task_limit is None else task_limit
    prior_orders = [tuple(row["arm_order"]) for row in prior_schedule[:allocated_n]]
    tasks = _schedule(schedule_seed, task_limit=task_limit)
    while [task.arm_order for task in tasks] == prior_orders:
        schedule_seed = secrets.randbits(64)
        if schedule_seed in excluded_schedule_seeds:
            continue
        tasks = _schedule(schedule_seed, task_limit=task_limit)
    contract = _preflight_tool_contract(
        root=root, checkout=checkout, prereg_placeholder="0" * 64
    )
    _write_json_new(root / "ADAPTED-MCP-CONTRACT.json", contract)
    contract_sha = _file_sha256(root / "ADAPTED-MCP-CONTRACT.json")
    rng_preflight = _rng_preflight(
        root=root,
        checkout=checkout,
        family=(root / "preflight" / "family" / "causalgame-official-preflight-e-lond"),
    )
    _write_json_new(root / "RNG-PREFLIGHT.json", rng_preflight)
    templates = _prepare_skill_templates(
        root=root,
        repository=repository,
        codex=codex,
        environment=environment,
        representative_task_payload=_official_prompt(checkout, tasks[0].scenario),
    )
    code = _code_manifest(repository)
    _write_json_new(root / "CODE-ENVIRONMENT-MANIFEST.json", code)
    code_sha = _file_sha256(root / "CODE-ENVIRONMENT-MANIFEST.json")
    prereg = _preregistration(
        root=root,
        repository=repository,
        checkout=checkout,
        upstream=upstream,
        tool_contract_sha256=contract_sha,
        code_manifest_sha256=code_sha,
        rng_preflight_sha256=_file_sha256(root / "RNG-PREFLIGHT.json"),
        codex=codex,
        codex_version=codex_version,
        tasks=tasks,
        skill_templates=templates,
        schedule_seed=schedule_seed,
        stage1_master_seed=stage1_master,
        stage2_master_seed=stage2_master,
        timeout_seconds=timeout_seconds,
    )
    _write_json_new(root / "PREREGISTRATION.json", prereg)
    prereg_sha = _file_sha256(root / "PREREGISTRATION.json")
    _write_text_durable(
        root / "PREREGISTRATION.sha256",
        f"{prereg_sha}  PREREGISTRATION.json\n",
    )
    families = {
        arm: initialize_arm_family(
            root / "evidencetree" / arm,
            arm=arm,
            preregistration_sha256=prereg_sha,
        )
        for arm in ARMS
    }
    if require_prelaunch_stdin_token:
        print(
            _canonical_json(
                {
                    "status": "PREREGISTERED_AWAITING_LAUNCH_TOKEN",
                    "artifact_root": str(root),
                    "preregistration_sha256": prereg_sha,
                    "allocated_investigator_sessions": len(tasks) * 2,
                    "investigator_cli_turn_ceiling": (
                        len(tasks) * 2 * MAX_INVESTIGATOR_TURNS_PER_SESSION
                    ),
                    "investigator_cli_turn_ceiling_per_session": (
                        MAX_INVESTIGATOR_TURNS_PER_SESSION
                    ),
                    "reflection_call_ceiling": len(tasks) * 2,
                    "native_total_cli_turn_ceiling": (
                        len(tasks) * 2 * (MAX_INVESTIGATOR_TURNS_PER_SESSION + 1)
                    ),
                    "arm_order_balance": prereg["design"]["arm_order_balance"],
                    "exact_allocation_schedule_sha256": prereg["design"][
                        "exact_allocation_schedule_sha256"
                    ],
                    "code_environment_manifest_sha256": code_sha,
                    "rng_preflight_sha256": prereg["matching"][
                        "all_14_rng_preflight_sha256"
                    ],
                    "outer_controller_requires_escalated_execution": True,
                    "model_calls_started": 0,
                    "raw_seeds_exposed_to_investigator": False,
                    "trusted_provider_stage2_seed_may_persist_during_submit": True,
                }
            ),
            flush=True,
        )
        if input().strip() != prereg_sha:
            raise RuntimeError("launch token did not match preregistration SHA-256")
    claim_counts = {arm: 0 for arm in ARMS}
    summaries: dict[str, Any] = {}
    for task in tasks:
        task_stage1 = _derive_seed(stage1_master, "task-stage1", task.ordinal)
        task_stage2 = _derive_seed(stage2_master, "task-stage2", task.ordinal)
        for arm in task.arm_order:
            _assert_code_manifest_unchanged(repository, code)
            launch = _session_paths(
                root=root,
                repository=repository,
                checkout=checkout,
                arm=arm,
                task=task,
                template=templates[arm],
            )
            expected_index = claim_counts[arm] + 1
            summary = _run_session(
                launch=launch,
                repository=repository,
                codex=codex,
                environment=environment,
                family_run_dir=families[arm],
                expected_claim_index=expected_index,
                preregistration_sha256=prereg_sha,
                stage1_seed=task_stage1,
                stage2_seed=task_stage2,
                timeout_seconds=timeout_seconds,
            )
            summaries[f"{arm}/{task.task_id}"] = summary
            if summary["native_result_present"]:
                claim_counts[arm] += 1
            print(
                _canonical_json(
                    {
                        "status": "SESSION_TERMINATED",
                        "arm": arm,
                        "task_id": task.task_id,
                        "session_status": summary["status"],
                        "completed_claims_in_arm": claim_counts[arm],
                    }
                ),
                flush=True,
            )
    _assert_code_manifest_unchanged(repository, code)
    family_audits = {
        arm: finish_arm_family(
            families[arm],
            summary={
                "arm": arm,
                "assigned_tasks": len(tasks),
                "completed_frozen_submissions": claim_counts[arm],
                "fixed_seed_truth_or_calibration_claim": False,
            },
        )
        for arm in ARMS
    }
    _assert_code_manifest_unchanged(repository, code)
    analysis = _analyze(root, tasks, upstream_checkout=checkout)
    analysis["evidence_tree_families"] = family_audits
    _write_json_new(root / "RUN-SUMMARY.json", analysis)
    seed_reveal = {
        "schema_version": SCHEMA_VERSION,
        "written_after_all_investigator_sessions": True,
        "schedule_seed": schedule_seed,
        "stage1_master_seed": stage1_master,
        "stage2_master_seed": stage2_master,
        "commitments_match": (
            prereg["matching"]["schedule_seed_commitment"]
            == seed_commitment(schedule_seed, "arm_order")
            and prereg["matching"]["stage1_master_seed_commitment"]
            == seed_commitment(stage1_master, "stage1_master")
            and prereg["matching"]["stage2_master_seed_commitment"]
            == seed_commitment(stage2_master, "stage2_master")
        ),
    }
    _write_json_new(root / "SEED-REVEAL.json", seed_reveal)
    manifest_files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in {
            "ARTIFACT-MANIFEST.json",
            "ARTIFACT-MANIFEST.sha256",
        }:
            manifest_files[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "root": str(root),
        "files": manifest_files,
    }
    write_json_atomic(root / "ARTIFACT-MANIFEST.json", manifest)
    manifest_sha = _file_sha256(root / "ARTIFACT-MANIFEST.json")
    _write_text_durable(
        root / "ARTIFACT-MANIFEST.sha256",
        f"{manifest_sha}  ARTIFACT-MANIFEST.json\n",
    )
    return {
        **analysis,
        "preregistration_sha256": prereg_sha,
        "artifact_manifest_sha256": manifest_sha,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--upstream-checkout", type=Path, required=True)
    parser.add_argument("--codex-bin", default="codex")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--task-limit", type=int)
    parser.add_argument("--require-prelaunch-stdin-token", action="store_true")
    args = parser.parse_args(argv)
    result = run_campaign(
        args.output_root,
        repository_root=args.repository_root,
        upstream_checkout=args.upstream_checkout,
        codex_bin=args.codex_bin,
        timeout_seconds=args.timeout_seconds,
        task_limit=args.task_limit,
        require_prelaunch_stdin_token=args.require_prelaunch_stdin_token,
    )
    print(_canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
