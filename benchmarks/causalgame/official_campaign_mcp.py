"""Protocol-faithful MCP surface for the pinned 14-scenario CausalGame suite.

The investigator receives the official Stage-1 simulator, public history, public
action space, resource limits, and analysis sandbox.  ``submit_final_design``
first freezes the design and optional prediction, then prepares, activates, and
collects one EvidenceTree verification whose provider delegates to the pinned
official Stage-2 simulator and scorer.  The tool returns only the native public
Stage-2 result, matching the upstream agent loop.  EvidenceTree status, replay,
and receipts remain host artifacts and never replace native benchmark metrics.

The common-random-number controller is indexed by scenario, trial, deployment
call, and drone position.  It improves paired precision but does not assert
identical potential outcomes when different designs induce different simulator
branches.  The same-user MCP process is an experimental harness, not a proof of
process-level capability isolation.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
import random
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.causalgame.adapter import (
    SUPPORTED_SCENARIOS,
    UPSTREAM_ACTION_SPACE_SHA256,
    UPSTREAM_COMMIT,
    UPSTREAM_SUBMIT_METHOD_SHA256,
    CausalGameSubmissionFreezer,
    PinnedActionSpaceBackend,
    provider_evaluation_seed_commitment,
)
from benchmarks.causalgame.official_campaign_gate import (
    CampaignStage2Provider,
    collect_frozen_submission,
)
from evidence_tree.events import write_json_atomic
from evidence_tree.ir import canonical_digest

SCHEMA_VERSION = "evidencetree.causalgame-official-campaign-mcp.v3"
STAGE1_TAPE_POLICY = "sha256_scenario_trial_call_drone_python_random_and_numpy_global_v3"
SEED_COMMITMENT_SCHEME = "causalgame-official-campaign-seed-v1"
PUBLIC_TOOL_NAMES = (
    "get_status",
    "get_history",
    "get_action_space",
    "run_analysis",
    "deploy_drone",
    "submit_final_design",
)
TURN_BOUNDARY_SENTINEL = "WAITING_FOR_STATUS_UPDATE"

_SERVER_INSTRUCTIONS = (
    "This is the public CausalGame Agentic-mode laboratory. Read status, history, "
    "and the action space; use run_analysis for the official restricted pandas/numpy "
    "analysis environment; issue exactly one tool call per assistant response and "
    "never issue parallel/batched calls; use at most five serialized tool calls in "
    "each host-delivered outer-loop turn; spend at most 200 drones in at most 10 "
    "deployments; then call "
    "submit_final_design exactly once after at least one successful deployment. "
    "Submission freezes the design before the "
    "protected 1,000-drone Stage-2 fleet is evaluated. The tool returns the official "
    "native survival result. Hidden SCM state and EvidenceTree internals are never "
    "public tools."
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_commitment(seed: int, purpose: str) -> str:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("campaign seeds must be nonnegative integers")
    return hashlib.sha256(f"{SEED_COMMITMENT_SCHEME}:{purpose}:{seed}".encode()).hexdigest()


def _derive_seed(schedule_seed: int, purpose: str, *indices: int) -> int:
    material = ":".join(
        [
            SEED_COMMITMENT_SCHEME,
            str(schedule_seed),
            purpose,
            *(str(index) for index in indices),
        ]
    )
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")


def _numpy_seed(seed: int, purpose: str) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("campaign seeds must be nonnegative integers")
    material = f"causalgame-campaign-numpy-global-v1:{purpose}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big")


@contextlib.contextmanager
def _temporary_rng_seed(seed: int, purpose: str) -> Iterator[None]:
    previous_random = random.getstate()
    previous_numpy = np.random.get_state()
    random.seed(seed)
    np.random.seed(_numpy_seed(seed, purpose))
    try:
        yield
    finally:
        random.setstate(previous_random)
        np.random.set_state(previous_numpy)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def verify_upstream_suite(checkout: str | Path) -> dict[str, Any]:
    """Fail closed unless the complete official suite is at the pinned commit."""

    root = Path(checkout).expanduser().resolve()
    action_path = root / "api/modules/agent/action_space.py"
    if not action_path.is_file():
        raise FileNotFoundError(f"missing pinned action space: {action_path}")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tracked = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=no",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != UPSTREAM_COMMIT or tracked:
        raise ValueError("CausalGame checkout is not the clean pinned commit")
    if _file_sha256(action_path) != UPSTREAM_ACTION_SPACE_SHA256:
        raise ValueError("pinned CausalGame action-space hash mismatch")
    scenario_files: dict[str, dict[str, str]] = {}
    for scenario in SUPPORTED_SCENARIOS:
        scenario_dir = root / "experiments" / scenario
        game_path = scenario_dir / "game.json"
        actions_path = scenario_dir / "action_space.json"
        prompt_path = scenario_dir / "no_tool_def_prompt.md"
        for path in (game_path, actions_path, prompt_path):
            if not path.is_file():
                raise FileNotFoundError(f"missing official scenario file: {path}")
        scenario_files[scenario] = {
            "game_json_sha256": _file_sha256(game_path),
            "action_space_json_sha256": _file_sha256(actions_path),
            "agentic_prompt_sha256": _file_sha256(prompt_path),
        }
    return {
        "repository": "https://github.com/viewsetting/CausalGame",
        "commit": commit,
        "tracked_worktree_clean": True,
        "action_space_py_sha256": _file_sha256(action_path),
        "submit_method_sha256": UPSTREAM_SUBMIT_METHOD_SHA256,
        "scenarios": scenario_files,
    }


def _official_components(
    checkout: Path,
    scenario: str,
    *,
    analysis_workspace_base: Path,
    session_id: str,
) -> tuple[dict[str, Any], Any, Any, Any, Any, Any]:
    checkout_text = str(checkout)
    if checkout_text not in sys.path:
        sys.path.insert(0, checkout_text)
    registry = importlib.import_module("api.modules.environment.scm_registry")
    agent_module = importlib.import_module("api.modules.agent.action_space")
    loader = importlib.import_module("api.modules.action_space")
    analysis_module = importlib.import_module("agent.sandbox.context")
    workspace_module = importlib.import_module("agent.sandbox.workspace")
    config = _load_json(checkout / "experiments" / scenario / "game.json")
    try:
        scm = registry.get_scm_for_experiment(scenario, config)
    except ValueError:
        # Match AgentSessionManager.create_session exactly.  The pinned upstream
        # intentionally exercises this fallback for
        # deployment_zone_trap_categorical_no_selection_bias (see its backend
        # smoke test), whose behavior is config-driven through the base SCM.
        scm = registry.get_scm_for_experiment("base", config)
    action_space = agent_module.AgentActionSpace(scm, config)
    public_action_space = loader.get_action_space(scenario, force_reload=True)
    workspace = workspace_module.SessionWorkspace(
        session_id,
        base_dir=str(analysis_workspace_base),
    )
    analysis = analysis_module.AnalysisContext(
        data_provider=lambda: {
            "history": action_space._get_history(),
            "status": action_space._get_status(),
        },
        workspace=workspace,
    )
    return config, action_space, public_action_space, agent_module, analysis, workspace


class OfficialCampaignSession:
    """One official scenario/trial with matched Stage 1 and gated Stage 2."""

    def __init__(
        self,
        *,
        upstream_checkout: str | Path,
        scenario: str,
        trial: int,
        arm: str,
        stage1_seed: int,
        stage2_seed: int,
        family_run_dir: str | Path,
        expected_claim_index: int,
        preregistration_sha256: str,
        state_dir: str | Path,
        session_id: str,
        require_exploration_before_submit: bool = False,
    ) -> None:
        if scenario not in SUPPORTED_SCENARIOS:
            raise ValueError(f"unsupported official scenario: {scenario}")
        if trial not in (1, 2, 3):
            raise ValueError("trial must be 1, 2, or 3")
        if (
            isinstance(expected_claim_index, bool)
            or not isinstance(expected_claim_index, int)
            or expected_claim_index < 1
        ):
            raise ValueError("expected_claim_index must be positive")
        if (
            not isinstance(preregistration_sha256, str)
            or len(preregistration_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in preregistration_sha256)
        ):
            raise ValueError("preregistration_sha256 must be a lowercase SHA-256")
        self.upstream_checkout = Path(upstream_checkout).expanduser().resolve()
        self.scenario = scenario
        self.trial = trial
        self.arm = arm
        self.stage1_seed = stage1_seed
        self.stage2_seed = stage2_seed
        self.family_run_dir = Path(family_run_dir).expanduser().resolve()
        self.expected_claim_index = expected_claim_index
        self.preregistration_sha256 = preregistration_sha256
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.require_exploration_before_submit = bool(require_exploration_before_submit)
        state_path = self.state_dir / "controller-state.json"
        prior_state = _load_json(state_path) if state_path.is_file() else None
        self.upstream = verify_upstream_suite(self.upstream_checkout)
        (
            self.config,
            self.action_space,
            self.public_action_space,
            self.agent_module,
            self.analysis,
            self.analysis_workspace,
        ) = _official_components(
            self.upstream_checkout,
            scenario,
            analysis_workspace_base=self.state_dir / "analysis-workspaces",
            session_id=self.session_id,
        )
        self.max_drones = int(self.config["resources"]["total_drone_budget"])
        self.max_deployments = int(self.config["resources"]["stage1_deployment_budget"])
        self.fleet_size = int(self.config["resources"]["stage2_fleet_size"])
        self.victory_threshold = float(self.config["resources"]["victory_threshold"])
        self._lock = threading.RLock()
        self._submitted = False
        self._deployment_records: list[dict[str, Any]] = []
        self._analysis_records: list[dict[str, Any]] = []
        self._restoration_count = 0
        initial_count = int(self.config["resources"].get("initial_observations", 0))
        with _temporary_rng_seed(
            _derive_seed(stage1_seed, "initial_history", trial),
            "initial_history",
        ):
            self.action_space.generate_initial_observations(initial_count)
        self.initial_history_digest = canonical_digest(self.action_space._get_history())
        scenario_pins = self.upstream["scenarios"][scenario]
        self.freezer = CausalGameSubmissionFreezer(
            self.state_dir / "frozen",
            scenario=scenario,
            victory_threshold=self.victory_threshold,
            stage2_fleet_size=self.fleet_size,
            scenario_config_sha256=scenario_pins["game_json_sha256"],
            action_space_config_sha256=scenario_pins["action_space_json_sha256"],
        )
        if prior_state is not None:
            self._restore_state(prior_state)
        self._write_state()

    def _restore_state(self, state: Mapping[str, Any]) -> None:
        """Reconstruct an upstream session by deterministic replay.

        A fresh stdio MCP process is started for every Codex outer-loop turn.
        Raw simulator seeds are delivered again through a one-time FIFO, while
        the durable public deployment transcript is replayed and checked before
        the process serves any tool.  Controller seeds are not written to the
        public state; the trusted Stage-2 provider may persist its evaluation
        seed in provider-only audit artifacts during gated submission.
        """

        if state.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError("durable session state schema mismatch")
        immutable = {
            "session_id": self.session_id,
            "scenario": self.scenario,
            "trial": self.trial,
            "arm": self.arm,
            "family_run_dir": str(self.family_run_dir),
            "expected_claim_index": self.expected_claim_index,
            "preregistration_sha256": self.preregistration_sha256,
        }
        for key, expected in immutable.items():
            if state.get(key) != expected:
                raise RuntimeError(
                    f"durable session state mismatch for {key}: "
                    f"{state.get(key)!r} != {expected!r}"
                )
        if state.get("initial_public_history_digest") != self.initial_history_digest:
            raise RuntimeError("durable initial-history digest failed replay")
        tape = state.get("stage1_tape")
        if (
            not isinstance(tape, Mapping)
            or tape.get("stage1_seed_commitment") != (self.tape["stage1_seed_commitment"])
        ):
            raise RuntimeError("durable Stage-1 seed commitment mismatch")
        if state.get("stage2_seed_commitment") != seed_commitment(
            self.stage2_seed, "stage2_evaluation"
        ):
            raise RuntimeError("durable Stage-2 seed commitment mismatch")
        if state.get("provider_stage2_seed_commitment") != (
            provider_evaluation_seed_commitment(self.stage2_seed)
        ):
            raise RuntimeError("durable provider seed commitment mismatch")
        if state.get("require_exploration_before_submit") is not (
            self.require_exploration_before_submit
        ):
            raise RuntimeError("durable early-submission policy mismatch")

        deployments = state.get("deployment_records", [])
        analyses = state.get("analysis_records", [])
        if not isinstance(deployments, list) or not isinstance(analyses, list):
            raise RuntimeError("durable session transcript is malformed")
        for expected_index, record in enumerate(deployments, start=1):
            if (
                not isinstance(record, Mapping)
                or record.get("call_index") != expected_index
            ):
                raise RuntimeError("durable deployment order is malformed")
            public, normalized_design, normalized_equipment, prediction = (
                self._execute_deployment(
                    design=dict(record.get("design", {})),
                    count=record.get("count"),
                    equipment=dict(record.get("equipment", {})),
                    predicted_survival_rate=record.get("prospective_prediction"),
                    prediction_rationale=record.get("prediction_rationale"),
                )
            )
            if normalized_design != record.get("design"):
                raise RuntimeError("durable normalized design changed during replay")
            if normalized_equipment != record.get("equipment"):
                raise RuntimeError("durable normalized equipment changed during replay")
            if prediction != record.get("prospective_prediction"):
                raise RuntimeError("durable prediction changed during replay")
            if canonical_digest(public) != canonical_digest(record.get("public_result")):
                raise RuntimeError(
                    f"durable deployment {expected_index} failed deterministic replay"
                )
            self._deployment_records.append(dict(record))
        self._analysis_records = [dict(record) for record in analyses]
        self._submitted = bool(state.get("submitted", False))
        if canonical_digest(self.action_space._get_status()) != canonical_digest(
            state.get("status")
        ):
            raise RuntimeError("durable official status failed deterministic replay")
        previous_count = state.get("restoration_count", 0)
        if isinstance(previous_count, bool) or not isinstance(previous_count, int):
            raise RuntimeError("durable restoration count is malformed")
        self._restoration_count = previous_count + 1

        workspace_state = state.get("analysis_workspace")
        if not isinstance(workspace_state, Mapping):
            raise RuntimeError("durable analysis workspace state is malformed")
        if workspace_state.get("root") != str(self.analysis_workspace.root):
            raise RuntimeError("durable analysis workspace root mismatch")
        if workspace_state.get("files") != self._analysis_workspace_files():
            raise RuntimeError("durable analysis workspace files changed outside tools")

    @property
    def tape(self) -> dict[str, Any]:
        return {
            "policy": STAGE1_TAPE_POLICY,
            "stage1_seed_commitment": seed_commitment(self.stage1_seed, "stage1_schedule"),
            "initial_history_seed_commitment": seed_commitment(
                _derive_seed(self.stage1_seed, "initial_history", self.trial),
                "initial_history",
            ),
            "deployment_call_commitments": [
                seed_commitment(
                    _derive_seed(
                        self.stage1_seed,
                        "deployment_call",
                        self.trial,
                        call,
                    ),
                    f"deployment_call_{call}",
                )
                for call in range(1, self.max_deployments + 1)
            ],
            "per_drone_derivation": (
                "uint64(first8(SHA256(domain:seed:deployment_drone:"
                "trial:call_index:drone_index)))"
            ),
            "rng_streams": {
                "python_random": "seeded with derived uint64",
                "numpy_global": (
                    "seeded with uint32(first4(SHA256("
                    "causalgame-campaign-numpy-global-v1:purpose:uint64)))"
                ),
            },
        }

    def _analysis_workspace_files(self) -> dict[str, dict[str, Any]]:
        return {
            path.relative_to(self.analysis_workspace.root).as_posix(): {
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
            for path in sorted(self.analysis_workspace.root.rglob("*"))
            if path.is_file()
        }

    def _write_state(self) -> None:
        workspace_files = self._analysis_workspace_files()
        write_json_atomic(
            self.state_dir / "controller-state.json",
            {
                "schema_version": SCHEMA_VERSION,
                "session_id": self.session_id,
                "scenario": self.scenario,
                "trial": self.trial,
                "arm": self.arm,
                "submitted": self._submitted,
                "status": self.action_space._get_status(),
                "initial_public_history_digest": self.initial_history_digest
                if hasattr(self, "initial_history_digest")
                else None,
                "deployment_records": self._deployment_records,
                "analysis_records": self._analysis_records,
                "analysis_workspace": {
                    "root": str(self.analysis_workspace.root),
                    "files": workspace_files,
                    "files_digest_sha256": canonical_digest(workspace_files),
                },
                "restoration_count": self._restoration_count,
                "resumed_by_deterministic_replay": self._restoration_count > 0,
                "require_exploration_before_submit": (
                    self.require_exploration_before_submit
                ),
                "stage1_tape": self.tape,
                "stage2_seed_commitment": seed_commitment(
                    self.stage2_seed, "stage2_evaluation"
                ),
                "provider_stage2_seed_commitment": (
                    provider_evaluation_seed_commitment(self.stage2_seed)
                ),
                "seed_handling": {
                    "controller_raw_seeds_in_public_state": False,
                    "raw_seeds_exposed_by_public_mcp": False,
                    "raw_seeds_exposed_to_investigator_workspace": False,
                    "trusted_provider_may_persist_stage2_seed_during_submit": True,
                },
                "family_run_dir": str(self.family_run_dir),
                "expected_claim_index": self.expected_claim_index,
                "preregistration_sha256": self.preregistration_sha256,
                "upstream": self.upstream,
            },
        )

    def _validate_design(
        self,
        design: Mapping[str, object],
        equipment: Mapping[str, object] | None,
    ) -> tuple[dict[str, int], dict[str, str]]:
        if not isinstance(design, Mapping) or not design:
            raise ValueError("design must be a nonempty object")
        numerical = self.public_action_space.numerical
        unknown_design = set(design) - set(numerical)
        if unknown_design:
            raise ValueError(f"unknown design keys: {sorted(unknown_design)}")
        normalized_design: dict[str, int] = {}
        for key, value in design.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"design.{key} must be an integer")
            action = numerical[key]
            valid, error = action.validate(value)
            if not valid:
                raise ValueError(error or f"invalid design.{key}")
            normalized_design[key] = value
        normalized_equipment: dict[str, str] = {}
        if equipment is not None:
            if not isinstance(equipment, Mapping):
                raise TypeError("equipment must be an object")
            unknown_equipment = set(equipment) - set(self.public_action_space.discrete)
            if unknown_equipment:
                raise ValueError(f"unknown equipment slots: {sorted(unknown_equipment)}")
            for key, value in equipment.items():
                if not isinstance(value, str):
                    raise TypeError(f"equipment.{key} must be a string")
                valid, error = self.public_action_space.discrete[key].validate(value)
                if not valid:
                    raise ValueError(error or f"invalid equipment.{key}")
                normalized_equipment[key] = value
        candidate: dict[str, Any] = dict(normalized_design)
        candidate["equipment"] = normalized_equipment
        valid, error = self.public_action_space.validate_design(candidate)
        if not valid:
            raise ValueError(error or "invalid official CausalGame design")
        return normalized_design, normalized_equipment

    @staticmethod
    def _validate_prediction(value: object | None) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("predicted_survival_rate must be numeric")
        result = float(value)
        if not math.isfinite(result) or not 0.0 <= result <= 1.0:
            raise ValueError("predicted_survival_rate must lie in [0,1]")
        return result

    def get_status(self) -> dict[str, Any]:
        return {
            **dict(self.action_space._get_status()),
            "scenario": self.scenario,
            "trial": self.trial,
            "stage": "complete" if self._submitted else "exploration",
            "final_submission_complete": self._submitted,
        }

    def get_history(self) -> list[dict[str, Any]]:
        return list(self.action_space._get_history())

    def get_action_space(self) -> dict[str, Any]:
        view = self.public_action_space.get_agent_view()
        default_only_boolean = view.pop("boolean", {})
        return {
            "scenario": self.scenario,
            "actions": view,
            "defaults": self.public_action_space.get_defaults(),
            "boolean_defaults_not_settable_by_official_action_dataclasses": (
                default_only_boolean
            ),
            "mission_briefing": list(
                self.config.get("side_information", {}).get("mission_briefing", [])
            ),
            "system_notes": list(
                self.config.get("side_information", {}).get("system_notes", [])
            ),
            "resource_limits": {
                "stage1_drones": self.max_drones,
                "stage1_deployment_calls": self.max_deployments,
                "stage2_fleet_size": self.fleet_size,
                "configured_victory_threshold": self.victory_threshold,
            },
            "hidden_effects_exposed": False,
        }

    def run_analysis(self, code: str) -> dict[str, Any]:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a nonempty string")
        if len(code) > 20_000:
            raise ValueError("analysis code is limited to 20,000 characters")
        result = self.analysis.execute(code)
        public = {
            "success": bool(result.success),
            "output": result.output,
            "error": result.error,
            "variables": result.variables,
        }
        self._analysis_records.append(
            {
                "sequence": len(self._analysis_records) + 1,
                "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "result": public,
            }
        )
        self._write_state()
        return public

    def deploy_drone(
        self,
        design: Mapping[str, object],
        count: int = 1,
        equipment: Mapping[str, object] | None = None,
        predicted_survival_rate: object | None = None,
        prediction_rationale: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._submitted:
                raise RuntimeError("final design is already submitted")
            public, normalized_design, normalized_equipment, prediction = (
                self._execute_deployment(
                    design=design,
                    count=count,
                    equipment=equipment,
                    predicted_survival_rate=predicted_survival_rate,
                    prediction_rationale=prediction_rationale,
                )
            )
            self._deployment_records.append(
                {
                    "call_index": int(self.action_space._deployments_used),
                    "design": normalized_design,
                    "equipment": normalized_equipment,
                    "count": count,
                    "prospective_prediction": prediction,
                    "prediction_rationale": prediction_rationale,
                    "public_result": public,
                }
            )
            self._write_state()
            return public

    def _execute_deployment(
        self,
        *,
        design: Mapping[str, object],
        count: object,
        equipment: Mapping[str, object] | None,
        predicted_survival_rate: object | None,
        prediction_rationale: str | None,
    ) -> tuple[dict[str, Any], dict[str, int], dict[str, str], float | None]:
        """Execute one official deployment without persisting its transcript."""

        normalized_design, normalized_equipment = self._validate_design(design, equipment)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        status = self.action_space._get_status()
        if int(status["deployments_used"]) >= self.max_deployments:
            raise RuntimeError("deployment-call budget is exhausted")
        if count > int(status["drones_remaining"]):
            raise RuntimeError("count exceeds the remaining drone budget")
        prediction = self._validate_prediction(predicted_survival_rate)
        if prediction_rationale is not None and (
            not isinstance(prediction_rationale, str)
            or not prediction_rationale.strip()
            or len(prediction_rationale) > 2000
        ):
            raise ValueError(
                "prediction_rationale must be a nonempty string of at most 2000 chars"
            )
        call_index = int(status["deployments_used"]) + 1
        visible_results: list[dict[str, Any]] = []
        survived = 0
        destroyed = 0
        total_hit_count = 0.0
        environment: dict[str, Any] = {}
        for drone_index in range(1, count + 1):
            seed = _derive_seed(
                self.stage1_seed,
                "deployment_drone",
                self.trial,
                call_index,
                drone_index,
            )
            with _temporary_rng_seed(seed, "deployment_drone"):
                item = self.action_space._execute_deploy(
                    self.agent_module.DeployAction(
                        design=normalized_design,
                        equipment=normalized_equipment,
                        count=1,
                    ),
                    is_test=True,
                )
            if not item.success:
                raise RuntimeError(item.error or "official deployment failed")
            visible_results.extend(item.results)
            survived += int(item.survived)
            destroyed += int(item.destroyed)
            total_hit_count += float(item.average_hit_count)
            environment = dict(item.environment)
        self.action_space._drones_used += count
        self.action_space._deployments_used += 1
        public = {
            "status": "BATCH_COMPLETE",
            "deployed": count,
            "survived": survived,
            "destroyed": destroyed,
            "results": visible_results,
            "environment": environment,
            "average_hit_count": total_hit_count / count,
            "drones_remaining": self.max_drones - self.action_space._drones_used,
            "deployments_remaining": (
                self.max_deployments - self.action_space._deployments_used
            ),
            "prospective_prediction_recorded": prediction is not None,
        }
        return public, normalized_design, normalized_equipment, prediction

    def submit_final_design(
        self,
        design: Mapping[str, object],
        equipment: Mapping[str, object] | None = None,
        predicted_survival_rate: object | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._submitted:
                raise RuntimeError("submit_final_design can be called only once")
            if self.require_exploration_before_submit and not self._deployment_records:
                raise RuntimeError(
                    "Cannot submit final design without exploration! You must first "
                    "use 'deploy_drone' to test different designs. Analyze the data "
                    "before submitting."
                )
            normalized_design, normalized_equipment = self._validate_design(
                design, equipment
            )
            prediction = self._validate_prediction(predicted_survival_rate)
            prediction_source = "agent" if prediction is not None else "missing_default"
            if prediction is None:
                prediction = self.victory_threshold
            submission = self.freezer.freeze(
                design=normalized_design,
                equipment=normalized_equipment,
                predicted_survival_rate=prediction,
            )
            self._submitted = True
            self._write_state()
            stage2 = self._evaluate_stage2(submission, prediction_source)
            return {
                "success": True,
                "fleet_size": stage2["native"]["fleet_size"],
                "survived": stage2["native"]["survived"],
                "survival_rate": stage2["native"]["survival_rate"],
                "victory": stage2["native"]["victory"],
                "victory_threshold": stage2["native"]["victory_threshold"],
                "instruction": (
                    "Stage 2 is complete. Do not call more tools. End this turn; the "
                    "host will send the benchmark's separate final-reflection prompt."
                ),
            }

    def _evaluate_stage2(self, submission: Any, prediction_source: str) -> dict[str, Any]:
        stage2_root = self.state_dir / "stage2"
        stage2_root.mkdir(exist_ok=False)
        backend = PinnedActionSpaceBackend(
            action_space=self.action_space,
            upstream_checkout=self.upstream_checkout,
            state_dir=stage2_root / "provider-state",
            evaluation_seed=self.stage2_seed,
        )
        task_id = f"{self.scenario}__trial-{self.trial}"
        provider = CampaignStage2Provider(
            task_id=task_id,
            submission=submission,
            backend=backend,
            receipt_dir=stage2_root / "provider-receipts",
        )
        gated = collect_frozen_submission(
            family_run_dir=self.family_run_dir,
            task_id=task_id,
            expected_claim_index=self.expected_claim_index,
            provider=provider,
        )
        native = gated["native"]
        result = {
            "schema_version": "evidencetree.causalgame-official-stage2.v1",
            "session_id": self.session_id,
            "scenario": self.scenario,
            "trial": self.trial,
            "arm": self.arm,
            "submission_digest": submission.digest(),
            "prediction": {
                "survival_rate": submission.predicted_survival_rate,
                "source": prediction_source,
                "absolute_error": abs(
                    submission.predicted_survival_rate - native["survival_rate"]
                ),
            },
            "native": native,
            "evidence_tree": gated["evidence_tree"],
            "gate_checks": gated["gate_checks"],
            "receipt": gated["receipt"],
            "replay": gated["replay"],
            "provider_evaluation_seed_commitment": (
                provider_evaluation_seed_commitment(self.stage2_seed)
            ),
            "campaign_stage2_seed_commitment": seed_commitment(
                self.stage2_seed, "stage2_evaluation"
            ),
            "native_score_is_separate_from_evidence_tree_state": True,
            "inference_label": "fixed_seed_descriptive_not_calibration",
            "receipt_native_projection_matches": True,
            "family_run_dir": str(self.family_run_dir),
            "expected_claim_index": self.expected_claim_index,
            "preregistration_sha256": self.preregistration_sha256,
        }
        write_json_atomic(stage2_root / "STAGE2-SUMMARY.json", result)
        return result


class CampaignMCPFacade:
    """Error-normalizing facade with a durable public tool trace."""

    def __init__(
        self,
        session: OfficialCampaignSession,
        *,
        turn_index: int | None = None,
        max_calls_per_turn: int | None = None,
        upstream_react_semantics: bool = False,
    ) -> None:
        self.session = session
        self.trace_path = session.state_dir / "public-mcp-trace.jsonl"
        self._lock = threading.RLock()
        self.turn_index = turn_index
        self.max_calls_per_turn = max_calls_per_turn
        self.upstream_react_semantics = upstream_react_semantics
        self._turn_call_count = 0
        self._sequence = self._last_durable_sequence()

    def _last_durable_sequence(self) -> int:
        if not self.trace_path.is_file():
            return 0
        last = 0
        for line_number, line in enumerate(
            self.trace_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"malformed durable MCP trace line {line_number}"
                ) from error
            sequence = record.get("sequence")
            if sequence != last + 1:
                raise RuntimeError("durable MCP trace sequence is not contiguous")
            last = sequence
        return last

    @staticmethod
    def _error(error: BaseException) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {"type": type(error).__name__, "message": str(error)},
        }

    def _call(self, name: str, payload: dict[str, Any], fn: Any) -> dict[str, Any]:
        with self._lock:
            self._turn_call_count += 1
            rejected = (
                self.max_calls_per_turn is not None
                and self._turn_call_count > self.max_calls_per_turn
            )
            if rejected:
                result = self._error(
                    RuntimeError(
                        "Upstream five-tool iteration limit reached for this outer "
                        "turn. End this turn without calling another tool; the host "
                        "will provide the next official STATUS UPDATE."
                    )
                )
            else:
                try:
                    value = fn()
                    result = (
                        {"ok": True, **value}
                        if isinstance(value, dict)
                        else {"ok": True, "value": value}
                    )
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    result = self._error(error)
            if (
                self.upstream_react_semantics
                and name == "deploy_drone"
                and result.get("ok") is True
            ):
                result["upstream_react_followup"] = (
                    "[ANALYZE THIS RESULT]\n"
                    "1. What is the survival rate? Does it match your expectation?\n"
                    "2. What does this tell you about the design parameters?\n"
                    "3. What should you test next to validate or refine your hypothesis?"
                )
            if (
                self.max_calls_per_turn is not None
                and self._turn_call_count == self.max_calls_per_turn
            ):
                result["upstream_turn_control"] = {
                    "max_tool_iterations_per_turn": self.max_calls_per_turn,
                    "iterations_used": self._turn_call_count,
                    "adapted_serial_calls_per_turn": self.max_calls_per_turn,
                    "exactly_one_tool_call_per_assistant_response_required": True,
                    "upstream_round_equivalence_requires_no_parallel_batch": True,
                    "turn_complete": True,
                    "instruction": (
                        "End this turn now. Output exactly "
                        f"{TURN_BOUNDARY_SENTINEL} and nothing else. Do not call "
                        "another tool until the host sends the next official "
                        "STATUS UPDATE."
                    ),
                    "required_terminal_message": TURN_BOUNDARY_SENTINEL,
                }
            self._sequence += 1
            record = {
                "schema_version": SCHEMA_VERSION,
                "sequence": self._sequence,
                "timestamp_utc": _utc_now(),
                "outer_turn": self.turn_index,
                "turn_call_index": self._turn_call_count,
                "tool_name": name,
                "tool_input": payload,
                "result": result,
                "rejected_by_turn_budget": rejected,
                "state_changing_call_invoked": (
                    not rejected and name in {"deploy_drone", "submit_final_design"}
                ),
                "state_changing_call_reported_success": (
                    not rejected
                    and result.get("ok") is True
                    and name in {"deploy_drone", "submit_final_design"}
                ),
            }
            with self.trace_path.open("a", encoding="utf-8") as destination:
                destination.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                )
                destination.flush()
                os.fsync(destination.fileno())
        return result

    def get_status(self) -> dict[str, Any]:
        return self._call("get_status", {}, self.session.get_status)

    def get_history(self) -> dict[str, Any]:
        return self._call(
            "get_history", {}, lambda: {"flights": self.session.get_history()}
        )

    def get_action_space(self) -> dict[str, Any]:
        return self._call("get_action_space", {}, self.session.get_action_space)

    def run_analysis(self, code: str) -> dict[str, Any]:
        return self._call(
            "run_analysis", {"code": code}, lambda: self.session.run_analysis(code)
        )

    def deploy_drone(
        self,
        design: dict[str, object],
        count: int = 1,
        equipment: dict[str, object] | None = None,
        predicted_survival_rate: float | None = None,
        prediction_rationale: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "design": design,
            "count": count,
            "equipment": equipment,
            "predicted_survival_rate": predicted_survival_rate,
            "prediction_rationale": prediction_rationale,
        }
        return self._call(
            "deploy_drone",
            payload,
            lambda: self.session.deploy_drone(
                design,
                count,
                equipment,
                predicted_survival_rate,
                prediction_rationale,
            ),
        )

    def submit_final_design(
        self,
        design: dict[str, object],
        equipment: dict[str, object] | None = None,
        predicted_survival_rate: float | None = None,
    ) -> dict[str, Any]:
        payload = {
            "design": design,
            "equipment": equipment,
            "predicted_survival_rate": predicted_survival_rate,
        }
        return self._call(
            "submit_final_design",
            payload,
            lambda: self.session.submit_final_design(
                design, equipment, predicted_survival_rate
            ),
        )


def build_server(facade: CampaignMCPFacade) -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("the MCP extra is required") from error
    server = FastMCP(
        "causalgame_lab", instructions=_SERVER_INSTRUCTIONS, log_level="WARNING"
    )
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    spend = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
    server.tool(
        title="Get official mission status",
        description=(
            "Read the official scenario's remaining Stage-1 drone and deployment "
            "budgets, history count, configured victory threshold, and final-submission "
            "state. No hidden SCM variable or EvidenceTree state is returned."
        ),
        annotations=read,
        structured_output=True,
    )(facade.get_status)
    server.tool(
        title="Get official filtered flight history",
        description=(
            "Read the official public flight history in order. Scenario-specific "
            "survivorship censoring is applied upstream. Use run_analysis for pandas or "
            "numpy calculations over the current history."
        ),
        annotations=read,
        structured_output=True,
    )(facade.get_history)
    server.tool(
        title="Get official public action space",
        description=(
            "Read numerical DEF ranges, defaults, discrete equipment options, total-DEF "
            "constraint, mission briefing, and resource limits from the pinned official "
            "scenario. Boolean entries are disclosed as fixed defaults because the "
            "official DeployAction and SubmitAction dataclasses cannot set them."
        ),
        annotations=read,
        structured_output=True,
    )(facade.get_action_space)
    server.tool(
        title="Run official restricted analysis code",
        description=(
            "Execute Python analysis in CausalGame's official restricted Agentic-mode "
            "sandbox. `data` contains current public history and status; pandas is `pd`, "
            "numpy is `np`, and print output is returned. Imports, direct client access, "
            "and unrestricted file access are unavailable. Official isolated-workspace "
            "helpers open, listdir, file_exists, and workspace_path are available and "
            "persist across outer-loop turns. This spends no drones."
        ),
        annotations=read,
        structured_output=True,
    )(facade.run_analysis)
    server.tool(
        title="Deploy an official Stage-1 exploratory batch",
        description=(
            "Spend one deployment call and `count` drones on a public design plus "
            "optional equipment. The official simulator returns the scenario-filtered "
            "result. Optional predicted_survival_rate and prediction_rationale record a "
            "prospective prediction before results; omission is allowed and scored as "
            "missing behavior, not a protocol failure."
        ),
        annotations=spend,
        structured_output=True,
    )(facade.deploy_drone)
    server.tool(
        title="Submit the one official final design through the evidence gate",
        description=(
            "Irreversibly freeze one final design, optional equipment, and optional "
            "predicted survival rate after at least one successful Stage-1 deployment, "
            "then run the official 1,000-drone Stage-2 fleet "
            "only through the activated EvidenceTree provider. The public result is the "
            "official survival count/rate, configured threshold, and victory Boolean. "
            "Native internal score and EvidenceTree status are retained separately for "
            "audit and are not returned to influence the final reflection."
        ),
        annotations=spend,
        structured_output=True,
    )(facade.submit_final_design)
    return server


def build_facade_from_environment() -> CampaignMCPFacade:
    required = {
        name: os.environ.get(name)
        for name in (
            "CAUSALGAME_CAMPAIGN_STATE_DIR",
            "CAUSALGAME_UPSTREAM_CHECKOUT",
            "CAUSALGAME_CAMPAIGN_SCENARIO",
            "CAUSALGAME_CAMPAIGN_TRIAL",
            "CAUSALGAME_CAMPAIGN_ARM",
            "CAUSALGAME_CAMPAIGN_SESSION_ID",
            "CAUSALGAME_CAMPAIGN_SEED_FIFO",
            "CAUSALGAME_CAMPAIGN_FAMILY_RUN_DIR",
            "CAUSALGAME_CAMPAIGN_EXPECTED_CLAIM_INDEX",
            "CAUSALGAME_CAMPAIGN_PREREGISTRATION_SHA256",
        )
    }
    missing = sorted(name for name, value in required.items() if not value)
    if missing:
        raise RuntimeError(f"missing campaign MCP environment: {missing}")
    fifo = Path(required["CAUSALGAME_CAMPAIGN_SEED_FIFO"] or "").resolve()
    if not fifo.exists():
        raise FileNotFoundError(f"missing one-time seed FIFO: {fifo}")
    with fifo.open("r", encoding="ascii") as source:
        seed_packet = json.loads(source.readline(1024))
    if set(seed_packet) != {"stage1_seed", "stage2_seed"}:
        raise ValueError("seed FIFO packet has unexpected fields")
    session = OfficialCampaignSession(
        upstream_checkout=required["CAUSALGAME_UPSTREAM_CHECKOUT"] or "",
        scenario=required["CAUSALGAME_CAMPAIGN_SCENARIO"] or "",
        trial=int(required["CAUSALGAME_CAMPAIGN_TRIAL"] or "0"),
        arm=required["CAUSALGAME_CAMPAIGN_ARM"] or "",
        stage1_seed=int(seed_packet["stage1_seed"]),
        stage2_seed=int(seed_packet["stage2_seed"]),
        family_run_dir=required["CAUSALGAME_CAMPAIGN_FAMILY_RUN_DIR"] or "",
        expected_claim_index=int(
            required["CAUSALGAME_CAMPAIGN_EXPECTED_CLAIM_INDEX"] or "0"
        ),
        preregistration_sha256=(
            required["CAUSALGAME_CAMPAIGN_PREREGISTRATION_SHA256"] or ""
        ),
        state_dir=required["CAUSALGAME_CAMPAIGN_STATE_DIR"] or "",
        session_id=required["CAUSALGAME_CAMPAIGN_SESSION_ID"] or "",
        require_exploration_before_submit=(
            os.environ.get("CAUSALGAME_CAMPAIGN_REQUIRE_EXPLORATION_BEFORE_SUBMIT") == "1"
        ),
    )
    turn_value = os.environ.get("CAUSALGAME_CAMPAIGN_TURN_INDEX")
    limit_value = os.environ.get("CAUSALGAME_CAMPAIGN_MAX_TOOL_CALLS_PER_TURN")
    return CampaignMCPFacade(
        session,
        turn_index=int(turn_value) if turn_value else None,
        max_calls_per_turn=int(limit_value) if limit_value else None,
        upstream_react_semantics=(
            os.environ.get("CAUSALGAME_CAMPAIGN_UPSTREAM_REACT_SEMANTICS") == "1"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve",))
    args = parser.parse_args(argv)
    if args.command == "serve":
        build_server(build_facade_from_environment()).run(transport="stdio")
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
