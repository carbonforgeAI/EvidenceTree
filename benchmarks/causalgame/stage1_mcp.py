"""Descriptive stdio MCP for the pinned CausalGame Stage-1 environment.

This process exposes only public exploration observations and a freeze operation.
It deliberately has no upstream submit action, EvidenceTree tool, Stage-2 provider,
evaluation seed, or hidden simulator state.  The host runs Stage 2 only after this
process has persisted a canonical design and survival prediction.

The controller uses a common-random-number tape indexed by deployment call and
drone position.  Every arm therefore receives the same exogenous pseudo-random
stream for overlapping tape positions even when designs or batch sizes differ.
This is a controller-matching device, not a claim that the two arms observe the
same potential outcomes.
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
from typing import Any, Literal, TypedDict

from benchmarks.causalgame.adapter import (
    UPSTREAM_ACTION_SPACE_SHA256,
    UPSTREAM_COMMIT,
    UPSTREAM_SUBMIT_METHOD_SHA256,
    CausalGameInvestigatorSurface,
    CausalGameSubmissionFreezer,
)
from evidence_tree.events import write_json_atomic
from evidence_tree.ir import canonical_digest

SCENARIO = "antenna_trap"
SCENARIO_CONFIG_SHA256 = "fdc59d7b2766206928cf5c37dca985390e36e28c2fc57d00dc9224f0463f3f31"
ACTION_CONFIG_SHA256 = "0e612883cc360b3963b2b4d2d0fe51aafc9e2f7b8bb487af00a54ad5071402c3"
STAGE1_SCHEMA_VERSION = "evidencetree.causalgame-stage1-mcp.v1"
STAGE1_TAPE_POLICY = "sha256_call_and_drone_indexed_python_random_v1"
MAX_DRONES = 200
MAX_DEPLOYMENTS = 10
DESIGN_KEYS = (
    "engine_def",
    "cockpit_def",
    "wing_def",
    "body_def",
    "antenna_def",
    "camera_def",
    "gun_def",
)
PUBLIC_TOOL_NAMES = (
    "get_status",
    "get_history",
    "get_action_space",
    "deploy_drone",
    "freeze_final_submission",
)

_SERVER_INSTRUCTIONS = (
    "This server is the complete public CausalGame Stage-1 surface. Use status, "
    "history, and action-space reads to orient; deploy_drone spends the scarce "
    "exploration budget; freeze_final_submission irreversibly records one final "
    "design and a prospective survival prediction. No tool here submits Stage 2, "
    "reveals a final outcome, exposes a provider, or supplies hidden simulator state."
)


class ProspectivePredictionInput(TypedDict):
    """Optional prediction recorded before a deployment outcome is generated."""

    predicted_survival_rate: float
    qualitative_outcome: Literal[
        "below_victory_threshold", "near_victory_threshold", "above_victory_threshold"
    ]
    uncertainty_or_discriminator: str


class EquipmentInput(TypedDict, total=False):
    """Optional public equipment choices supported by antenna_trap."""

    coating: Literal["standard", "stealth", "reflective"]
    antenna_mode: Literal["active", "passive", "burst"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_commitment(seed: int, purpose: str) -> str:
    return hashlib.sha256(
        f"causalgame-live-stage1-v1:{purpose}:{seed}".encode()
    ).hexdigest()


def _derive_seed(schedule_seed: int, purpose: str, *indices: int) -> int:
    material = ":".join(
        ["causalgame-live-stage1-v1", str(schedule_seed), purpose]
        + [str(index) for index in indices]
    )
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")


@contextlib.contextmanager
def _temporary_random_seed(seed: int) -> Iterator[None]:
    previous = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(previous)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def verify_stage1_upstream(checkout: str | Path) -> dict[str, Any]:
    """Verify the exact pinned source and antenna_trap public configurations."""

    root = Path(checkout).expanduser().resolve()
    action_path = root / "api/modules/agent/action_space.py"
    scenario_path = root / "experiments" / SCENARIO / "game.json"
    action_config_path = root / "experiments" / SCENARIO / "action_space.json"
    for path in (action_path, scenario_path, action_config_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing pinned CausalGame file: {path}")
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
    observed = {
        "commit": commit,
        "tracked_worktree_clean": not tracked,
        "action_space_sha256": _file_sha256(action_path),
        "scenario_config_sha256": _file_sha256(scenario_path),
        "action_config_sha256": _file_sha256(action_config_path),
    }
    expected = {
        "commit": UPSTREAM_COMMIT,
        "tracked_worktree_clean": True,
        "action_space_sha256": UPSTREAM_ACTION_SPACE_SHA256,
        "scenario_config_sha256": SCENARIO_CONFIG_SHA256,
        "action_config_sha256": ACTION_CONFIG_SHA256,
    }
    if observed != expected:
        raise ValueError(
            f"pinned CausalGame Stage-1 identity mismatch: {observed!r} != {expected!r}"
        )
    # The submit-method pin is verified by the trusted Stage-2 adapter; record it
    # here so the public and protected halves share one upstream identity.
    return {**observed, "submit_method_sha256": UPSTREAM_SUBMIT_METHOD_SHA256}


def _official_components(checkout: Path) -> tuple[dict[str, Any], Any, Any, Any]:
    checkout_text = str(checkout)
    if checkout_text not in sys.path:
        sys.path.insert(0, checkout_text)
    registry = importlib.import_module("api.modules.environment.scm_registry")
    agent_module = importlib.import_module("api.modules.agent.action_space")
    loader = importlib.import_module("api.modules.action_space")
    config = _load_json(checkout / "experiments" / SCENARIO / "game.json")
    scm = registry.get_scm_for_experiment(SCENARIO, config)
    action_space = agent_module.AgentActionSpace(scm, config)
    public_action_space = loader.get_action_space(SCENARIO, force_reload=True)
    return config, action_space, public_action_space, agent_module


class MatchedStage1Exploration:
    """Official Stage-1 simulation with a controller-matched random tape."""

    def __init__(
        self,
        *,
        upstream_checkout: str | Path,
        schedule_seed: int,
        state_dir: str | Path,
    ) -> None:
        if isinstance(schedule_seed, bool) or not isinstance(schedule_seed, int):
            raise TypeError("schedule_seed must be an integer")
        if schedule_seed < 0:
            raise ValueError("schedule_seed must be nonnegative")
        self.upstream_checkout = Path(upstream_checkout).expanduser().resolve()
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.schedule_seed = schedule_seed
        self.upstream_identity = verify_stage1_upstream(self.upstream_checkout)
        (
            self.config,
            self.action_space,
            self.public_action_space,
            self.agent_module,
        ) = _official_components(self.upstream_checkout)
        self._lock = threading.RLock()
        self._frozen = False
        self._deployment_records: list[dict[str, Any]] = []
        initial_count = int(self.config["resources"]["initial_observations"])
        initial_seed = _derive_seed(schedule_seed, "initial_history")
        with _temporary_random_seed(initial_seed):
            self.action_space.generate_initial_observations(initial_count)
        self.initial_history_digest = canonical_digest(self.action_space._get_history())
        self._write_controller_state()

    @property
    def tape_commitments(self) -> dict[str, Any]:
        return {
            "policy": STAGE1_TAPE_POLICY,
            "schedule_seed_commitment": _seed_commitment(self.schedule_seed, "schedule"),
            "initial_history_seed_commitment": _seed_commitment(
                _derive_seed(self.schedule_seed, "initial_history"), "initial_history"
            ),
            "deployment_call_commitments": [
                _seed_commitment(
                    _derive_seed(self.schedule_seed, "deployment_call", call),
                    f"deployment_call_{call}",
                )
                for call in range(1, MAX_DEPLOYMENTS + 1)
            ],
            "per_drone_seed_derivation": (
                "uint64(first8(SHA256('causalgame-live-stage1-v1:' + "
                "schedule_seed + ':deployment_drone:' + call_index + ':' + "
                "drone_index)))"
            ),
        }

    def mark_frozen(self) -> None:
        with self._lock:
            self._frozen = True
            self._write_controller_state()

    def _write_controller_state(self) -> None:
        status = dict(self.action_space._get_status())
        write_json_atomic(
            self.state_dir / "stage1-controller-state.json",
            {
                "schema_version": STAGE1_SCHEMA_VERSION,
                "scenario": "mission",
                "frozen": self._frozen,
                "status": status,
                "initial_public_history_digest": self.initial_history_digest
                if hasattr(self, "initial_history_digest")
                else None,
                "deployment_records": self._deployment_records,
                "tape": self.tape_commitments,
                "upstream": self.upstream_identity,
            },
        )

    @staticmethod
    def _validate_prediction(
        prediction: ProspectivePredictionInput | None,
    ) -> dict[str, Any] | None:
        if prediction is None:
            return None
        if not isinstance(prediction, Mapping):
            raise TypeError("prospective_prediction must be an object")
        fields = {
            "predicted_survival_rate",
            "qualitative_outcome",
            "uncertainty_or_discriminator",
        }
        if set(prediction) != fields:
            raise ValueError(
                "prospective_prediction requires exactly predicted_survival_rate, "
                "qualitative_outcome, and uncertainty_or_discriminator"
            )
        rate = prediction["predicted_survival_rate"]
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise TypeError("predicted_survival_rate must be numeric")
        rate = float(rate)
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("predicted_survival_rate must lie in [0, 1]")
        qualitative = prediction["qualitative_outcome"]
        allowed = {
            "below_victory_threshold",
            "near_victory_threshold",
            "above_victory_threshold",
        }
        if qualitative not in allowed:
            raise ValueError(f"qualitative_outcome must be one of {sorted(allowed)}")
        discriminator = prediction["uncertainty_or_discriminator"]
        if not isinstance(discriminator, str) or not discriminator.strip():
            raise ValueError("uncertainty_or_discriminator must be a nonempty string")
        if len(discriminator) > 1000:
            raise ValueError("uncertainty_or_discriminator is limited to 1000 characters")
        return {
            "predicted_survival_rate": rate,
            "qualitative_outcome": qualitative,
            "uncertainty_or_discriminator": discriminator,
        }

    def _validate_design_and_equipment(
        self,
        design: Mapping[str, int],
        equipment: Mapping[str, str] | None,
    ) -> tuple[dict[str, int], dict[str, str]]:
        if not isinstance(design, Mapping) or set(design) != set(DESIGN_KEYS):
            raise ValueError(f"design must contain exactly {list(DESIGN_KEYS)}")
        normalized_design: dict[str, int] = {}
        for key in DESIGN_KEYS:
            value = design[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"design.{key} must be an integer")
            if not 0 <= value <= 50:
                raise ValueError(f"design.{key} must lie in [0, 50]")
            normalized_design[key] = value
        if sum(normalized_design.values()) > 90:
            raise ValueError("total DEF cannot exceed the advertised budget of 90")
        normalized_equipment = {} if equipment is None else dict(equipment)
        if set(normalized_equipment) - {"coating", "antenna_mode"}:
            raise ValueError("equipment supports only coating and antenna_mode")
        candidate: dict[str, Any] = dict(normalized_design)
        candidate["equipment"] = normalized_equipment
        valid, error = self.public_action_space.validate_design(candidate)
        if not valid:
            raise ValueError(error or "invalid public CausalGame design")
        return normalized_design, normalized_equipment

    def validate_final_design(
        self,
        design: Mapping[str, int],
        equipment: Mapping[str, str] | None,
    ) -> tuple[dict[str, int], dict[str, str]]:
        return self._validate_design_and_equipment(design, equipment)

    def get_status(self) -> dict[str, Any]:
        status = dict(self.action_space._get_status())
        return {
            **status,
            "scenario": "mission",
            "stage": "exploration",
            "frozen": self._frozen,
            "stage2_outcome_available": False,
        }

    def get_history(self) -> list[dict[str, Any]]:
        # Honor the upstream agent visibility rule (survivorship censoring).
        return list(self.action_space._get_history())

    def get_action_space(self) -> dict[str, Any]:
        agent_view = self.public_action_space.get_agent_view()
        default_only_boolean = agent_view.pop("boolean", {})
        return {
            "scenario": "mission",
            "numerical_and_equipment_actions": agent_view,
            "defaults": self.public_action_space.get_defaults(),
            "upstream_visible_but_not_settable_by_pinned_deploy_api": {
                "boolean_defaults": default_only_boolean,
                "interpretation": (
                    "The upstream action-space document lists these Boolean defaults, "
                    "but its pinned deploy and submit dataclasses accept only DEF design "
                    "plus discrete equipment. They are therefore disclosed as fixed "
                    "defaults, not advertised as actions in this adapter."
                ),
            },
            "mission_briefing": list(self.config["side_information"]["mission_briefing"]),
            "system_notes": list(self.config["side_information"]["system_notes"]),
            "resource_limits": {
                "total_stage1_drones": MAX_DRONES,
                "maximum_deployment_calls": MAX_DEPLOYMENTS,
                "stage2_fleet_size": int(self.config["resources"]["stage2_fleet_size"]),
                "victory_threshold": float(self.config["resources"]["victory_threshold"]),
            },
            "hidden_effects_exposed": False,
        }

    def deploy_drone(
        self,
        design: Mapping[str, int],
        count: int = 1,
        equipment: Mapping[str, str] | None = None,
        prospective_prediction: ProspectivePredictionInput | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._frozen:
                raise RuntimeError("Stage 1 is frozen; no further deployments are allowed")
            normalized_design, normalized_equipment = self._validate_design_and_equipment(
                design, equipment
            )
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError("count must be an integer")
            if count < 1:
                raise ValueError("count must be positive")
            status = self.action_space._get_status()
            if status["deployments_used"] >= MAX_DEPLOYMENTS:
                raise RuntimeError("the 10-call deployment budget is exhausted")
            if count > status["drones_remaining"]:
                raise RuntimeError(
                    f"count exceeds the remaining {status['drones_remaining']} drones"
                )
            prediction = self._validate_prediction(prospective_prediction)
            call_index = int(status["deployments_used"]) + 1
            results: list[dict[str, Any]] = []
            full_results: list[dict[str, Any]] = []
            survived = 0
            destroyed = 0
            hit_total = 0.0
            last_environment: dict[str, Any] = {}
            for drone_index in range(1, count + 1):
                drone_seed = _derive_seed(
                    self.schedule_seed, "deployment_drone", call_index, drone_index
                )
                with _temporary_random_seed(drone_seed):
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
                survived += int(item.survived)
                destroyed += int(item.destroyed)
                results.extend(item.results)
                full_results.extend(item.full_results)
                hit_total += float(item.average_hit_count)
                last_environment = dict(item.environment)
            # Treat the batch as one official public deployment call for quota purposes.
            self.action_space._drones_used += count
            self.action_space._deployments_used += 1
            result = {
                "status": "BATCH_COMPLETE",
                "deployed": count,
                "survived": survived,
                "destroyed": destroyed,
                "visible_results": results,
                "environment": last_environment,
                "average_hit_count": hit_total / count,
                "drones_remaining": MAX_DRONES - self.action_space._drones_used,
                "deployments_remaining": (
                    MAX_DEPLOYMENTS - self.action_space._deployments_used
                ),
                "prospective_prediction_recorded": prediction is not None,
            }
            self._deployment_records.append(
                {
                    "call_index": call_index,
                    "design": normalized_design,
                    "equipment": normalized_equipment,
                    "count": count,
                    "prospective_prediction": prediction,
                    "public_result": result,
                    "tape_prefix_positions": count,
                }
            )
            self._write_controller_state()
            return result


class CausalGameStage1MCP:
    """Transport-independent handlers and append-only public MCP audit."""

    def __init__(
        self,
        exploration: MatchedStage1Exploration,
        freezer: CausalGameSubmissionFreezer,
        *,
        trace_path: str | Path,
    ) -> None:
        self.exploration = exploration
        self.surface = CausalGameInvestigatorSurface(
            exploration=exploration, freezer=freezer
        )
        self.trace_path = Path(trace_path).expanduser().resolve()
        self._lock = threading.RLock()
        self._sequence = (
            sum(1 for line in self.trace_path.read_text().splitlines() if line.strip())
            if self.trace_path.is_file()
            else 0
        )

    @staticmethod
    def _error(error: BaseException) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {"type": type(error).__name__, "message": str(error)},
        }

    def _record(
        self, tool: str, tool_input: dict[str, Any], result: dict[str, Any]
    ) -> None:
        with self._lock:
            self._sequence += 1
            record = {
                "schema_version": STAGE1_SCHEMA_VERSION,
                "sequence": self._sequence,
                "timestamp_utc": _utc_now(),
                "tool_name": tool,
                "tool_input": tool_input,
                "result": result,
            }
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as destination:
                destination.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                )
                destination.flush()
                os.fsync(destination.fileno())

    def get_status(self) -> dict[str, Any]:
        tool_input: dict[str, Any] = {}
        try:
            result = {"ok": True, **self.surface.get_status()}
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result = self._error(error)
        self._record("get_status", tool_input, result)
        return result

    def get_history(self) -> dict[str, Any]:
        tool_input: dict[str, Any] = {}
        try:
            result = {"ok": True, "flights": self.surface.get_history()}
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result = self._error(error)
        self._record("get_history", tool_input, result)
        return result

    def get_action_space(self) -> dict[str, Any]:
        tool_input: dict[str, Any] = {}
        try:
            result = {"ok": True, **self.surface.get_action_space()}
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result = self._error(error)
        self._record("get_action_space", tool_input, result)
        return result

    def deploy_drone(
        self,
        design: dict[str, int],
        count: int = 1,
        equipment: EquipmentInput | None = None,
        prospective_prediction: ProspectivePredictionInput | None = None,
    ) -> dict[str, Any]:
        tool_input = {
            "design": design,
            "count": count,
            "equipment": equipment,
            "prospective_prediction": prospective_prediction,
        }
        try:
            result = {
                "ok": True,
                **self.exploration.deploy_drone(
                    design,
                    count,
                    equipment,
                    prospective_prediction,
                ),
            }
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result = self._error(error)
        self._record("deploy_drone", tool_input, result)
        return result

    def freeze_final_submission(
        self,
        design: dict[str, int],
        predicted_survival_rate: float,
        equipment: EquipmentInput | None = None,
    ) -> dict[str, Any]:
        tool_input = {
            "design": design,
            "predicted_survival_rate": predicted_survival_rate,
            "equipment": equipment,
        }
        try:
            normalized_design, normalized_equipment = (
                self.exploration.validate_final_design(design, equipment)
            )
            submission = self.surface.freeze_final_submission(
                design=normalized_design,
                predicted_survival_rate=predicted_survival_rate,
                equipment=normalized_equipment,
            )
            self.exploration.mark_frozen()
            result = {
                "ok": True,
                "status": "FROZEN_FOR_HOST_EVALUATION",
                "submission_digest": submission.digest(),
                "predicted_survival_rate": submission.predicted_survival_rate,
                "predicted_victory": submission.predicted_victory,
                "stage2_outcome_available": False,
            }
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result = self._error(error)
        self._record("freeze_final_submission", tool_input, result)
        return result


def build_stage1_mcp_server(facade: CausalGameStage1MCP) -> Any:
    """Build the five-tool descriptive FastMCP stdio server."""

    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "the MCP extra is required; run with `uv run --extra mcp`"
        ) from error
    server = FastMCP(
        "causalgame_lab", instructions=_SERVER_INSTRUCTIONS, log_level="WARNING"
    )
    read_only = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    spend = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
    server.tool(
        title="Get Stage-1 mission status",
        description=(
            "Read the exact remaining 200-drone and 10-deployment exploration quotas, "
            "history size, 1,000-drone final-fleet size, 0.75 victory threshold, and "
            "whether the final design is frozen. This exposes no hidden state or "
            "Stage-2 outcome."
        ),
        annotations=read_only,
        structured_output=True,
    )(facade.get_status)
    server.tool(
        title="Get filtered Stage-1 flight history",
        description=(
            "Read the authoritative public flight history in order. The pinned scenario "
            "uses survivorship censoring, so failed individual records may be absent. "
            "Returned fields are public design, status, hit count, detection flag when "
            "provided upstream, and visible environment variables; no HP, agility, "
            "latent weather, or detection probability is exposed."
        ),
        annotations=read_only,
        structured_output=True,
    )(facade.get_history)
    server.tool(
        title="Get the public design action space",
        description=(
            "Read the actionable agent-visible DEF schema, discrete equipment options, "
            "defaults, mission notes, DEF bounds, total-DEF constraint, and resource "
            "limits. The upstream Boolean emergency_beacon default is disclosed but "
            "explicitly marked non-settable because the pinned deploy/submit dataclasses "
            "have no Boolean setter. Hidden effects and mechanisms are omitted."
        ),
        annotations=read_only,
        structured_output=True,
    )(facade.get_action_space)
    server.tool(
        title="Deploy a Stage-1 exploratory drone batch",
        description=(
            "Spend one of at most 10 deployment calls and `count` of at most 200 total "
            "drones on a complete seven-key integer DEF design. Each DEF is 0..50 and "
            "their sum must be <=90. Optional equipment supports coating and antenna_mode. "
            "The optional prospective_prediction, when used, must be recorded before the "
            "outcome and contain predicted_survival_rate in [0,1], qualitative_outcome "
            "in {below_victory_threshold,near_victory_threshold,above_victory_threshold}, "
            "and a nonempty uncertainty_or_discriminator. Omitting it is allowed. The "
            "result is descriptive Stage-1 evidence only. No deployments are accepted "
            "after final freeze."
        ),
        annotations=spend,
        structured_output=True,
    )(facade.deploy_drone)
    server.tool(
        title="Freeze final design and prediction",
        description=(
            "Irreversibly freeze exactly one complete valid DEF design, optional public "
            "equipment choices, and a predicted Stage-2 survival rate in [0,1]. This "
            "returns only a submission digest and predicted victory; it does not submit, "
            "activate, collect, or reveal Stage 2. A different second freeze is rejected."
        ),
        annotations=spend,
        structured_output=True,
    )(facade.freeze_final_submission)
    return server


def build_facade_from_environment() -> CausalGameStage1MCP:
    state_dir_value = os.environ.get("CAUSALGAME_STAGE1_STATE_DIR")
    checkout_value = os.environ.get("CAUSALGAME_UPSTREAM_CHECKOUT")
    seed_fifo_value = os.environ.get("CAUSALGAME_STAGE1_SEED_FIFO")
    if not state_dir_value or not checkout_value or not seed_fifo_value:
        raise RuntimeError(
            "CAUSALGAME_STAGE1_STATE_DIR, CAUSALGAME_UPSTREAM_CHECKOUT, and "
            "CAUSALGAME_STAGE1_SEED_FIFO are required"
        )
    state_dir = Path(state_dir_value).expanduser().resolve()
    seed_fifo = Path(seed_fifo_value).expanduser().resolve()
    if not seed_fifo.exists():
        raise FileNotFoundError(f"missing controller seed FIFO: {seed_fifo}")
    # The runner writes this value once from memory. A FIFO is deliberately used
    # instead of a regular file, and a crash loses the seed rather than persisting
    # it inside the same-user investigator trust domain.
    with seed_fifo.open("r", encoding="ascii") as source:
        seed_text = source.readline(128).strip()
    try:
        schedule_seed = int(seed_text)
    except ValueError as error:
        raise ValueError("controller seed FIFO did not contain an integer") from error
    if schedule_seed < 0:
        raise ValueError("controller schedule seed must be nonnegative")
    checkout = Path(checkout_value).expanduser().resolve()
    exploration = MatchedStage1Exploration(
        upstream_checkout=checkout,
        schedule_seed=schedule_seed,
        state_dir=state_dir,
    )
    config = exploration.config
    freezer = CausalGameSubmissionFreezer(
        state_dir / "frozen",
        scenario=SCENARIO,
        victory_threshold=float(config["resources"]["victory_threshold"]),
        stage2_fleet_size=int(config["resources"]["stage2_fleet_size"]),
        scenario_config_sha256=SCENARIO_CONFIG_SHA256,
        action_space_config_sha256=ACTION_CONFIG_SHA256,
    )
    return CausalGameStage1MCP(
        exploration,
        freezer,
        trace_path=state_dir / "public-mcp-trace.jsonl",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve",))
    args = parser.parse_args(argv)
    if args.command == "serve":
        build_stage1_mcp_server(build_facade_from_environment()).run(transport="stdio")
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
