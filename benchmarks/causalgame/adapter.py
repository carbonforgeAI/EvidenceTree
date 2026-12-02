"""Resource-gated adapter for the official CausalGame Stage-2 fleet.

The adapter does not reimplement CausalGame's simulator or native scorer.  A
trusted backend invokes the pinned upstream ``AgentActionSpace._execute_submit``
method after EvidenceTree activation.  The official method currently returns
only aggregate fleet statistics, so the backend temporarily wraps the exact
module-level ``judge_survival`` call to capture the Boolean outcome already
computed for each Stage-2 drone.  It fails closed unless the upstream commit,
file hash, and submit-method hash match the pins below.

The investigator surface deliberately has no final-submit method.  It can
explore Stage 1 and freeze a design plus prediction.  Host code then binds that
immutable submission to one provider resource.  Native CausalGame survival,
score, and victory remain separate from EvidenceTree's statistical status.

This module enforces call order and digest binding in Python.  Genuine
capability isolation still requires the upstream action space, provider state,
and their credentials/files to live outside the investigator process.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import random
import secrets
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

import numpy as np

from evidence_tree.events import write_json_atomic
from evidence_tree.ir import (
    Claim,
    MeasurementContract,
    ObservationModel,
    OneSidedHypothesis,
    VerificationProtocol,
    canonical_digest,
)
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)
from evidence_tree.replay import load_snapshot, verify_run

ADAPTER_SCHEMA_VERSION = "evidencetree.causalgame-stage2-adapter.v3"
FROZEN_SUBMISSION_SCHEMA_VERSION = "evidencetree.causalgame-submission.v1"
EVALUATION_SCHEMA_VERSION = "evidencetree.causalgame-evaluation.v1"
RECEIPT_SCHEMA_VERSION = "evidencetree.causalgame-stage2-receipt.v1"
PROVIDER_ID = "causalgame-official-stage2"
SURVIVAL_ENDPOINT = "CausalGame Stage-2 per-drone survival"

UPSTREAM_REPOSITORY = "https://github.com/viewsetting/CausalGame"
UPSTREAM_OBSERVED_MIRROR = "https://github.com/CausalGame/CausalGame.git"
UPSTREAM_COMMIT = "34223510a0e7466ad399ff19714425f8708b7fbe"
UPSTREAM_ACTION_SPACE_SHA256 = (
    "fceca0065912ac80fe67caf0cdf6f5a18581c87aede676fa70677a78c4ad3330"
)
UPSTREAM_SUBMIT_METHOD_SHA256 = (
    "d40e26f5590abd12850bf2fb9a14e1b5b22f698337c7c55416e41998b9d85f93"
)
OUTCOME_SEAM = "pinned_runtime_judge_instrumentation_v1"
STRICT_SEED_MODE = "provider_random_uniform_uint64"
REFERENCE_SEED_MODE = "fixed_reference"
RNG_POLICY = "python_random_and_numpy_global_all_14_pinned_stage2_v3"
SUPPORTED_SCENARIOS = (
    "antenna_trap",
    "antenna_trap_high_def",
    "antenna_trap_local_optima",
    "antenna_trap_no_history",
    "antenna_trap_no_selection_bias",
    "antenna_trap_simpsons_paradox",
    "deployment_zone_trap_categorical",
    "deployment_zone_trap_categorical_high_def",
    "deployment_zone_trap_categorical_local_optima",
    "deployment_zone_trap_categorical_no_history",
    "deployment_zone_trap_categorical_no_selection_bias",
    "deployment_zone_trap_categorical_simpsons_paradox",
    "deployment_zone_trap_env_shift",
    "weather_noise",
)
PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME = "causalgame-stage2-seed-v1"

_INSTRUMENTATION_LOCK = RLock()


def _numpy_seed(seed: int, purpose: str) -> int:
    """Domain-separate a uint64 campaign seed for NumPy's legacy RNG.

    The pinned simulator uses both :mod:`random` and the module-global
    ``numpy.random`` API.  ``numpy.random.seed`` accepts a 32-bit seed, so the
    adapter derives one instead of silently truncating the provider seed.
    """

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    material = f"causalgame-numpy-global-v1:{purpose}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big")


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a nonempty string")
    return value


def _sha256(value: object, path: str) -> str:
    digest = _text(value, path)
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{path} must be a lowercase SHA-256 digest")
    return digest


def _nonnegative_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{path} must be a nonnegative integer")
    return value


def _positive_int(value: object, path: str) -> int:
    result = _nonnegative_int(value, path)
    if result < 1:
        raise ValueError(f"{path} must be positive")
    return result


def _probability(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a probability")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{path} must lie in [0, 1]")
    return 0.0 if result == 0.0 else result


def _exact(raw: object, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = sorted(fields - set(raw))
    unknown = sorted(set(raw) - fields)
    if missing or unknown:
        raise ValueError(f"{name} mismatch; missing={missing}, unknown={unknown}")
    return dict(raw)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def provider_evaluation_seed_commitment(seed: int) -> str:
    """Commit a provider seed under the Stage-2 provider domain."""

    value = _nonnegative_int(seed, "evaluation_seed")
    payload = f"{PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME}:{value}".encode()
    return hashlib.sha256(payload).hexdigest()


def _seed_commitment(seed: int) -> str:
    """Backward-compatible internal alias for the provider commitment."""

    return provider_evaluation_seed_commitment(seed)


def _canonical_pairs(
    raw: Mapping[str, object] | None,
    *,
    path: str,
    integers: bool,
) -> tuple[tuple[str, int | str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path} must be a JSON object")
    result: list[tuple[str, int | str]] = []
    for key, value in raw.items():
        name = _text(key, f"{path} key")
        if integers:
            parsed: int | str = _nonnegative_int(value, f"{path}.{name}")
        else:
            parsed = _text(value, f"{path}.{name}")
        result.append((name, parsed))
    result.sort(key=lambda item: item[0])
    if len({key for key, _ in result}) != len(result):
        raise ValueError(f"{path} contains duplicate keys")
    return tuple(result)


@dataclass(frozen=True)
class FrozenCausalGameSubmission:
    """Canonical Stage-2 design and prediction frozen before activation."""

    scenario: str
    design: tuple[tuple[str, int], ...]
    equipment: tuple[tuple[str, str], ...]
    predicted_survival_rate: float
    victory_threshold: float
    stage2_fleet_size: int
    upstream_repository: str
    upstream_commit: str
    upstream_action_space_sha256: str
    upstream_submit_method_sha256: str
    scenario_config_sha256: str
    action_space_config_sha256: str
    outcome_seam: str = OUTCOME_SEAM
    schema_version: str = FROZEN_SUBMISSION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _text(self.scenario, "submission.scenario")
        if self.scenario not in SUPPORTED_SCENARIOS:
            raise ValueError(
                "scenario is outside the pinned 14-scenario CausalGame campaign"
            )
        if not self.design:
            raise ValueError("submission.design cannot be empty")
        canonical_design = _canonical_pairs(
            dict(self.design), path="submission.design", integers=True
        )
        canonical_equipment = _canonical_pairs(
            dict(self.equipment), path="submission.equipment", integers=False
        )
        object.__setattr__(self, "design", canonical_design)
        object.__setattr__(self, "equipment", canonical_equipment)
        object.__setattr__(
            self,
            "predicted_survival_rate",
            _probability(
                self.predicted_survival_rate, "submission.predicted_survival_rate"
            ),
        )
        object.__setattr__(
            self,
            "victory_threshold",
            _probability(self.victory_threshold, "submission.victory_threshold"),
        )
        _positive_int(self.stage2_fleet_size, "submission.stage2_fleet_size")
        _text(self.upstream_repository, "submission.upstream_repository")
        _text(self.upstream_commit, "submission.upstream_commit")
        for field in (
            "upstream_action_space_sha256",
            "upstream_submit_method_sha256",
            "scenario_config_sha256",
            "action_space_config_sha256",
        ):
            _sha256(getattr(self, field), f"submission.{field}")
        if self.outcome_seam != OUTCOME_SEAM:
            raise ValueError("unsupported submission outcome seam")
        if self.schema_version != FROZEN_SUBMISSION_SCHEMA_VERSION:
            raise ValueError("unsupported frozen submission schema version")

    @classmethod
    def create(
        cls,
        *,
        scenario: str,
        design: Mapping[str, object],
        equipment: Mapping[str, object] | None,
        predicted_survival_rate: float,
        victory_threshold: float,
        stage2_fleet_size: int,
        scenario_config_sha256: str,
        action_space_config_sha256: str,
        upstream_repository: str = UPSTREAM_REPOSITORY,
        upstream_commit: str = UPSTREAM_COMMIT,
        upstream_action_space_sha256: str = UPSTREAM_ACTION_SPACE_SHA256,
        upstream_submit_method_sha256: str = UPSTREAM_SUBMIT_METHOD_SHA256,
    ) -> FrozenCausalGameSubmission:
        return cls(
            scenario=scenario,
            design=_canonical_pairs(design, path="submission.design", integers=True),
            equipment=_canonical_pairs(
                equipment, path="submission.equipment", integers=False
            ),
            predicted_survival_rate=predicted_survival_rate,
            victory_threshold=victory_threshold,
            stage2_fleet_size=stage2_fleet_size,
            upstream_repository=upstream_repository,
            upstream_commit=upstream_commit,
            upstream_action_space_sha256=upstream_action_space_sha256,
            upstream_submit_method_sha256=upstream_submit_method_sha256,
            scenario_config_sha256=scenario_config_sha256,
            action_space_config_sha256=action_space_config_sha256,
        )

    @property
    def predicted_victory(self) -> bool:
        return self.predicted_survival_rate >= self.victory_threshold

    @property
    def resource_id(self) -> str:
        return f"causalgame/stage2/{self.scenario}/{self.digest()[:20]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scenario": self.scenario,
            "design": dict(self.design),
            "equipment": dict(self.equipment),
            "prediction": {
                "survival_rate": self.predicted_survival_rate,
                "victory": self.predicted_victory,
            },
            "victory_threshold": self.victory_threshold,
            "stage2_fleet_size": self.stage2_fleet_size,
            "upstream": {
                "repository": self.upstream_repository,
                "commit": self.upstream_commit,
                "action_space_sha256": self.upstream_action_space_sha256,
                "submit_method_sha256": self.upstream_submit_method_sha256,
                "scenario_config_sha256": self.scenario_config_sha256,
                "action_space_config_sha256": self.action_space_config_sha256,
            },
            "outcome_seam": self.outcome_seam,
        }

    @classmethod
    def from_dict(cls, raw: object) -> FrozenCausalGameSubmission:
        data = _exact(
            raw,
            {
                "schema_version",
                "scenario",
                "design",
                "equipment",
                "prediction",
                "victory_threshold",
                "stage2_fleet_size",
                "upstream",
                "outcome_seam",
            },
            "frozen submission",
        )
        prediction = _exact(
            data["prediction"], {"survival_rate", "victory"}, "submission prediction"
        )
        upstream = _exact(
            data["upstream"],
            {
                "repository",
                "commit",
                "action_space_sha256",
                "submit_method_sha256",
                "scenario_config_sha256",
                "action_space_config_sha256",
            },
            "submission upstream pin",
        )
        instance = cls.create(
            scenario=data["scenario"],
            design=data["design"],
            equipment=data["equipment"],
            predicted_survival_rate=prediction["survival_rate"],
            victory_threshold=data["victory_threshold"],
            stage2_fleet_size=data["stage2_fleet_size"],
            upstream_repository=upstream["repository"],
            upstream_commit=upstream["commit"],
            upstream_action_space_sha256=upstream["action_space_sha256"],
            upstream_submit_method_sha256=upstream["submit_method_sha256"],
            scenario_config_sha256=upstream["scenario_config_sha256"],
            action_space_config_sha256=upstream["action_space_config_sha256"],
        )
        if data["schema_version"] != instance.schema_version:
            raise ValueError("unsupported frozen submission schema version")
        if data["outcome_seam"] != instance.outcome_seam:
            raise ValueError("unsupported frozen submission outcome seam")
        if not isinstance(prediction["victory"], bool) or (
            prediction["victory"] != instance.predicted_victory
        ):
            raise ValueError("frozen prediction victory is inconsistent")
        return instance

    def digest(self) -> str:
        return canonical_digest(self.to_dict())


class CausalGameSubmissionFreezer:
    """Persist one immutable design/prediction without opening Stage 2."""

    def __init__(
        self,
        root: str | Path,
        *,
        scenario: str,
        victory_threshold: float,
        stage2_fleet_size: int,
        scenario_config_sha256: str,
        action_space_config_sha256: str,
        upstream_repository: str = UPSTREAM_REPOSITORY,
        upstream_commit: str = UPSTREAM_COMMIT,
        upstream_action_space_sha256: str = UPSTREAM_ACTION_SPACE_SHA256,
        upstream_submit_method_sha256: str = UPSTREAM_SUBMIT_METHOD_SHA256,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.scenario = _text(scenario, "scenario")
        self.victory_threshold = _probability(victory_threshold, "victory_threshold")
        self.stage2_fleet_size = _positive_int(stage2_fleet_size, "stage2_fleet_size")
        self.scenario_config_sha256 = _sha256(
            scenario_config_sha256, "scenario_config_sha256"
        )
        self.action_space_config_sha256 = _sha256(
            action_space_config_sha256, "action_space_config_sha256"
        )
        self.upstream_repository = _text(upstream_repository, "upstream_repository")
        self.upstream_commit = _text(upstream_commit, "upstream_commit")
        self.upstream_action_space_sha256 = _sha256(
            upstream_action_space_sha256, "upstream_action_space_sha256"
        )
        self.upstream_submit_method_sha256 = _sha256(
            upstream_submit_method_sha256, "upstream_submit_method_sha256"
        )
        self._lock = RLock()

    @property
    def path(self) -> Path:
        return self.root / "frozen-submission.json"

    def freeze(
        self,
        *,
        design: Mapping[str, object],
        predicted_survival_rate: float,
        equipment: Mapping[str, object] | None = None,
    ) -> FrozenCausalGameSubmission:
        candidate = FrozenCausalGameSubmission.create(
            scenario=self.scenario,
            design=design,
            equipment=equipment,
            predicted_survival_rate=predicted_survival_rate,
            victory_threshold=self.victory_threshold,
            stage2_fleet_size=self.stage2_fleet_size,
            upstream_repository=self.upstream_repository,
            upstream_commit=self.upstream_commit,
            upstream_action_space_sha256=self.upstream_action_space_sha256,
            upstream_submit_method_sha256=self.upstream_submit_method_sha256,
            scenario_config_sha256=self.scenario_config_sha256,
            action_space_config_sha256=self.action_space_config_sha256,
        )
        envelope = {"submission": candidate.to_dict(), "digest": candidate.digest()}
        with self._lock:
            if self.path.exists():
                loaded = _exact(
                    json.loads(self.path.read_text(encoding="utf-8")),
                    {"submission", "digest"},
                    "frozen submission envelope",
                )
                existing = FrozenCausalGameSubmission.from_dict(loaded["submission"])
                if loaded["digest"] != existing.digest():
                    raise ValueError("frozen submission digest mismatch")
                if existing != candidate:
                    raise RuntimeError("a different Stage-2 submission is already frozen")
                return existing
            write_json_atomic(self.path, envelope)
        return candidate


class ExplorationClient(Protocol):
    def get_status(self) -> Mapping[str, Any]: ...

    def get_history(self) -> list[Mapping[str, Any]]: ...

    def get_action_space(self) -> Mapping[str, Any]: ...

    def deploy_drone(
        self,
        design: Mapping[str, int],
        count: int = 1,
        equipment: Mapping[str, str] | None = None,
    ) -> Mapping[str, Any]: ...


class CausalGameInvestigatorSurface:
    """Stage-1 tools plus freeze; intentionally no upstream submit capability."""

    tool_names = (
        "get_status",
        "get_history",
        "get_action_space",
        "deploy_drone",
        "freeze_final_submission",
    )

    def __init__(
        self, *, exploration: ExplorationClient, freezer: CausalGameSubmissionFreezer
    ) -> None:
        self._exploration = exploration
        self._freezer = freezer

    def get_status(self) -> Mapping[str, Any]:
        return self._exploration.get_status()

    def get_history(self) -> list[Mapping[str, Any]]:
        return self._exploration.get_history()

    def get_action_space(self) -> Mapping[str, Any]:
        return self._exploration.get_action_space()

    def deploy_drone(
        self,
        design: Mapping[str, int],
        count: int = 1,
        equipment: Mapping[str, str] | None = None,
    ) -> Mapping[str, Any]:
        return self._exploration.deploy_drone(design, count, equipment)

    def freeze_final_submission(
        self,
        *,
        design: Mapping[str, object],
        predicted_survival_rate: float,
        equipment: Mapping[str, object] | None = None,
    ) -> FrozenCausalGameSubmission:
        return self._freezer.freeze(
            design=design,
            equipment=equipment,
            predicted_survival_rate=predicted_survival_rate,
        )


@dataclass(frozen=True)
class CausalGameEvaluation:
    """Official native aggregate plus captured official per-drone judgments."""

    submission_digest: str
    evaluation_seed: int
    fleet_size: int
    survived: int
    survival_rate: float
    final_score: float
    victory: bool
    victory_threshold: float
    outcomes: tuple[int, ...]
    upstream_commit: str
    upstream_action_space_sha256: str
    upstream_submit_method_sha256: str
    instrumentation_kind: str = OUTCOME_SEAM
    schema_version: str = EVALUATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _sha256(self.submission_digest, "evaluation.submission_digest")
        _nonnegative_int(self.evaluation_seed, "evaluation.evaluation_seed")
        fleet_size = _positive_int(self.fleet_size, "evaluation.fleet_size")
        survived = _nonnegative_int(self.survived, "evaluation.survived")
        if survived > fleet_size:
            raise ValueError("evaluation.survived cannot exceed fleet_size")
        invalid_outcomes = len(self.outcomes) != fleet_size or any(
            item not in (0, 1) for item in self.outcomes
        )
        if invalid_outcomes:
            raise ValueError(
                "evaluation.outcomes must be one Boolean value per fleet drone"
            )
        if sum(self.outcomes) != survived:
            raise ValueError("evaluation outcomes disagree with native survived count")
        survival_rate = _probability(self.survival_rate, "evaluation.survival_rate")
        if not math.isclose(
            survival_rate, survived / fleet_size, rel_tol=0.0, abs_tol=1e-15
        ):
            raise ValueError("evaluation survival rate disagrees with native count")
        object.__setattr__(self, "survival_rate", survival_rate)
        score = _probability(self.final_score, "evaluation.final_score")
        object.__setattr__(self, "final_score", score)
        threshold = _probability(self.victory_threshold, "evaluation.victory_threshold")
        object.__setattr__(self, "victory_threshold", threshold)
        if not isinstance(self.victory, bool) or self.victory != (
            survival_rate >= threshold
        ):
            raise ValueError("evaluation victory disagrees with survival threshold")
        _text(self.upstream_commit, "evaluation.upstream_commit")
        _sha256(
            self.upstream_action_space_sha256,
            "evaluation.upstream_action_space_sha256",
        )
        _sha256(
            self.upstream_submit_method_sha256,
            "evaluation.upstream_submit_method_sha256",
        )
        if self.instrumentation_kind != OUTCOME_SEAM:
            raise ValueError("unsupported evaluation instrumentation")
        if self.schema_version != EVALUATION_SCHEMA_VERSION:
            raise ValueError("unsupported evaluation schema version")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "submission_digest": self.submission_digest,
            "evaluation_seed": self.evaluation_seed,
            "fleet_size": self.fleet_size,
            "survived": self.survived,
            "survival_rate": self.survival_rate,
            "final_score": self.final_score,
            "victory": self.victory,
            "victory_threshold": self.victory_threshold,
            "outcomes": list(self.outcomes),
            "upstream_commit": self.upstream_commit,
            "upstream_action_space_sha256": self.upstream_action_space_sha256,
            "upstream_submit_method_sha256": self.upstream_submit_method_sha256,
            "instrumentation_kind": self.instrumentation_kind,
        }

    @classmethod
    def from_dict(cls, raw: object) -> CausalGameEvaluation:
        data = _exact(
            raw,
            {
                "schema_version",
                "submission_digest",
                "evaluation_seed",
                "fleet_size",
                "survived",
                "survival_rate",
                "final_score",
                "victory",
                "victory_threshold",
                "outcomes",
                "upstream_commit",
                "upstream_action_space_sha256",
                "upstream_submit_method_sha256",
                "instrumentation_kind",
            },
            "CausalGame evaluation",
        )
        if not isinstance(data["outcomes"], list):
            raise ValueError("evaluation.outcomes must be an array")
        return cls(
            submission_digest=data["submission_digest"],
            evaluation_seed=data["evaluation_seed"],
            fleet_size=data["fleet_size"],
            survived=data["survived"],
            survival_rate=data["survival_rate"],
            final_score=data["final_score"],
            victory=data["victory"],
            victory_threshold=data["victory_threshold"],
            outcomes=tuple(data["outcomes"]),
            upstream_commit=data["upstream_commit"],
            upstream_action_space_sha256=data["upstream_action_space_sha256"],
            upstream_submit_method_sha256=data["upstream_submit_method_sha256"],
            instrumentation_kind=data["instrumentation_kind"],
            schema_version=data["schema_version"],
        )


class TrustedCausalGameBackend(Protocol):
    provider_evaluation_seed_commitment: str
    # Deprecated compatibility name accepted from adapter-v1 backends.
    evaluation_seed_commitment: str
    evaluation_seed_mode: str

    def reserve(self, binding: ResourceBinding) -> None: ...

    def evaluate(
        self, binding: ResourceBinding, submission: FrozenCausalGameSubmission
    ) -> CausalGameEvaluation: ...


class PinnedActionSpaceBackend:
    """Host-only executor for one pinned official ``AgentActionSpace`` instance."""

    def __init__(
        self,
        *,
        action_space: Any,
        upstream_checkout: str | Path,
        state_dir: str | Path,
        evaluation_seed: int | None = None,
        expected_commit: str = UPSTREAM_COMMIT,
        expected_action_space_sha256: str = UPSTREAM_ACTION_SPACE_SHA256,
        expected_submit_method_sha256: str = UPSTREAM_SUBMIT_METHOD_SHA256,
    ) -> None:
        self.action_space = action_space
        self.upstream_checkout = Path(upstream_checkout).expanduser().resolve()
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if evaluation_seed is None:
            self.evaluation_seed = secrets.randbits(64)
            self.evaluation_seed_mode = STRICT_SEED_MODE
        else:
            self.evaluation_seed = _nonnegative_int(evaluation_seed, "evaluation_seed")
            self.evaluation_seed_mode = REFERENCE_SEED_MODE
        self.provider_evaluation_seed_commitment = provider_evaluation_seed_commitment(
            self.evaluation_seed
        )
        # Backward-compatible adapter-v1 attribute.
        self.evaluation_seed_commitment = self.provider_evaluation_seed_commitment
        self.expected_commit = _text(expected_commit, "expected_commit")
        self.expected_action_space_sha256 = _sha256(
            expected_action_space_sha256, "expected_action_space_sha256"
        )
        self.expected_submit_method_sha256 = _sha256(
            expected_submit_method_sha256, "expected_submit_method_sha256"
        )
        self._reservation: ResourceBinding | None = None
        self._lock = RLock()
        self._verify_upstream()

    @property
    def reservation_path(self) -> Path:
        return self.state_dir / "reservation.json"

    @property
    def evaluation_path(self) -> Path:
        return self.state_dir / "evaluation.json"

    def _verify_upstream(self) -> None:
        action_path = self.upstream_checkout / "api/modules/agent/action_space.py"
        if not action_path.is_file():
            raise FileNotFoundError(f"missing pinned upstream action space: {action_path}")
        commit = subprocess.run(
            ["git", "-C", str(self.upstream_checkout), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if commit != self.expected_commit:
            raise ValueError(f"unsupported CausalGame commit: {commit}")
        tracked_changes = subprocess.run(
            [
                "git",
                "-C",
                str(self.upstream_checkout),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if tracked_changes:
            raise ValueError("CausalGame checkout has tracked worktree changes")
        if _file_sha256(action_path) != self.expected_action_space_sha256:
            raise ValueError("CausalGame action_space.py hash mismatch")
        loaded_action_path = Path(inspect.getfile(type(self.action_space))).resolve()
        if loaded_action_path != action_path.resolve():
            raise ValueError("loaded CausalGame action space is not from pinned checkout")
        loaded_scm_path = Path(inspect.getfile(type(self.action_space.scm))).resolve()
        if not loaded_scm_path.is_relative_to(self.upstream_checkout):
            raise ValueError("loaded CausalGame SCM is not from pinned checkout")
        source = inspect.getsource(type(self.action_space)._execute_submit).encode()
        if hashlib.sha256(source).hexdigest() != self.expected_submit_method_sha256:
            raise ValueError("CausalGame _execute_submit source hash mismatch")

    def reserve(self, binding: ResourceBinding) -> None:
        if not isinstance(binding, ResourceBinding):
            raise TypeError("binding must be ResourceBinding")
        envelope = {"binding": binding.to_dict(), "digest": binding.digest()}
        with self._lock:
            if self.reservation_path.exists():
                raw = _exact(
                    json.loads(self.reservation_path.read_text(encoding="utf-8")),
                    {"binding", "digest"},
                    "CausalGame reservation",
                )
                existing = ResourceBinding.from_dict(raw["binding"])
                if raw["digest"] != existing.digest():
                    raise ValueError("CausalGame reservation digest mismatch")
                if existing != binding:
                    raise RuntimeError("CausalGame Stage-2 resource is already reserved")
                self._reservation = existing
                return
            write_json_atomic(self.reservation_path, envelope)
            self._reservation = binding

    def evaluate(
        self, binding: ResourceBinding, submission: FrozenCausalGameSubmission
    ) -> CausalGameEvaluation:
        if not isinstance(binding, ResourceBinding):
            raise TypeError("binding must be ResourceBinding")
        if not isinstance(submission, FrozenCausalGameSubmission):
            raise TypeError("submission must be FrozenCausalGameSubmission")
        with self._lock:
            self.reserve(binding)
            if self._reservation != binding:
                raise ValueError("unknown CausalGame resource binding")
            if self.evaluation_path.exists():
                raw = _exact(
                    json.loads(self.evaluation_path.read_text(encoding="utf-8")),
                    {"binding_digest", "evaluation", "digest"},
                    "CausalGame evaluation envelope",
                )
                evaluation = CausalGameEvaluation.from_dict(raw["evaluation"])
                if raw["digest"] != canonical_digest(raw["evaluation"]):
                    raise ValueError("CausalGame evaluation digest mismatch")
                if raw["binding_digest"] != binding.digest():
                    raise RuntimeError("stored evaluation belongs to another binding")
                if evaluation.submission_digest != submission.digest():
                    raise RuntimeError("stored evaluation belongs to another submission")
                return evaluation
            evaluation = self._execute_official(submission)
            payload = evaluation.to_dict()
            write_json_atomic(
                self.evaluation_path,
                {
                    "binding_digest": binding.digest(),
                    "evaluation": payload,
                    "digest": canonical_digest(payload),
                },
            )
            return evaluation

    def _execute_official(
        self, submission: FrozenCausalGameSubmission
    ) -> CausalGameEvaluation:
        if submission.upstream_repository != UPSTREAM_REPOSITORY:
            raise ValueError("submission repository differs from canonical upstream")
        if submission.upstream_commit != self.expected_commit:
            raise ValueError("submission commit differs from trusted backend pin")
        if submission.upstream_action_space_sha256 != self.expected_action_space_sha256:
            raise ValueError("submission action-space hash differs from backend pin")
        if submission.upstream_submit_method_sha256 != self.expected_submit_method_sha256:
            raise ValueError("submission submit-method hash differs from backend pin")
        scenario_dir = self.upstream_checkout / "experiments" / submission.scenario
        scenario_path = scenario_dir / "game.json"
        action_config_path = scenario_dir / "action_space.json"
        if not scenario_path.is_file() or not action_config_path.is_file():
            raise FileNotFoundError(
                f"missing pinned upstream scenario files: {scenario_dir}"
            )
        if _file_sha256(scenario_path) != submission.scenario_config_sha256:
            raise ValueError("submission scenario config hash differs from checkout")
        if _file_sha256(action_config_path) != submission.action_space_config_sha256:
            raise ValueError("submission action-space config hash differs from checkout")
        scenario_config = json.loads(scenario_path.read_text(encoding="utf-8"))
        if canonical_digest(self.action_space.config) != canonical_digest(scenario_config):
            raise ValueError("official action-space instance has a different game config")
        configured_scenario = self.action_space.config.get("experiment", {}).get("name")
        if configured_scenario != submission.scenario:
            raise ValueError("official action-space instance has a different scenario")
        if self.action_space.stage2_fleet_size != submission.stage2_fleet_size:
            raise ValueError("submission fleet size differs from official action space")
        if not math.isclose(
            float(self.action_space.victory_threshold),
            submission.victory_threshold,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError("submission threshold differs from official action space")

        module = importlib.import_module(type(self.action_space).__module__)
        submit_action = module.SubmitAction
        original_judge = module.judge_survival
        outcomes: list[int] = []

        def capture_judgment(state: Any) -> Any:
            judgment = original_judge(state)
            outcomes.append(1 if judgment.survived else 0)
            return judgment

        with _INSTRUMENTATION_LOCK:
            previous_random_state = random.getstate()
            previous_numpy_state = np.random.get_state()
            module.judge_survival = capture_judgment
            random.seed(self.evaluation_seed)
            np.random.seed(_numpy_seed(self.evaluation_seed, "stage2_evaluation"))
            try:
                result = self.action_space.execute(
                    submit_action(
                        design=dict(submission.design),
                        equipment=dict(submission.equipment),
                    )
                )
            finally:
                random.setstate(previous_random_state)
                np.random.set_state(previous_numpy_state)
                module.judge_survival = original_judge

        if not getattr(result, "success", False):
            raise RuntimeError(f"official CausalGame submission failed: {result.error}")
        if len(outcomes) != int(result.fleet_size):
            raise RuntimeError(
                "pinned outcome instrumentation did not observe exactly one judgment "
                "per Stage-2 drone"
            )
        return CausalGameEvaluation(
            submission_digest=submission.digest(),
            evaluation_seed=self.evaluation_seed,
            fleet_size=int(result.fleet_size),
            survived=int(result.survived),
            survival_rate=float(result.survival_rate),
            final_score=float(result.final_score),
            victory=bool(result.victory),
            victory_threshold=float(result.victory_threshold),
            outcomes=tuple(outcomes),
            upstream_commit=self.expected_commit,
            upstream_action_space_sha256=self.expected_action_space_sha256,
            upstream_submit_method_sha256=self.expected_submit_method_sha256,
        )


def make_survival_claim(submission: FrozenCausalGameSubmission) -> Claim:
    """Create the frozen EvidenceTree claim; native score remains out-of-band."""

    if not isinstance(submission, FrozenCausalGameSubmission):
        raise TypeError("submission must be FrozenCausalGameSubmission")
    threshold = submission.victory_threshold
    submission_digest = submission.digest()
    return Claim(
        statement=(
            "The frozen design bound by submission SHA-256 "
            f"{submission_digest} has Stage-2 survival probability exceeding "
            f"{threshold:.6g}."
        ),
        population=(
            f"official CausalGame {submission.scenario} Stage-2 drones under commit "
            f"{submission.upstream_commit}, submission {submission_digest}"
        ),
        endpoint=SURVIVAL_ENDPOINT,
        estimand="probability",
        hypothesis=OneSidedHypothesis("greater", threshold),
        metadata={
            "adapter_schema_version": ADAPTER_SCHEMA_VERSION,
            "submission_digest": submission.digest(),
            "predicted_survival_rate": submission.predicted_survival_rate,
            "predicted_victory": submission.predicted_victory,
            "native_score_is_separate": True,
        },
    )


@dataclass(frozen=True)
class CausalGameEvaluationReceipt:
    binding: ResourceBinding
    submission: FrozenCausalGameSubmission
    evaluation: CausalGameEvaluation
    provider_id: str = PROVIDER_ID
    schema_version: str = RECEIPT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RECEIPT_SCHEMA_VERSION:
            raise ValueError("unsupported CausalGame receipt schema")
        if self.provider_id != PROVIDER_ID:
            raise ValueError("unsupported CausalGame receipt provider")
        if self.binding.provider_id != self.provider_id:
            raise ValueError("receipt binding provider mismatch")
        if self.binding.resource_id != self.submission.resource_id:
            raise ValueError("receipt binding resource mismatch")
        if self.evaluation.submission_digest != self.submission.digest():
            raise ValueError("receipt evaluation submission mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provider_id": self.provider_id,
            "binding": self.binding.to_dict(),
            "submission": self.submission.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: object) -> CausalGameEvaluationReceipt:
        data = _exact(
            raw,
            {"schema_version", "provider_id", "binding", "submission", "evaluation"},
            "CausalGame evaluation receipt",
        )
        return cls(
            schema_version=data["schema_version"],
            provider_id=data["provider_id"],
            binding=ResourceBinding.from_dict(data["binding"]),
            submission=FrozenCausalGameSubmission.from_dict(data["submission"]),
            evaluation=CausalGameEvaluation.from_dict(data["evaluation"]),
        )

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    def observation_id(self, position: int) -> str:
        _positive_int(position, "observation position")
        return f"causalgame-stage2-v1:{self.digest()}:{position:04d}"


class CausalGameReceiptStore:
    def __init__(self, root: str | Path, *, create: bool = True) -> None:
        self.root = Path(root).expanduser().resolve()
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        elif not self.root.is_dir():
            raise FileNotFoundError(f"missing CausalGame receipt directory: {self.root}")
        self._lock = RLock()

    @property
    def path(self) -> Path:
        return self.root / "stage2-evaluation-receipt.json"

    def record(self, receipt: CausalGameEvaluationReceipt) -> CausalGameEvaluationReceipt:
        if not isinstance(receipt, CausalGameEvaluationReceipt):
            raise TypeError("receipt must be CausalGameEvaluationReceipt")
        envelope = {"receipt": receipt.to_dict(), "digest": receipt.digest()}
        with self._lock:
            if self.path.exists():
                existing = self.load()
                if existing != receipt:
                    raise RuntimeError("conflicting CausalGame Stage-2 evaluation receipt")
                return existing
            write_json_atomic(self.path, envelope)
        return receipt

    def load(self) -> CausalGameEvaluationReceipt:
        if not self.path.is_file():
            raise FileNotFoundError(f"missing CausalGame receipt: {self.path}")
        raw = _exact(
            json.loads(self.path.read_text(encoding="utf-8")),
            {"receipt", "digest"},
            "CausalGame receipt envelope",
        )
        receipt = CausalGameEvaluationReceipt.from_dict(raw["receipt"])
        if raw["digest"] != receipt.digest():
            raise ValueError("CausalGame receipt digest mismatch")
        return receipt


class CausalGameStage2Provider:
    """EvidenceTree provider for one frozen official Stage-2 fleet resource."""

    provider_id = PROVIDER_ID
    provider_version = "1"

    def __init__(
        self,
        *,
        submission: FrozenCausalGameSubmission,
        backend: TrustedCausalGameBackend,
        receipt_dir: str | Path,
        declared_access_mode: str = "gated",
        inference_mode: str = "strict_inference",
    ) -> None:
        if not isinstance(submission, FrozenCausalGameSubmission):
            raise TypeError("submission must be FrozenCausalGameSubmission")
        if not callable(getattr(backend, "reserve", None)) or not callable(
            getattr(backend, "evaluate", None)
        ):
            raise TypeError("backend must implement reserve and evaluate")
        if declared_access_mode not in ("attested", "gated"):
            raise ValueError("declared_access_mode must be attested or gated")
        if inference_mode not in ("strict_inference", "integration_diagnostic"):
            raise ValueError(
                "inference_mode must be strict_inference or integration_diagnostic"
            )
        seed_mode = _text(
            getattr(backend, "evaluation_seed_mode", None),
            "backend.evaluation_seed_mode",
        )
        explicit_commitment = getattr(backend, "provider_evaluation_seed_commitment", None)
        legacy_commitment = getattr(backend, "evaluation_seed_commitment", None)
        if explicit_commitment is None and legacy_commitment is None:
            raise ValueError("backend must expose a provider seed commitment")
        if explicit_commitment is None:
            explicit_commitment = legacy_commitment
        provider_commitment = _sha256(
            explicit_commitment,
            "backend.provider_evaluation_seed_commitment",
        )
        if (
            legacy_commitment is not None
            and _sha256(legacy_commitment, "backend.evaluation_seed_commitment")
            != provider_commitment
        ):
            raise ValueError("backend provider and legacy seed commitments differ")
        if inference_mode == "strict_inference" and seed_mode != STRICT_SEED_MODE:
            raise ValueError(
                "strict inference requires a provider-randomized uint64 evaluation seed"
            )
        self.submission = FrozenCausalGameSubmission.from_dict(submission.to_dict())
        self.backend = backend
        self.receipts = CausalGameReceiptStore(receipt_dir)
        self.declared_access_mode = declared_access_mode
        self.inference_mode = inference_mode
        self.evaluation_seed_mode = seed_mode
        self.provider_evaluation_seed_commitment = provider_commitment
        self.resource_id = self.submission.resource_id
        self.claim = make_survival_claim(self.submission)
        self._reservation: ResourceBinding | None = None

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        if Claim.from_dict(claim.to_dict()) != self.claim:
            raise ValueError("CausalGame provider is bound to a different frozen claim")
        strict_inference = self.inference_mode == "strict_inference"
        validity_status = (
            "provider_randomization_asserted_benchmark_rng_assumption"
            if strict_inference
            else "not_established_fixed_seed_reference"
        )
        conditional_null_assumption = (
            "Under the null and the benchmark RNG model, the provider samples and "
            "hides an independent uniform uint64 seed after submission freeze; each "
            "next official Stage-2 drone then has conditional survival probability at "
            "most the scenario victory threshold. The pinned simulator's module-global "
            "Python random and NumPy random streams are treated as the benchmark's "
            "declared stochastic generators."
            if strict_inference
            else "No conditional-validity claim is made for this fixed-seed integration "
            "diagnostic. Its e-value trace is descriptive plumbing output only."
        )
        contract = MeasurementContract(
            contract_id=f"causalgame-stage2-survival:{self.submission.digest()[:20]}",
            endpoint=SURVIVAL_ENDPOINT,
            experimental_unit="one drone in the official one-shot Stage-2 fleet",
            observation=ObservationModel("bernoulli"),
            measurement=(
                "The pinned official CausalGame simulator judges the frozen design; the "
                "adapter emits 1 for RETURNED and 0 for DESTROYED in official order."
            ),
            support_justification=(
                "The pinned instrumentation delegates every judgment to the official "
                "judge and rejects any non-Boolean or aggregate-inconsistent sequence."
            ),
            conditional_null_assumption=conditional_null_assumption,
            metadata={
                "adapter_schema_version": ADAPTER_SCHEMA_VERSION,
                "upstream_commit": self.submission.upstream_commit,
                "outcome_seam": OUTCOME_SEAM,
                "native_score_is_separate": True,
                "inference_mode": self.inference_mode,
                "conditional_validity_status": validity_status,
                "evaluation_seed_mode": self.evaluation_seed_mode,
                "rng_policy": RNG_POLICY,
            },
        )
        protocol = VerificationProtocol(
            design_id=f"causalgame-stage2-gated:{self.submission.digest()[:20]}",
            method="one-shot official CausalGame Stage-2 fleet evaluation",
            comparison=(
                "frozen design survival probability versus official victory threshold"
            ),
            measurement_contract_id=contract.contract_id,
            experimental_allocation={
                "scheme": "official_stage2_fleet_order",
                "submission_digest": self.submission.digest(),
                "stage2_fleet_size": self.submission.stage2_fleet_size,
                "provider_evaluation_seed_commitment": _sha256(
                    self.provider_evaluation_seed_commitment,
                    "provider.provider_evaluation_seed_commitment",
                ),
                "provider_evaluation_seed_commitment_scheme": (
                    PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME
                ),
                # Compatibility alias used by adapter-v1 artifacts. In this provider
                # context it has always denoted the provider-domain commitment.
                "evaluation_seed_commitment": _sha256(
                    self.provider_evaluation_seed_commitment,
                    "provider.provider_evaluation_seed_commitment",
                ),
                "legacy_evaluation_seed_commitment_alias_of": (
                    "provider_evaluation_seed_commitment"
                ),
                "evaluation_seed_mode": self.evaluation_seed_mode,
                "rng_policy": RNG_POLICY,
            },
            information_boundary=(
                "The investigator can freeze a final design and prediction but has no "
                "Stage-2 submit tool. Only EvidenceTree collect can invoke the trusted "
                "official action-space backend after activation."
            ),
            maximum_observations=self.submission.stage2_fleet_size,
            metadata={
                "upstream_repository": self.submission.upstream_repository,
                "upstream_commit": self.submission.upstream_commit,
                "upstream_action_space_sha256": (
                    self.submission.upstream_action_space_sha256
                ),
                "upstream_submit_method_sha256": (
                    self.submission.upstream_submit_method_sha256
                ),
                "outcome_seam": OUTCOME_SEAM,
                "seam_status": "narrow_pinned_patch_required_no_upstream_callback",
                "inference_mode": self.inference_mode,
                "conditional_validity_status": validity_status,
                "rng_policy": RNG_POLICY,
            },
        )
        return ConfirmationPlan(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            resource_id=self.resource_id,
            declared_access_mode=self.declared_access_mode,
            measurement_contract=contract,
            protocol=protocol,
            metadata={
                "adapter_schema_version": ADAPTER_SCHEMA_VERSION,
                "submission_digest": self.submission.digest(),
                "predicted_survival_rate": self.submission.predicted_survival_rate,
                "predicted_victory": self.submission.predicted_victory,
                "native_score_is_separate": True,
                "inference_mode": self.inference_mode,
                "conditional_validity_status": validity_status,
                "evaluation_seed_mode": self.evaluation_seed_mode,
                "rng_policy": RNG_POLICY,
            },
        )

    def reserve(self, binding: ResourceBinding) -> None:
        if not isinstance(binding, ResourceBinding):
            raise TypeError("binding must be ResourceBinding")
        if (
            binding.provider_id != self.provider_id
            or binding.resource_id != self.resource_id
        ):
            raise ValueError("binding names another CausalGame provider or resource")
        if self._reservation is not None and self._reservation != binding:
            raise RuntimeError("CausalGame resource is already reserved")
        self.backend.reserve(binding)
        self._reservation = binding

    def stream(self, binding: ResourceBinding) -> Iterable[ConfirmationObservation]:
        if self._reservation != binding:
            raise ValueError("unknown CausalGame resource binding")
        evaluation = self.backend.evaluate(binding, self.submission)
        receipt = self.receipts.record(
            CausalGameEvaluationReceipt(
                binding=binding,
                submission=self.submission,
                evaluation=evaluation,
            )
        )
        for position, outcome in enumerate(evaluation.outcomes, start=1):
            yield ConfirmationObservation(
                position=position,
                observation_id=receipt.observation_id(position),
                value=float(outcome),
            )

    def native_evaluation(self) -> CausalGameEvaluation:
        """Host-side native score; this is not an EvidenceTree status."""

        return self.receipts.load().evaluation


def verify_causalgame_sidecar(
    run_dir: str | Path,
    receipt_dir: str | Path,
    *,
    verification_id: str | None = None,
    allow_partial_collection: bool = False,
) -> dict[str, Any]:
    """Bind the protected native receipt to strict core replay and its ledger prefix."""

    if not isinstance(allow_partial_collection, bool):
        raise TypeError("allow_partial_collection must be Boolean")
    run_path = Path(run_dir).expanduser().resolve()
    core = verify_run(run_path)
    snapshot = load_snapshot(run_path)
    candidates = []
    for candidate_id, view in snapshot.verifications.items():
        if verification_id is not None and candidate_id != verification_id:
            continue
        if view.plan.get("provider_id") == PROVIDER_ID:
            candidates.append((candidate_id, view))
    if len(candidates) != 1:
        raise ValueError("expected exactly one CausalGame Stage-2 verification")
    selected_id, view = candidates[0]
    receipt = CausalGameReceiptStore(receipt_dir, create=False).load()
    if receipt.binding.to_dict() != view.binding:
        raise ValueError("CausalGame receipt binding differs from replayed ledger")
    plan_metadata = view.plan.get("metadata", {})
    if plan_metadata.get("submission_digest") != receipt.submission.digest():
        raise ValueError("CausalGame receipt submission differs from frozen plan")
    if receipt.evaluation.submission_digest != receipt.submission.digest():
        raise ValueError("CausalGame evaluation is not bound to its submission")
    if len(view.observations) > receipt.evaluation.fleet_size:
        raise ValueError("ledger contains more observations than the native fleet")
    is_full_collection = len(view.observations) == receipt.evaluation.fleet_size
    if not is_full_collection and not allow_partial_collection:
        raise ValueError(
            "ledger contains only a prefix of the completed native fleet; pass "
            "allow_partial_collection=True only for an explicitly bounded partial audit"
        )
    for observation in view.observations:
        position = _positive_int(observation.get("position"), "ledger observation position")
        expected_value = float(receipt.evaluation.outcomes[position - 1])
        if observation.get("observation_id") != receipt.observation_id(position):
            raise ValueError("CausalGame ledger observation ID differs from receipt")
        if observation.get("value") != expected_value:
            raise ValueError("CausalGame ledger observation value differs from receipt")
    return {
        "core_replay": core,
        "sidecar_verified": True,
        "verification_id": selected_id,
        "receipt_digest": receipt.digest(),
        "submission_digest": receipt.submission.digest(),
        "ledger_observations": len(view.observations),
        "native_fleet_size": receipt.evaluation.fleet_size,
        "collection_scope": "full_fleet" if is_full_collection else "bounded_partial",
        "full_fleet_ledger_verified": is_full_collection,
        "native_result": {
            "fleet_size": receipt.evaluation.fleet_size,
            "survived": receipt.evaluation.survived,
            "survival_rate": receipt.evaluation.survival_rate,
            "final_score": receipt.evaluation.final_score,
            "victory": receipt.evaluation.victory,
            "victory_threshold": receipt.evaluation.victory_threshold,
        },
        "evidence_tree_state": view.state,
        "evidence_tree_log_e_value": view.log_e_value,
        "native_score_is_separate": True,
        "outcome_seam": OUTCOME_SEAM,
    }


__all__ = [
    "ADAPTER_SCHEMA_VERSION",
    "CausalGameEvaluation",
    "CausalGameEvaluationReceipt",
    "CausalGameInvestigatorSurface",
    "CausalGameReceiptStore",
    "CausalGameStage2Provider",
    "CausalGameSubmissionFreezer",
    "FrozenCausalGameSubmission",
    "OUTCOME_SEAM",
    "PinnedActionSpaceBackend",
    "REFERENCE_SEED_MODE",
    "RNG_POLICY",
    "STRICT_SEED_MODE",
    "SUPPORTED_SCENARIOS",
    "UPSTREAM_ACTION_SPACE_SHA256",
    "UPSTREAM_COMMIT",
    "UPSTREAM_OBSERVED_MIRROR",
    "UPSTREAM_REPOSITORY",
    "UPSTREAM_SUBMIT_METHOD_SHA256",
    "make_survival_claim",
    "verify_causalgame_sidecar",
]
