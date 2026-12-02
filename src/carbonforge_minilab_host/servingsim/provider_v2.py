"""Trusted assembly for the continuous LLMServingSim laboratory.

The public investigator process never imports this module.  It runs in the
provider process, where it binds the Version 2 exploratory instrument to the
pinned simulator and creates one-shot EvidenceTree confirmation resources.
Every generated artifact, cache entry, reservation, and ledger is confined to
an explicitly configured scratch root.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from carbonforge_minilab_host.servingsim.claims_v2 import (
    INTERACTION_OBSERVATIONS_PER_RESOURCE,
    RULE_OBSERVATIONS_PER_RESOURCE,
    ConditionalPolicyRuleClaim,
    FactorInteractionClaim,
    ServingClaim,
    ServingEvidenceTreeFacade,
    compile_serving_confirmation_plan,
    serving_claim_from_ir,
)
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ArtifactLevel,
    ExecutionPlan,
    ExperimentOutput,
    ExperimentRequest,
    ExperimentState,
    FileContentAddressedCache,
    InstrumentError,
    PolicyRunOutput,
    ResolvedWorkload,
    ServingSimInstrumentMCP,
    ServingSimInstrumentService,
)
from carbonforge_minilab_host.servingsim.lab_v2_bridge import ContinuousLabFacades
from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    ENERGY_SAVING_MARGIN,
    LLMSERVINGSIM_COMMIT,
    LLMSERVINGSIM_TAG,
    P95_LATENCY_TOLERANCE,
    PublicRunMeasurements,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
    canonical_policies,
)
from evidence_tree import ELOND, EvidenceTree
from evidence_tree.ir import Claim
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)

PROVIDER_CONFIG_VERSION = "evidencetree.llmservingsim-provider.v2"
REFERENCE_ROW_VERSION = "evidencetree.llmservingsim-reference-row.v2"
RESERVATION_VERSION = "evidencetree.llmservingsim-sealed-reservation.v1"
OBSERVATION_VERSION = "evidencetree.llmservingsim-sealed-observation.v1"
PROVIDER_ID = "evidencetree.llmservingsim-sealed-v2"
PROVIDER_VERSION = "2"

_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_REFERENCE_FIELDS = {
    "schema_version",
    "context",
    "policy_id",
    "realization",
    "measurements",
    "historical_provenance",
    "historical_only",
    "confirmation_evidence",
    "generated_by_v2_provider",
}
_HISTORICAL_PROVENANCE_FIELDS = {
    "source_lineage",
    "source_run_id",
    "source_receipt_sha256",
    "source_bank_sha256",
    "llmservingsim_commit",
    "container_digest",
    "profile_sha256",
}


def _exact(raw: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ValueError(f"{label} fields must be exactly {sorted(fields)}")
    return raw


def _identifier(raw: object, label: str) -> str:
    if not isinstance(raw, str) or _ID_RE.fullmatch(raw) is None:
        raise ValueError(f"{label} must match {_ID_RE.pattern}")
    return raw


def _positive_integer(raw: object, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"{label} must be a positive integer")
    return raw


def _nonnegative_integer(raw: object, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return raw


def _alpha(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("evidence.alpha must be a finite number in (0, 1)")
    value = float(raw)
    if not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("evidence.alpha must be a finite number in (0, 1)")
    return value


def _sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return raw


def _write_once(path: Path, value: object) -> None:
    encoded = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise FileExistsError(f"different immutable provider state exists: {path.name}")
        return
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _append_fsync(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(canonical_json(value) + "\n")
        output.flush()
        os.fsync(output.fileno())
    os.chmod(path, 0o600)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def require_scratch_root(raw: object) -> Path:
    """Resolve a configured root and reject HOME or an unapproved filesystem."""

    if not isinstance(raw, str) or not raw or raw.startswith("~"):
        raise ValueError("run_root must be an absolute scratch path")
    lexical = Path(raw)
    if not lexical.is_absolute():
        raise ValueError("run_root must be an absolute scratch path")
    root = lexical.resolve()
    if root == Path("/") or len(root.parts) < 3:
        raise ValueError("run_root is too broad")
    home = Path.home().resolve()
    if root == home or _is_relative_to(root, home):
        raise ValueError("run_root cannot use HOME")
    anchors: list[Path] = []
    for name in ("SLURM_TMPDIR", "RUN_ROOT"):
        value = os.environ.get(name)
        if value:
            anchor = Path(value).resolve()
            if anchor != home and not _is_relative_to(anchor, home):
                anchors.append(anchor)
    private_tmp = Path("/private/tmp")
    if private_tmp.is_dir():
        anchors.append(private_tmp.resolve())
    if not anchors or not any(
        root == anchor or _is_relative_to(root, anchor) for anchor in anchors
    ):
        raise ValueError("run_root must be beneath SLURM_TMPDIR or configured RUN_ROOT")
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("run_root must be a real directory")
    return root


def _path_in_root(
    raw: object,
    root: Path,
    label: str,
    *,
    kind: Literal["file", "directory", "output"],
) -> Path:
    if not isinstance(raw, str) or not raw or raw.startswith("~"):
        raise ValueError(f"{label} must be an absolute path beneath run_root")
    lexical = Path(raw)
    if not lexical.is_absolute():
        raise ValueError(f"{label} must be an absolute path beneath run_root")
    path = lexical.resolve()
    if path == root or not _is_relative_to(path, root):
        raise ValueError(f"{label} must be a child of run_root")
    if lexical.is_symlink():
        raise ValueError(f"{label} cannot be a symlink")
    if kind == "file" and not path.is_file():
        raise FileNotFoundError(f"missing {label}")
    if kind == "directory" and not path.is_dir():
        raise FileNotFoundError(f"missing {label}")
    if kind == "output":
        path.mkdir(parents=True, exist_ok=True)
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"{label} must be a real directory")
    return path


@dataclass(frozen=True)
class WorkloadSpec:
    workload_key: str
    generator_index: int
    realization: int
    context: WorkloadFactors

    def __post_init__(self) -> None:
        _identifier(self.workload_key, "workload_key")
        _nonnegative_integer(self.generator_index, "generator_index")
        _nonnegative_integer(self.realization, "realization")
        if not isinstance(self.context, WorkloadFactors):
            raise ValueError("workload context must use WorkloadFactors")

    @classmethod
    def from_dict(cls, raw: object) -> WorkloadSpec:
        data = _exact(
            raw,
            {"workload_key", "generator_index", "realization", "context"},
            "workload catalog entry",
        )
        return cls(
            _identifier(data["workload_key"], "workload_key"),
            _nonnegative_integer(data["generator_index"], "generator_index"),
            _nonnegative_integer(data["realization"], "realization"),
            WorkloadFactors.from_dict(data["context"]),
        )


@dataclass(frozen=True)
class FactorialRound:
    workloads: Mapping[WorkloadFactors, str]

    def __post_init__(self) -> None:
        values = dict(self.workloads)
        if set(values) != set(canonical_factor_grid()):
            raise ValueError("each factorial round must contain all eight contexts")
        object.__setattr__(self, "workloads", MappingProxyType(values))


@dataclass(frozen=True)
class ConfirmationResourceSpec:
    resource_id: str
    target_schedule: tuple[str, ...]
    factorial_rounds: tuple[FactorialRound, ...]
    factor_pair_draws: Mapping[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        _identifier(self.resource_id, "resource_id")
        if len(self.target_schedule) != RULE_OBSERVATIONS_PER_RESOURCE:
            raise ValueError(
                "confirmation target_schedule must contain "
                f"{RULE_OBSERVATIONS_PER_RESOURCE} workloads"
            )
        if len(self.factorial_rounds) != INTERACTION_OBSERVATIONS_PER_RESOURCE:
            raise ValueError(
                "confirmation factorial_rounds must contain "
                f"{INTERACTION_OBSERVATIONS_PER_RESOURCE} rounds"
            )
        draws = {key: tuple(value) for key, value in self.factor_pair_draws.items()}
        if set(draws) != {"prefix_reuse", "arrival_pattern", "request_mix"}:
            raise ValueError("factor_pair_draws must cover the three workload factors")
        if any(
            len(values) != INTERACTION_OBSERVATIONS_PER_RESOURCE
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value < 4
                for value in values
            )
            for values in draws.values()
        ):
            raise ValueError("factor_pair_draws must contain eight draws in [0, 3]")
        object.__setattr__(self, "factor_pair_draws", MappingProxyType(draws))


@dataclass(frozen=True)
class ProviderConfig:
    episode_id: str
    run_root: Path
    workspace_root: Path
    engine: str
    image: Path
    source: Path
    python_deps: Path
    catalog: Mapping[str, WorkloadSpec]
    controlled_schedule: Mapping[WorkloadFactors, tuple[str, ...]]
    target_schedule: tuple[str, ...]
    confirmation_resources: tuple[ConfirmationResourceSpec, ...]
    reference_rows: tuple[Mapping[str, object], ...]
    experiment_quota: int
    policy_run_quota: int
    claim_quota: int
    procedure: Literal["e_lond"]
    alpha: float
    design_binding: Mapping[str, str]
    config_sha256: str


def _schedule_keys(raw: object, label: str) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be an array")
    keys = tuple(_identifier(item, f"{label} workload key") for item in raw)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"{label} must contain unique workload keys")
    return keys


def _validate_schedule_keys(
    keys: Sequence[str],
    catalog: Mapping[str, WorkloadSpec],
    *,
    context: WorkloadFactors | None = None,
) -> None:
    for key in keys:
        if key not in catalog:
            raise ValueError(f"schedule references unknown workload key {key}")
        if context is not None and catalog[key].context != context:
            raise ValueError(f"workload {key} does not match its scheduled context")


def _load_reference_rows(path: Path) -> tuple[Mapping[str, object], ...]:
    from benchmarks.llmservingsim_discovery.infra.pins import load_pins

    expected_profiles = load_pins()["simulator_inputs"][
        "provenance_profile_sha256"
    ]
    payload = path.read_bytes()
    if not payload or not payload.endswith(b"\n"):
        raise ValueError("historical reference must be nonempty canonical JSONL")
    rows: list[Mapping[str, object]] = []
    combinations: list[tuple[WorkloadFactors, ServingPolicyId]] = []
    for line in payload.splitlines():
        raw = json.loads(line)
        data = _exact(raw, _REFERENCE_FIELDS, "historical reference row")
        if (canonical_json(raw) + "\n").encode() != line + b"\n":
            raise ValueError("historical reference rows must use canonical JSON")
        if data["schema_version"] != REFERENCE_ROW_VERSION:
            raise ValueError("historical reference row has an unsupported schema")
        context = WorkloadFactors.from_dict(data["context"])
        policy_id = ServingPolicyId(data["policy_id"])
        if data["realization"] != 0:
            raise ValueError("historical reference must use frozen realization zero")
        measurements = PublicRunMeasurements.from_dict(data["measurements"])
        provenance = _exact(
            data["historical_provenance"],
            _HISTORICAL_PROVENANCE_FIELDS,
            "historical provenance",
        )
        if (
            provenance["source_lineage"] != "v13"
            or not isinstance(provenance["source_run_id"], str)
            or not provenance["source_run_id"].strip()
        ):
            raise ValueError("historical reference must retain its v13 source lineage")
        for field in ("source_receipt_sha256", "source_bank_sha256"):
            if (
                not isinstance(provenance[field], str)
                or _SHA256_RE.fullmatch(provenance[field]) is None
            ):
                raise ValueError(f"historical provenance {field} is not a SHA-256")
        if (
            provenance["llmservingsim_commit"] != LLMSERVINGSIM_COMMIT
            or provenance["container_digest"] != ASTRASIM_CONTAINER_DIGEST
            or provenance["profile_sha256"] != expected_profiles
        ):
            raise ValueError("historical reference changed the pinned simulator identity")
        if (
            data["historical_only"] is not True
            or data["confirmation_evidence"] is not False
            or data["generated_by_v2_provider"] is not False
        ):
            raise ValueError("historical reference must retain explicit v13 lineage")
        # Reuse the public run schema as a final numerical/provenance check while
        # preserving the richer historical row unchanged for export.
        PolicyRunOutput(
            policy_id,
            measurements,
            {
                "llmservingsim_tag": LLMSERVINGSIM_TAG,
                "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
                "container_digest": ASTRASIM_CONTAINER_DIGEST,
                "policy_id": policy_id.value,
                "profile_sha256": provenance["profile_sha256"],
            },
        )
        combinations.append((context, policy_id))
        rows.append(MappingProxyType(json.loads(canonical_json(raw))))
    expected = {
        (context, policy)
        for context in canonical_factor_grid()
        for policy in ServingPolicyId
    }
    if len(combinations) != 32 or set(combinations) != expected:
        raise ValueError("historical reference must contain each context-policy cell once")
    return tuple(rows)


def _scientific_config_digest(
    raw: Mapping[str, Any], *, reference_jsonl_sha256: str
) -> str:
    """Bind scientific inputs while excluding allocation-specific path names."""

    simulator = raw["simulator"]
    return _sha256(
        {
            "schema_version": raw["schema_version"],
            "episode_id": raw["episode_id"],
            "simulator": {
                "engine": simulator["engine"],
                "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
                "container_digest": ASTRASIM_CONTAINER_DIGEST,
            },
            "workload_catalog": raw["workload_catalog"],
            "exploratory": raw["exploratory"],
            "confirmation_resources": raw["confirmation_resources"],
            "reference_jsonl_sha256": reference_jsonl_sha256,
            "quotas": raw["quotas"],
            "evidence": raw["evidence"],
            "design_binding": raw["design_binding"],
        }
    )


def load_provider_config(path: str | Path) -> ProviderConfig:
    """Load and cross-check the provider-only laboratory configuration."""

    config_path = Path(path).resolve()
    raw = _exact(
        _read_json(config_path),
        {
            "schema_version",
            "episode_id",
            "run_root",
            "workspace_root",
            "simulator",
            "workload_catalog",
            "exploratory",
            "confirmation_resources",
            "reference_jsonl",
            "quotas",
            "evidence",
            "design_binding",
        },
        "provider config",
    )
    if raw["schema_version"] != PROVIDER_CONFIG_VERSION:
        raise ValueError("unsupported provider config schema")
    root = require_scratch_root(raw["run_root"])
    if config_path == root or not _is_relative_to(config_path, root):
        raise ValueError("provider config must itself be beneath run_root")
    if config_path.is_symlink() or not config_path.is_file():
        raise ValueError("provider config must be a real file")
    workspace = _path_in_root(
        raw["workspace_root"], root, "workspace_root", kind="output"
    )
    simulator = _exact(
        raw["simulator"],
        {"engine", "image", "source", "python_deps"},
        "simulator",
    )
    engine = simulator["engine"]
    if engine not in {"apptainer", "singularity"}:
        raise ValueError("simulator.engine must be 'apptainer' or 'singularity'")
    image = _path_in_root(simulator["image"], root, "simulator.image", kind="file")
    source = _path_in_root(
        simulator["source"], root, "simulator.source", kind="directory"
    )
    python_deps = _path_in_root(
        simulator["python_deps"], root, "simulator.python_deps", kind="directory"
    )
    if not isinstance(raw["workload_catalog"], list):
        raise ValueError("workload_catalog must be an array")
    specs = tuple(WorkloadSpec.from_dict(item) for item in raw["workload_catalog"])
    catalog = {item.workload_key: item for item in specs}
    if len(catalog) != len(specs):
        raise ValueError("workload_catalog contains duplicate workload keys")
    if len({item.generator_index for item in specs}) != len(specs):
        raise ValueError("workload_catalog contains duplicate generator indices")

    quotas = _exact(
        raw["quotas"], {"experiments", "policy_runs", "claims"}, "quotas"
    )
    experiment_quota = _positive_integer(quotas["experiments"], "quotas.experiments")
    policy_run_quota = _positive_integer(quotas["policy_runs"], "quotas.policy_runs")
    claim_quota = _positive_integer(quotas["claims"], "quotas.claims")
    if (experiment_quota, policy_run_quota, claim_quota) != (8, 16, 4):
        raise ValueError("provider quotas must be the fixed v2 values 8/16/4")

    exploratory = _exact(
        raw["exploratory"],
        {"controlled_schedule", "target_schedule"},
        "exploratory",
    )
    controlled_raw = exploratory["controlled_schedule"]
    if not isinstance(controlled_raw, list):
        raise ValueError("controlled_schedule must be an array")
    controlled: dict[WorkloadFactors, tuple[str, ...]] = {}
    for item in controlled_raw:
        entry = _exact(item, {"context", "workload_keys"}, "controlled schedule entry")
        context = WorkloadFactors.from_dict(entry["context"])
        if context in controlled:
            raise ValueError("controlled_schedule contains a duplicate context")
        keys = _schedule_keys(entry["workload_keys"], "controlled schedule entry")
        if len(keys) < experiment_quota:
            raise ValueError(
                "each controlled context needs one workload per experiment slot"
            )
        _validate_schedule_keys(keys, catalog, context=context)
        controlled[context] = keys
    if set(controlled) != set(canonical_factor_grid()):
        raise ValueError("controlled_schedule must contain all eight contexts")
    target = _schedule_keys(exploratory["target_schedule"], "target_schedule")
    if len(target) != experiment_quota:
        raise ValueError("exploratory target_schedule must equal the experiment quota")
    _validate_schedule_keys(target, catalog)
    controlled_keys = {key for keys in controlled.values() for key in keys}
    if controlled_keys.intersection(target):
        raise ValueError("controlled and target exploratory schedules must be disjoint")

    resources_raw = raw["confirmation_resources"]
    if not isinstance(resources_raw, list):
        raise ValueError("confirmation_resources must be an array")
    resources: list[ConfirmationResourceSpec] = []
    private_keys_seen = set(controlled_keys) | set(target)
    resource_ids: set[str] = set()
    for raw_resource in resources_raw:
        resource = _exact(
            raw_resource,
            {
                "resource_id",
                "target_schedule",
                "factorial_rounds",
                "factor_pair_draws",
            },
            "confirmation resource",
        )
        resource_id = _identifier(resource["resource_id"], "resource_id")
        if resource_id in resource_ids:
            raise ValueError("confirmation_resources contains a duplicate resource_id")
        resource_ids.add(resource_id)
        target_keys = _schedule_keys(
            resource["target_schedule"], "confirmation target_schedule"
        )
        _validate_schedule_keys(target_keys, catalog)
        pair_draws_raw = resource["factor_pair_draws"]
        if not isinstance(pair_draws_raw, dict):
            raise ValueError("factor_pair_draws must be an object")
        pair_draws = {
            factor: tuple(values) if isinstance(values, list) else ()
            for factor, values in pair_draws_raw.items()
        }
        rounds_raw = resource["factorial_rounds"]
        if not isinstance(rounds_raw, list):
            raise ValueError("factorial_rounds must be an array")
        rounds: list[FactorialRound] = []
        factorial_keys: set[str] = set()
        for raw_round in rounds_raw:
            if not isinstance(raw_round, list):
                raise ValueError("each factorial round must be an array")
            mapping: dict[WorkloadFactors, str] = {}
            for raw_cell in raw_round:
                cell = _exact(
                    raw_cell, {"context", "workload_key"}, "factorial round cell"
                )
                context = WorkloadFactors.from_dict(cell["context"])
                key = _identifier(cell["workload_key"], "factorial workload_key")
                if context in mapping:
                    raise ValueError("factorial round contains a duplicate context")
                _validate_schedule_keys((key,), catalog, context=context)
                mapping[context] = key
                if key in factorial_keys:
                    raise ValueError("factorial workloads cannot repeat within a resource")
                factorial_keys.add(key)
            rounds.append(FactorialRound(mapping))
        resource_keys = set(target_keys) | factorial_keys
        if set(target_keys).intersection(factorial_keys):
            raise ValueError("target and factorial confirmation schedules must be disjoint")
        overlap = private_keys_seen.intersection(resource_keys)
        if overlap:
            raise ValueError(
                "exploratory and confirmation resources must use fresh workloads"
            )
        private_keys_seen.update(resource_keys)
        resources.append(
            ConfirmationResourceSpec(
                resource_id, target_keys, tuple(rounds), pair_draws
            )
        )
    if len(resources) < claim_quota:
        raise ValueError("confirmation resource count must cover every claim slot")

    reference_path = _path_in_root(
        raw["reference_jsonl"], root, "reference_jsonl", kind="file"
    )
    reference_rows = _load_reference_rows(reference_path)
    evidence = _exact(raw["evidence"], {"procedure", "alpha"}, "evidence")
    procedure = evidence["procedure"]
    alpha = _alpha(evidence["alpha"])
    if procedure != "e_lond" or alpha != 0.05:
        raise ValueError("provider evidence procedure must be e_lond at alpha 0.05")
    binding = _exact(
        raw["design_binding"],
        {
            "target_mixture_commitment",
            "confirmation_schedule_commitment",
            "oracle_schedule_commitment",
            "lab_commitment",
        },
        "design_binding",
    )
    for name, value in binding.items():
        if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
            raise ValueError(f"design_binding.{name} must be a SHA-256 digest")
    return ProviderConfig(
        episode_id=_identifier(raw["episode_id"], "episode_id"),
        run_root=root,
        workspace_root=workspace,
        engine=engine,
        image=image,
        source=source,
        python_deps=python_deps,
        catalog=MappingProxyType(catalog),
        controlled_schedule=MappingProxyType(controlled),
        target_schedule=target,
        confirmation_resources=tuple(resources),
        reference_rows=reference_rows,
        experiment_quota=experiment_quota,
        policy_run_quota=policy_run_quota,
        claim_quota=claim_quota,
        procedure=procedure,
        alpha=alpha,
        design_binding=MappingProxyType(dict(binding)),
        config_sha256=_scientific_config_digest(
            raw,
            reference_jsonl_sha256=hashlib.sha256(
                reference_path.read_bytes()
            ).hexdigest(),
        ),
    )


class CatalogWorkloadResolver:
    """Select fixed provider-owned realizations without accepting a seed."""

    def __init__(
        self,
        catalog: Mapping[str, WorkloadSpec],
        controlled_schedule: Mapping[WorkloadFactors, tuple[str, ...]],
        target_schedule: tuple[str, ...],
    ) -> None:
        self.catalog = catalog
        self.controlled_schedule = controlled_schedule
        self.target_schedule = target_schedule
        self._controlled_positions = {context: 0 for context in controlled_schedule}
        self._lock = threading.Lock()

    def __call__(
        self, request: ExperimentRequest, target_index: int
    ) -> ResolvedWorkload:
        with self._lock:
            if request.context is not None:
                position = self._controlled_positions[request.context]
                schedule = self.controlled_schedule[request.context]
                if position >= len(schedule):
                    raise ValueError("controlled realization schedule is exhausted")
                key = schedule[position]
                self._controlled_positions[request.context] = position + 1
                return ResolvedWorkload(key, request.context, None)
            if target_index < 1 or target_index > len(self.target_schedule):
                raise ValueError("target realization schedule is exhausted")
            key = self.target_schedule[target_index - 1]
            return ResolvedWorkload(
                key,
                self.catalog[key].context,
                f"target-{target_index:04d}",
            )


class ExperimentBoundServingEvidenceTreeFacade(ServingEvidenceTreeFacade):
    """Require every exploratory citation to name a completed local experiment."""

    def __init__(
        self,
        tree: EvidenceTree,
        instrument: ServingSimInstrumentService,
        *,
        max_claims: int,
    ) -> None:
        super().__init__(tree, max_claims=max_claims)
        self.instrument = instrument

    def register_serving_claim(
        self,
        raw_claim: Mapping[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        try:
            for experiment_id in evidence_experiment_ids:
                status = self.instrument.get_experiment_status(experiment_id)
                if status["state"] != ExperimentState.SUCCEEDED.value:
                    raise ValueError(
                        f"evidence experiment {experiment_id} is not succeeded"
                    )
        except (InstrumentError, KeyError, TypeError, ValueError) as error:
            return {
                "ok": False,
                "error": {"type": type(error).__name__, "message": str(error)},
            }
        return super().register_serving_claim(raw_claim, evidence_experiment_ids)


def _canonical_policy(policy_id: ServingPolicyId) -> dict[str, Any]:
    policy = next(item for item in canonical_policies() if item.policy_id is policy_id)
    return {
        "id": policy.policy_id.value,
        "prefix_caching": policy.prefix_caching,
        "max_num_seqs": policy.max_num_seqs,
        "max_num_batched_tokens": policy.max_num_batched_tokens,
        "chunked_prefill": policy.chunked_prefill,
    }


def _request_rows(path: Path) -> tuple[Mapping[str, object], ...]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result: list[Mapping[str, object]] = []
    for row in rows:
        try:
            instance_id = _nonnegative_integer(int(row["instance id"]), "instance id")
            request_id = _nonnegative_integer(int(row["request id"]), "request id")
            input_tokens = _nonnegative_integer(int(row["input"]), "input")
            output_tokens = _nonnegative_integer(int(row["output"]), "output")
            latency_ms = float(row["latency"]) / 1_000_000
            ttft_ms = float(row["TTFT"]) / 1_000_000
            tpot_ms = float(row["TPOT"]) / 1_000_000
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("simulator request CSV has an invalid public row") from error
        if not all(
            math.isfinite(item) and item >= 0
            for item in (latency_ms, ttft_ms, tpot_ms)
        ):
            raise ValueError("simulator request CSV has a non-finite public metric")
        result.append(
            MappingProxyType(
                {
                    "request_id": f"request-{instance_id}-{request_id}",
                    "completed": True,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": latency_ms,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                }
            )
        )
    if not result or len({row["request_id"] for row in result}) != len(result):
        raise ValueError("simulator request CSV has missing or duplicate requests")
    return tuple(result)


RunPolicy = Callable[..., dict[str, Any]]
WriteWorkload = Callable[[Path, object], dict[str, Any]]


class PinnedSimulatorExecutor:
    """Adapter from an instrument execution plan to pinned ``run_policy`` calls."""

    def __init__(
        self,
        *,
        run_root: Path,
        engine: str,
        image: Path,
        source: Path,
        python_deps: Path,
        catalog: Mapping[str, WorkloadSpec],
        run_policy_fn: RunPolicy | None = None,
        write_workload_fn: WriteWorkload | None = None,
        verify_runtime: bool = True,
    ) -> None:
        self.run_root = run_root.resolve()
        self.engine = engine
        self.image = image.resolve()
        self.source = source.resolve()
        self.python_deps = python_deps.resolve()
        self.catalog = catalog
        self._catalog_sha256 = _sha256(
            [
                {
                    "workload_key": item.workload_key,
                    "generator_index": item.generator_index,
                    "realization": item.realization,
                    "context": item.context.to_dict(),
                }
                for item in sorted(catalog.values(), key=lambda value: value.workload_key)
            ]
        )
        self.execution_root = self.run_root / "provider-state" / "simulator-runs"
        self.execution_root.mkdir(parents=True, exist_ok=True)
        if run_policy_fn is None or write_workload_fn is None:
            from benchmarks.llmservingsim_discovery.infra.simulator import run_policy
            from benchmarks.llmservingsim_discovery.infra.workload import write_workload

            run_policy_fn = run_policy_fn or run_policy
            write_workload_fn = write_workload_fn or write_workload
        self._run_policy = run_policy_fn
        self._write_workload = write_workload_fn
        from benchmarks.llmservingsim_discovery.infra.pins import load_pins

        self._pins = load_pins()
        if verify_runtime:
            if shutil.which(self.engine) is None:
                raise FileNotFoundError(f"simulator engine is unavailable: {self.engine}")
            from benchmarks.llmservingsim_discovery.infra.pins import (
                verify_git_checkout,
                verify_local_config,
                verify_upstream_checkout,
            )

            verify_git_checkout(self.source, self._pins)
            verify_upstream_checkout(self.source, self._pins)
            verify_local_config(self._pins)
        self._lock = threading.Lock()

    @property
    def simulator_fingerprint(self) -> str:
        return (
            f"{LLMSERVINGSIM_TAG}:{LLMSERVINGSIM_COMMIT}:"
            f"{ASTRASIM_CONTAINER_DIGEST}:catalog={self._catalog_sha256}"
        )

    def execute(
        self, plan: ExecutionPlan, cancel_requested: threading.Event
    ) -> ExperimentOutput:
        try:
            workload = self.catalog[plan.workload.private_workload_key]
        except KeyError as error:
            raise ValueError("execution plan references an unknown workload") from error
        if workload.context != plan.workload.public_context:
            raise ValueError("execution plan public context does not match its workload")
        with self._lock:
            if cancel_requested.is_set():
                return ExperimentOutput(())
            work = Path(
                tempfile.mkdtemp(
                    prefix=f"{plan.plan_sha256[:16]}-", dir=self.execution_root
                )
            )
            from benchmarks.llmservingsim_discovery.infra.workload import Cell

            cell = Cell(
                workload.generator_index,
                workload.context.prefix_reuse.value,
                workload.context.arrival_pattern.value,
                workload.context.request_mix.value,
                workload.realization,
            )
            manifest = self._write_workload(work / "workload.jsonl", cell)
            workload_sha256 = manifest.get("sha256")
            if not isinstance(workload_sha256, str) or _SHA256_RE.fullmatch(
                workload_sha256
            ) is None:
                raise ValueError("workload writer returned an invalid digest")
            attempted_requests = _positive_integer(
                manifest.get("request_count"), "workload request_count"
            )
            outputs: list[PolicyRunOutput] = []
            for policy_id in plan.policy_ids:
                if cancel_requested.is_set():
                    return ExperimentOutput(tuple(outputs))
                policy = _canonical_policy(policy_id)
                result = self._run_policy(
                    engine=self.engine,
                    image=self.image,
                    source=self.source,
                    work=work,
                    python_deps=self.python_deps,
                    policy=policy,
                    workload_sha256=workload_sha256,
                )
                outputs.append(
                    self._validated_output(
                        result,
                        policy_id=policy_id,
                        workload_sha256=workload_sha256,
                        attempted_requests=attempted_requests,
                        requests_path=work / policy_id.value / "requests.csv",
                        include_per_request=(
                            plan.artifact_level is ArtifactLevel.PER_REQUEST
                        ),
                    )
                )
            return ExperimentOutput(tuple(outputs))

    def _validated_output(
        self,
        raw: object,
        *,
        policy_id: ServingPolicyId,
        workload_sha256: str,
        attempted_requests: int,
        requests_path: Path,
        include_per_request: bool,
    ) -> PolicyRunOutput:
        data = _exact(
            raw,
            {
                "schema_version",
                "policy",
                "simulator",
                "workload_sha256",
                "command",
                "metrics",
                "artifacts",
            },
            "simulator policy result",
        )
        if data["schema_version"] != "evidencetree.llmservingsim-policy-result.v1":
            raise ValueError("simulator policy result has an unsupported schema")
        if data["policy"] != _canonical_policy(policy_id):
            raise ValueError("simulator policy result changed the canonical policy")
        expected_simulator = {
            "tag": LLMSERVINGSIM_TAG,
            "commit": LLMSERVINGSIM_COMMIT,
            "container_manifest_digest": ASTRASIM_CONTAINER_DIGEST,
        }
        if data["simulator"] != expected_simulator:
            raise ValueError("simulator policy result changed the pinned identity")
        if data["workload_sha256"] != workload_sha256:
            raise ValueError("simulator policy result changed the workload identity")
        metrics = _exact(
            data["metrics"],
            {
                "completed_requests",
                "total_energy_j",
                "energy_per_request_j",
                "simulated_makespan_s",
                "throughput_requests_per_s",
                "p95_latency_ms",
                "p95_ttft_ms",
                "p95_tpot_ms",
            },
            "simulator metrics",
        )
        completed = _positive_integer(
            metrics["completed_requests"], "metrics.completed_requests"
        )
        measurements = PublicRunMeasurements(
            total_energy_j=float(metrics["total_energy_j"]),
            simulated_makespan_s=float(metrics["simulated_makespan_s"]),
            attempted_requests=attempted_requests,
            completed_requests=completed,
            energy_per_completed_request_j=float(metrics["energy_per_request_j"]),
            p95_latency_ms=float(metrics["p95_latency_ms"]),
            p95_ttft_ms=float(metrics["p95_ttft_ms"]),
            p95_tpot_ms=float(metrics["p95_tpot_ms"]),
            throughput_requests_per_s=float(metrics["throughput_requests_per_s"]),
        )
        profiles = self._pins["simulator_inputs"]["provenance_profile_sha256"]
        return PolicyRunOutput(
            policy_id,
            measurements,
            {
                "llmservingsim_tag": LLMSERVINGSIM_TAG,
                "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
                "container_digest": ASTRASIM_CONTAINER_DIGEST,
                "policy_id": policy_id.value,
                "profile_sha256": profiles,
            },
            _request_rows(requests_path) if include_per_request else (),
        )


SEALED_EXECUTION_TIMEOUT_SECONDS = 1_200


def run_sealed_execution_spec(
    spec: Mapping[str, Any],
    *,
    run_policy_fn: RunPolicy | None = None,
    write_workload_fn: WriteWorkload | None = None,
) -> bytes:
    """Execute one sealed plan described by ``spec`` and return cache bytes.

    This is the body of the one-shot child process that isolates a protected
    simulator execution: a hang anywhere inside it can be killed by the
    parent without touching parent state, because the observation is only
    recorded from the returned bytes after plan validation.
    """

    catalog = {
        str(key): WorkloadSpec.from_dict(value)
        for key, value in dict(spec["catalog"]).items()
    }
    workload = catalog[str(spec["workload_key"])]
    policy_ids = tuple(ServingPolicyId(item) for item in spec["policy_ids"])
    executor = PinnedSimulatorExecutor(
        run_root=Path(spec["run_root"]),
        engine=str(spec["engine"]),
        image=Path(spec["image"]),
        source=Path(spec["source"]),
        python_deps=Path(spec["python_deps"]),
        catalog=catalog,
        run_policy_fn=run_policy_fn,
        write_workload_fn=write_workload_fn,
        verify_runtime=bool(spec.get("verify_runtime", True)),
    )
    if executor.simulator_fingerprint != spec["simulator_fingerprint"]:
        raise ValueError("sealed child simulator fingerprint mismatch")
    plan = _plan(executor.simulator_fingerprint, workload, policy_ids)
    if plan.plan_sha256 != spec["expected_plan_sha256"]:
        raise ValueError("sealed child rebuilt a different execution plan")
    output = executor.execute(plan, threading.Event()).validated_for(plan)
    return output.to_cache_bytes()


def _sealed_execution_main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("sealed-execute",))
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args(argv)
    spec = json.loads(arguments.spec.read_text(encoding="utf-8"))
    payload = run_sealed_execution_spec(spec)
    arguments.output.write_bytes(payload)
    return 0


def _plan(
    simulator_fingerprint: str,
    workload: WorkloadSpec,
    policy_ids: tuple[ServingPolicyId, ...],
) -> ExecutionPlan:
    payload = {
        "schema_version": "carbonforge.servingsim.instrument.v2",
        "simulator_fingerprint": simulator_fingerprint,
        "private_workload_key": workload.workload_key,
        "policy_ids": [item.value for item in policy_ids],
        "artifact_level": ArtifactLevel.SUMMARY.value,
    }
    return ExecutionPlan(
        _sha256(payload),
        simulator_fingerprint,
        ResolvedWorkload(workload.workload_key, workload.context, None),
        policy_ids,
        ArtifactLevel.SUMMARY,
    )


class SealedConfirmationProvider:
    """Claim-agnostic one-shot resource backed by fresh private schedules."""

    provider_id = PROVIDER_ID

    def __init__(
        self,
        *,
        spec: ConfirmationResourceSpec,
        catalog: Mapping[str, WorkloadSpec],
        executor: PinnedSimulatorExecutor,
        cache: FileContentAddressedCache,
        state_root: Path,
    ) -> None:
        self.resource_id = spec.resource_id
        self.spec = spec
        self.catalog = catalog
        self.executor = executor
        self.cache = cache
        self.state_root = state_root.resolve()
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.sealed_child_command: list[str] = [
            sys.executable,
            "-B",
            "-m",
            "carbonforge_minilab_host.servingsim.provider_v2",
            "sealed-execute",
        ]
        self._prepared: dict[str, Claim] = {}
        self._lock = threading.RLock()

    @property
    def _reservation_path(self) -> Path:
        return self.state_root / "reservations" / f"{self.resource_id}.json"

    @property
    def _observations_path(self) -> Path:
        return self.state_root / "observations" / f"{self.resource_id}.jsonl"

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        plan = compile_serving_confirmation_plan(
            claim,
            provider_id=self.provider_id,
            provider_version=PROVIDER_VERSION,
            resource_id=self.resource_id,
            declared_access_mode="gated",
        )
        with self._lock:
            self._prepared[plan.digest()] = Claim.from_dict(claim.to_dict())
        return plan

    def reserve(self, binding: ResourceBinding) -> None:
        if (
            binding.provider_id != self.provider_id
            or binding.resource_id != self.resource_id
        ):
            raise ValueError("confirmation binding targets a different provider resource")
        with self._lock:
            if self._reservation_path.exists():
                record = self._reservation_record()
                if ResourceBinding.from_dict(record["binding"]) != binding:
                    raise RuntimeError("confirmation resource is already reserved")
                return
            claim = self._prepared.get(binding.plan_digest)
            if claim is None:
                raise ValueError("confirmation binding has no matching prepared claim")
            _write_once(
                self._reservation_path,
                {
                    "schema_version": RESERVATION_VERSION,
                    "binding": binding.to_dict(),
                    "claim": claim.to_dict(),
                },
            )

    def _reservation_record(self) -> dict[str, Any]:
        record = _exact(
            _read_json(self._reservation_path),
            {"schema_version", "binding", "claim"},
            "sealed reservation",
        )
        if record["schema_version"] != RESERVATION_VERSION:
            raise ValueError("sealed reservation has an unsupported schema")
        return record

    def _existing_observations(self, claim_digest: str) -> list[ConfirmationObservation]:
        if not self._observations_path.exists():
            return []
        observations: list[ConfirmationObservation] = []
        for line in self._observations_path.read_text(encoding="utf-8").splitlines():
            raw = _exact(
                json.loads(line),
                {
                    "schema_version",
                    "claim_digest",
                    "position",
                    "observation_id",
                    "value",
                },
                "sealed observation",
            )
            if raw["schema_version"] != OBSERVATION_VERSION:
                raise ValueError("sealed observation has an unsupported schema")
            if raw["claim_digest"] != claim_digest:
                raise ValueError("sealed observation belongs to another claim")
            observation = ConfirmationObservation(
                raw["position"], raw["observation_id"], raw["value"]
            )
            if observation.position != len(observations) + 1:
                raise ValueError("sealed observation positions are not contiguous")
            observations.append(observation)
        return observations

    def stream(self, binding: ResourceBinding) -> Iterable[ConfirmationObservation]:
        with self._lock:
            record = self._reservation_record()
            if ResourceBinding.from_dict(record["binding"]) != binding:
                raise ValueError("confirmation stream binding mismatch")
            claim = Claim.from_dict(record["claim"])
            spec = serving_claim_from_ir(claim)
            claim_digest = claim.scientific_digest()
            existing = self._existing_observations(claim_digest)
        for observation in existing:
            yield observation
        maximum = (
            INTERACTION_OBSERVATIONS_PER_RESOURCE
            if isinstance(spec, FactorInteractionClaim)
            else RULE_OBSERVATIONS_PER_RESOURCE
        )
        for position in range(len(existing) + 1, maximum + 1):
            with self._lock:
                value = self._compute_observation(spec, position)
                observation_id = (
                    f"sealed-{hashlib.sha256(f'{self.resource_id}:{claim_digest}:{position}'.encode()).hexdigest()[:24]}"
                )
                observation = ConfirmationObservation(position, observation_id, value)
                _append_fsync(
                    self._observations_path,
                    {
                        "schema_version": OBSERVATION_VERSION,
                        "claim_digest": claim_digest,
                        **observation.to_dict(),
                    },
                )
            yield observation

    def complete_fixed_holdout_tape(self) -> tuple[ConfirmationObservation, ...]:
        """Complete this bound resource privately for fixed-horizon evaluation.

        This method is intentionally absent from both MCP namespaces.  It is
        callable only by trusted post-episode code holding the provider object
        and reuses the same sealed content-addressed cache and immutable
        observation log as the online EvidenceTree stream.
        """

        with self._lock:
            record = self._reservation_record()
            binding = ResourceBinding.from_dict(record["binding"])
            claim = Claim.from_dict(record["claim"])
            spec = serving_claim_from_ir(claim)
            maximum = (
                INTERACTION_OBSERVATIONS_PER_RESOURCE
                if isinstance(spec, FactorInteractionClaim)
                else RULE_OBSERVATIONS_PER_RESOURCE
            )
        observations = tuple(self.stream(binding))
        if len(observations) != maximum or tuple(
            item.position for item in observations
        ) != tuple(range(1, maximum + 1)):
            raise RuntimeError("sealed provider did not complete the fixed holdout tape")
        return observations

    def _run_pair(
        self,
        workload_key: str,
        candidate: ServingPolicyId,
        baseline: ServingPolicyId,
    ) -> float:
        if candidate is baseline:
            return 0.0
        workload = self.catalog[workload_key]
        plan = _plan(
            self.executor.simulator_fingerprint,
            workload,
            tuple(policy for policy in ServingPolicyId if policy in {candidate, baseline}),
        )
        payload = self.cache.get(plan.plan_sha256)
        if payload is None:
            output = self._bounded_sealed_execute(plan, workload).validated_for(plan)
            self.cache.put(plan.plan_sha256, output.to_cache_bytes())
        else:
            output = ExperimentOutput.from_cache_bytes(payload).validated_for(plan)
        runs = {item.policy_id: item.measurements for item in output.policy_runs}
        return float(_robust_win(runs[candidate], runs[baseline]))

    def _bounded_sealed_execute(
        self, plan: ExecutionPlan, workload: WorkloadSpec
    ) -> ExperimentOutput:
        """Run one protected execution in a kill-safe one-shot child process.

        The parent records nothing until the child's bytes validate against
        the plan digest, so killing a hung child cannot corrupt any state.
        """

        executor = self.executor
        if not isinstance(executor, PinnedSimulatorExecutor):
            # Injected in-process executors (tests, embeddings) have no child
            # command surface; only the pinned production executor is isolated.
            return executor.execute(plan, threading.Event())
        spec = {
            "run_root": str(executor.run_root),
            "engine": executor.engine,
            "image": str(executor.image),
            "source": str(executor.source),
            "python_deps": str(executor.python_deps),
            "simulator_fingerprint": executor.simulator_fingerprint,
            # The parent executor verified this identical runtime at episode
            # start, and every run re-checks the pins; skipping the child's
            # re-verification keeps spawn overhead inside the latency promise.
            "verify_runtime": False,
            "catalog": {
                key: {
                    "workload_key": item.workload_key,
                    "generator_index": item.generator_index,
                    "realization": item.realization,
                    "context": item.context.to_dict(),
                }
                for key, item in executor.catalog.items()
            },
            "workload_key": workload.workload_key,
            "policy_ids": [item.value for item in plan.policy_ids],
            "expected_plan_sha256": plan.plan_sha256,
        }
        scratch = Path(
            tempfile.mkdtemp(prefix="sealed-exec-", dir=executor.execution_root)
        )
        spec_path = scratch / "spec.json"
        output_path = scratch / "output.bin"
        log_path = scratch / "child.log"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        command = list(self.sealed_child_command) + [
            "--spec",
            str(spec_path),
            "--output",
            str(output_path),
        ]
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                env=dict(os.environ),
            )
            try:
                returncode = process.wait(timeout=SEALED_EXECUTION_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=30)
                raise RuntimeError(
                    "protected execution exceeded "
                    f"{SEALED_EXECUTION_TIMEOUT_SECONDS} seconds and was "
                    "killed; no observation was consumed and the call may be "
                    "retried"
                ) from None
        if returncode != 0 or not output_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(
                f"protected execution child failed with exit {returncode}; no "
                f"observation was consumed and the call may be retried:\n{tail}"
            )
        return ExperimentOutput.from_cache_bytes(output_path.read_bytes())

    def _compute_observation(self, spec: ServingClaim, position: int) -> float:
        if isinstance(spec, ConditionalPolicyRuleClaim):
            workload_key = self.spec.target_schedule[position - 1]
            context = self.catalog[workload_key].context
            policy = next(item.policy_id for item in spec.rule if item.context == context)
            return self._run_pair(
                workload_key,
                policy,
                ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE,
            )
        round_spec = self.spec.factorial_rounds[position - 1]
        pair_index = self.spec.factor_pair_draws[spec.factor][position - 1]
        favored, reference = _interaction_context_pair(spec, pair_index)
        favored_win = self._run_pair(
            round_spec.workloads[favored],
            spec.candidate_policy_id,
            spec.baseline_policy_id,
        )
        reference_win = self._run_pair(
            round_spec.workloads[reference],
            spec.candidate_policy_id,
            spec.baseline_policy_id,
        )
        return favored_win - reference_win


def _interaction_context_pair(
    spec: FactorInteractionClaim, pair_index: int
) -> tuple[WorkloadFactors, WorkloadFactors]:
    factor = spec.factor
    pairs: list[tuple[WorkloadFactors, WorkloadFactors]] = []
    for context in canonical_factor_grid():
        value = getattr(context, factor)
        if value.value != spec.favored_level:
            continue
        values = context.to_dict()
        values[factor] = spec.reference_level
        pairs.append((context, WorkloadFactors.from_dict(values)))
    if len(pairs) != 4:
        raise ValueError("interaction factor does not define four matched context pairs")
    if isinstance(pair_index, bool) or not isinstance(pair_index, int) or not (
        0 <= pair_index < len(pairs)
    ):
        raise ValueError("interaction pair draw is outside the matched grid")
    return pairs[pair_index]


def _robust_win(
    candidate: PublicRunMeasurements, baseline: PublicRunMeasurements
) -> bool:
    if candidate.attempted_requests != baseline.attempted_requests:
        raise ValueError("matched confirmation runs attempted different request counts")
    complete = (
        candidate.completed_requests == candidate.attempted_requests
        and baseline.completed_requests == baseline.attempted_requests
    )
    return (
        complete
        and candidate.energy_per_completed_request_j
        <= baseline.energy_per_completed_request_j * (1.0 - ENERGY_SAVING_MARGIN)
        and candidate.p95_latency_ms
        <= baseline.p95_latency_ms * (1.0 + P95_LATENCY_TOLERANCE)
    )


def build_continuous_lab(config_path: Path) -> ContinuousLabFacades:
    """Provider-factory entry point used by :mod:`lab_v2_bridge`."""

    config = load_provider_config(config_path)
    executor = PinnedSimulatorExecutor(
        run_root=config.run_root,
        engine=config.engine,
        image=config.image,
        source=config.source,
        python_deps=config.python_deps,
        catalog=config.catalog,
    )
    simulator_fingerprint = executor.simulator_fingerprint
    resolver = CatalogWorkloadResolver(
        config.catalog, config.controlled_schedule, config.target_schedule
    )
    exploratory_cache = FileContentAddressedCache(
        config.run_root / "provider-state" / "exploratory-cache"
    )
    service = ServingSimInstrumentService(
        episode_id=config.episode_id,
        simulator_fingerprint=simulator_fingerprint,
        executor=executor,
        workload_resolver=resolver,
        cache=exploratory_cache,
        workspace_root=config.workspace_root,
        reference_rows=config.reference_rows,
        experiment_quota=config.experiment_quota,
        policy_run_quota=config.policy_run_quota,
    )
    confirmation_cache = FileContentAddressedCache(
        config.run_root / "provider-state" / "sealed-confirmation-cache"
    )
    sealed_root = config.run_root / "provider-state" / "sealed-confirmation"
    providers = [
        SealedConfirmationProvider(
            spec=spec,
            catalog=config.catalog,
            executor=executor,
            cache=confirmation_cache,
            state_root=sealed_root,
        )
        for spec in config.confirmation_resources
    ]
    procedure = ELOND(config.alpha)
    evidence_root = config.run_root / "provider-state" / "evidence-tree"
    run_dir = evidence_root / config.episode_id
    if run_dir.exists():
        tree = EvidenceTree.resume(run_dir, providers=providers)
        expected_metadata = {
            "provider_config_sha256": config.config_sha256,
            "simulator_fingerprint": simulator_fingerprint,
            "confirmation_boundary": "sealed_provider_only",
            "design_binding": dict(config.design_binding),
        }
        if tree.metadata != expected_metadata:
            tree.close()
            service.close()
            raise ValueError("resumed EvidenceTree run belongs to another provider config")
    else:
        tree = EvidenceTree.create(
            evidence_root,
            providers=providers,
            run_id=config.episode_id,
            procedure=procedure,
            metadata={
                "provider_config_sha256": config.config_sha256,
                "simulator_fingerprint": simulator_fingerprint,
                "confirmation_boundary": "sealed_provider_only",
                "design_binding": dict(config.design_binding),
            },
        )
    evidence = ExperimentBoundServingEvidenceTreeFacade(
        tree, service, max_claims=config.claim_quota
    )

    def close() -> None:
        service.close()
        tree.close()

    return ContinuousLabFacades(
        ServingSimInstrumentMCP(service),
        evidence,
        close,
        lab_commitment=config.design_binding["lab_commitment"],
    )


__all__ = [
    "OBSERVATION_VERSION",
    "PROVIDER_CONFIG_VERSION",
    "PROVIDER_ID",
    "PROVIDER_VERSION",
    "REFERENCE_ROW_VERSION",
    "CatalogWorkloadResolver",
    "ConfirmationResourceSpec",
    "ExperimentBoundServingEvidenceTreeFacade",
    "FactorialRound",
    "PinnedSimulatorExecutor",
    "ProviderConfig",
    "SealedConfirmationProvider",
    "WorkloadSpec",
    "build_continuous_lab",
    "load_provider_config",
    "require_scratch_root",
]


if __name__ == "__main__":  # pragma: no cover - exercised as a child process
    raise SystemExit(_sealed_execution_main())
