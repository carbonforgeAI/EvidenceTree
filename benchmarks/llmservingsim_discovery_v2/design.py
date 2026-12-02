"""Trusted hidden schedules and provider-input materialization for v2.

The private design is created once in explicit scratch before the smoke stage.
Only its four commitments enter the public preregistration.  Episode jobs copy
the exact historical reference into node-local scratch and derive a strict
provider configuration without exposing schedules to the investigator mount.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks.llmservingsim_discovery.infra.pins import load_pins, sha256_file
from carbonforge_minilab_host.servingsim.provider_v2 import (
    PROVIDER_CONFIG_VERSION,
    load_provider_config,
)
from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    LLMSERVINGSIM_COMMIT,
    PublicRunMeasurements,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
)

from .protocol import (
    CLAIM_LIMIT,
    EXPERIMENT_LIMIT,
    FULL_EPISODES,
    POLICY_RUN_LIMIT,
    digest_json,
    validate_historical_reference_manifest,
    validate_preregistration,
)

PRIVATE_DESIGN_SCHEMA_VERSION = "evidencetree.llmservingsim-private-design.v2"
PUBLIC_COMMITMENTS_SCHEMA_VERSION = (
    "evidencetree.llmservingsim-private-design-commitments.v1"
)
ORACLE_TARGET_OBSERVATIONS = 32
ORACLE_FACTORIAL_ROUNDS = 8
CONFIRMATION_TARGET_OBSERVATIONS = 16
CONFIRMATION_FACTORIAL_ROUNDS = 8

_DESIGN_FIELDS = {
    "schema_version",
    "private_seed_sha256",
    "historical_reference_manifest",
    "target_mixture",
    "episodes",
    "oracle",
    "commitments",
    "design_sha256",
}
_COMMITMENT_FIELDS = {
    "target_mixture_commitment",
    "confirmation_schedule_commitment",
    "oracle_schedule_commitment",
    "lab_commitment",
}


def _write_new(path: Path, value: object, *, mode: int = 0o600) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(value) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _write_once(path: Path, value: object, *, mode: int = 0o600) -> None:
    encoded = (canonical_json(value) + "\n").encode()
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise FileExistsError(f"different immutable design output exists: {path}")
        return
    _write_new(path, value, mode=mode)


def _copy_once(source: Path, destination: Path) -> None:
    payload_sha256 = sha256_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (
            destination.is_symlink()
            or not destination.is_file()
            or sha256_file(destination) != payload_sha256
        ):
            raise FileExistsError("a different historical reference is already staged")
        return
    temporary = destination.parent / f".{destination.name}.{os.getpid()}.tmp"
    try:
        with source.open("rb") as input_file, temporary.open("xb") as output_file:
            shutil.copyfileobj(input_file, output_file)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.chmod(temporary, 0o600)
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _rng(seed: bytes, label: str) -> random.Random:
    digest = hashlib.sha256(seed + b"\0" + label.encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _context_key(raw: Mapping[str, object]) -> str:
    context = WorkloadFactors.from_dict(dict(raw))
    return canonical_json(context.to_dict())


def _measurement_win(
    candidate: PublicRunMeasurements, baseline: PublicRunMeasurements
) -> bool:
    return (
        candidate.completed_requests == candidate.attempted_requests
        and baseline.completed_requests == baseline.attempted_requests
        and candidate.energy_per_completed_request_j
        <= 0.95 * baseline.energy_per_completed_request_j
        and candidate.p95_latency_ms <= 1.05 * baseline.p95_latency_ms
    )


def _reference_viability(reference_jsonl: Path) -> dict[str, bool]:
    rows: dict[tuple[str, ServingPolicyId], PublicRunMeasurements] = {}
    for line in reference_jsonl.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        if not isinstance(raw, dict):
            raise ValueError("historical reference row must be an object")
        context = _context_key(raw.get("context"))
        policy = ServingPolicyId(raw.get("policy_id"))
        key = (context, policy)
        if key in rows:
            raise ValueError("historical reference repeats a context-policy cell")
        rows[key] = PublicRunMeasurements.from_dict(raw.get("measurements"))
    contexts = [_context_key(item.to_dict()) for item in canonical_factor_grid()]
    expected = {
        (context, policy) for context in contexts for policy in ServingPolicyId
    }
    if set(rows) != expected:
        raise ValueError("historical reference must contain the complete 8x4 grid")
    baseline_id = ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE
    return {
        context: any(
            _measurement_win(rows[(context, policy)], rows[(context, baseline_id)])
            for policy in ServingPolicyId
            if policy is not baseline_id
        )
        for context in contexts
    }


def _target_counts(
    viability: Mapping[str, bool], seed: bytes
) -> dict[str, int]:
    viable = [key for key, value in viability.items() if value]
    if len(viable) < 4:
        raise ValueError(
            "historical grid has too few promising contexts for the target design"
        )
    counts = {key: 1 for key in viability}
    rng = _rng(seed, "target-mixture:v2")
    mandatory = list(viable)
    rng.shuffle(mandatory)
    for key in mandatory[: min(len(mandatory), 8)]:
        counts[key] += 1
    remaining = CONFIRMATION_TARGET_OBSERVATIONS - sum(counts.values())
    for _ in range(remaining):
        counts[rng.choice(viable)] += 1
    viable_mass = sum(counts[key] for key in viable)
    if viable_mass / CONFIRMATION_TARGET_OBSERVATIONS < 0.70:
        raise AssertionError("target mixture lost its preregistered historical promise")
    return counts


def _expanded_contexts(counts: Mapping[str, int]) -> list[dict[str, str]]:
    by_key = {
        _context_key(context.to_dict()): context.to_dict()
        for context in canonical_factor_grid()
    }
    return [
        by_key[key]
        for key in sorted(counts)
        for _ in range(int(counts[key]))
    ]


def _workload(
    *, context: Mapping[str, object], generator_index: int, realization: int
) -> dict[str, object]:
    return {
        "context": WorkloadFactors.from_dict(dict(context)).to_dict(),
        "generator_index": generator_index,
        "realization": realization,
    }


def _lab_commitment(
    *,
    reference_manifest: Mapping[str, Any],
    target_mixture_commitment: str,
    episodes: Mapping[str, Any],
) -> str:
    exploration_projection = {
        episode_id: {
            "controlled_schedule": value["controlled_schedule"],
            "target_exploration": value["target_exploration"],
        }
        for episode_id, value in episodes.items()
    }
    pins = load_pins()
    return digest_json(
        {
            "schema_version": "evidencetree.llmservingsim-lab-identity.v2",
            "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
            "container_digest": ASTRASIM_CONTAINER_DIGEST,
            "provenance_profile_sha256": pins["simulator_inputs"][
                "provenance_profile_sha256"
            ],
            "historical_reference_dataset_sha256": reference_manifest[
                "dataset_sha256"
            ],
            "target_mixture_commitment": target_mixture_commitment,
            "exploration_schedule_sha256": digest_json(exploration_projection),
            "contexts": [context.to_dict() for context in canonical_factor_grid()],
            "policies": [policy.value for policy in ServingPolicyId],
        }
    )


def build_private_design(
    *,
    private_seed: bytes,
    historical_reference_jsonl: str | Path,
    historical_reference_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze all exploratory, confirmation, and oracle workload identities."""

    if not isinstance(private_seed, bytes) or len(private_seed) < 32:
        raise ValueError("private_seed must contain at least 32 bytes")
    reference_path = Path(historical_reference_jsonl).resolve()
    reference_manifest = validate_historical_reference_manifest(
        dict(historical_reference_manifest)
    )
    if sha256_file(reference_path) != reference_manifest["dataset_sha256"]:
        raise ValueError("historical reference bytes differ from their manifest")
    viability = _reference_viability(reference_path)
    counts = _target_counts(viability, private_seed)
    contexts = [context.to_dict() for context in canonical_factor_grid()]
    target_population = _expanded_contexts(counts)
    generator_rng = _rng(private_seed, "workload-generator-indices:v2")
    generator_indices: set[int] = set()

    def allocate(context: Mapping[str, object], realization: int) -> dict[str, object]:
        generator_index = generator_rng.randrange(10_000, 2_000_000_000)
        while generator_index in generator_indices:
            generator_index = generator_rng.randrange(10_000, 2_000_000_000)
        generator_indices.add(generator_index)
        result = _workload(
            context=context,
            generator_index=generator_index,
            realization=realization,
        )
        return result

    episodes: dict[str, Any] = {}
    for episode_number in range(1, FULL_EPISODES + 1):
        episode_id = f"episode-{episode_number:02d}"
        controlled = []
        for context_index, context in enumerate(contexts):
            controlled.append(
                {
                    "context": context,
                    "workloads": [
                        allocate(context, realization=position)
                        for position in range(EXPERIMENT_LIMIT)
                    ],
                    "context_index": context_index,
                }
            )
        exploration_rng = _rng(private_seed, f"{episode_id}:exploration-target")
        exploration_contexts = [
            exploration_rng.choice(target_population)
            for _ in range(EXPERIMENT_LIMIT)
        ]
        target_exploration = [
            allocate(context, realization=position)
            for position, context in enumerate(exploration_contexts)
        ]
        resources = []
        for resource_number in range(1, CLAIM_LIMIT + 1):
            resource_id = f"{episode_id}-sealed-{resource_number:02d}"
            target_rng = _rng(private_seed, f"{resource_id}:target")
            target_contexts = target_rng.choices(
                contexts,
                weights=[counts[_context_key(context)] for context in contexts],
                k=CONFIRMATION_TARGET_OBSERVATIONS,
            )
            target_schedule = [
                allocate(context, realization=position)
                for position, context in enumerate(target_contexts)
            ]
            factorial_rounds = [
                [
                    allocate(context, realization=round_number)
                    for context in contexts
                ]
                for round_number in range(CONFIRMATION_FACTORIAL_ROUNDS)
            ]
            resources.append(
                {
                    "resource_id": resource_id,
                    "target_schedule": target_schedule,
                    "factorial_rounds": factorial_rounds,
                    "factor_pair_draws": {
                        factor: [
                            _rng(
                                private_seed,
                                f"{resource_id}:{factor}:{position}",
                            ).randrange(4)
                            for position in range(CONFIRMATION_FACTORIAL_ROUNDS)
                        ]
                        for factor in (
                            "prefix_reuse",
                            "arrival_pattern",
                            "request_mix",
                        )
                    },
                }
            )
        episodes[episode_id] = {
            "controlled_schedule": controlled,
            "target_exploration": target_exploration,
            "confirmation_resources": resources,
        }

    oracle_target_contexts = target_population * (
        ORACLE_TARGET_OBSERVATIONS // len(target_population)
    )
    _rng(private_seed, "oracle:target").shuffle(oracle_target_contexts)
    oracle = {
        "target_schedule": [
            allocate(context, realization=position)
            for position, context in enumerate(oracle_target_contexts)
        ],
        "factorial_rounds": [
            [allocate(context, realization=round_number) for context in contexts]
            for round_number in range(ORACLE_FACTORIAL_ROUNDS)
        ],
    }
    target_mixture = [
        {
            "context": json.loads(key),
            "count_per_16": counts[key],
            "historical_viable": viability[key],
        }
        for key in sorted(counts)
    ]
    confirmation_projection = {
        episode_id: value["confirmation_resources"]
        for episode_id, value in episodes.items()
    }
    commitments = {
        "target_mixture_commitment": digest_json(target_mixture),
        "confirmation_schedule_commitment": digest_json(confirmation_projection),
        "oracle_schedule_commitment": digest_json(oracle),
    }
    commitments["lab_commitment"] = _lab_commitment(
        reference_manifest=reference_manifest,
        target_mixture_commitment=commitments["target_mixture_commitment"],
        episodes=episodes,
    )
    record: dict[str, Any] = {
        "schema_version": PRIVATE_DESIGN_SCHEMA_VERSION,
        "private_seed_sha256": hashlib.sha256(private_seed).hexdigest(),
        "historical_reference_manifest": reference_manifest,
        "target_mixture": target_mixture,
        "episodes": episodes,
        "oracle": oracle,
        "commitments": commitments,
    }
    record["design_sha256"] = digest_json(record)
    return validate_private_design(record)


def validate_private_design(raw: object) -> dict[str, Any]:
    """Authenticate the private design and all public commitments."""

    if not isinstance(raw, dict) or set(raw) != _DESIGN_FIELDS:
        raise ValueError("private design has missing or unknown fields")
    record = json.loads(canonical_json(raw))
    supplied_digest = record.pop("design_sha256")
    if supplied_digest != digest_json(record):
        raise ValueError("private design digest mismatch")
    if record["schema_version"] != PRIVATE_DESIGN_SCHEMA_VERSION:
        raise ValueError("unsupported private design schema")
    if not isinstance(record["private_seed_sha256"], str) or len(
        record["private_seed_sha256"]
    ) != 64:
        raise ValueError("private design seed commitment is invalid")
    reference = validate_historical_reference_manifest(
        record["historical_reference_manifest"]
    )
    commitments = record["commitments"]
    if not isinstance(commitments, dict) or set(commitments) != _COMMITMENT_FIELDS:
        raise ValueError("private design commitments are invalid")
    if any(
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in commitments.values()
    ):
        raise ValueError("private design commitment is not a SHA-256 digest")
    mixture = record["target_mixture"]
    if not isinstance(mixture, list) or len(mixture) != 8:
        raise ValueError("private target mixture must contain all eight contexts")
    if sum(item.get("count_per_16", 0) for item in mixture) != 16:
        raise ValueError("private target mixture counts must sum to 16")
    if commitments["target_mixture_commitment"] != digest_json(mixture):
        raise ValueError("target mixture commitment mismatch")
    episodes = record["episodes"]
    expected_ids = {f"episode-{index:02d}" for index in range(1, 17)}
    if not isinstance(episodes, dict) or set(episodes) != expected_ids:
        raise ValueError("private design must contain all sixteen episodes")
    confirmation_projection = {
        episode_id: episodes[episode_id].get("confirmation_resources")
        for episode_id in episodes
    }
    if commitments["confirmation_schedule_commitment"] != digest_json(
        confirmation_projection
    ):
        raise ValueError("confirmation schedule commitment mismatch")
    if commitments["oracle_schedule_commitment"] != digest_json(record["oracle"]):
        raise ValueError("oracle schedule commitment mismatch")
    expected_lab = _lab_commitment(
        reference_manifest=reference,
        target_mixture_commitment=commitments["target_mixture_commitment"],
        episodes=episodes,
    )
    if commitments["lab_commitment"] != expected_lab:
        raise ValueError("lab commitment mismatch")
    all_indices: list[int] = []
    for episode_id, episode in episodes.items():
        if not isinstance(episode, dict) or set(episode) != {
            "controlled_schedule",
            "target_exploration",
            "confirmation_resources",
        }:
            raise ValueError(f"{episode_id} has an invalid private schedule")
        if len(episode["controlled_schedule"]) != 8 or len(
            episode["target_exploration"]
        ) != EXPERIMENT_LIMIT:
            raise ValueError(f"{episode_id} has an invalid exploratory schedule")
        if len(episode["confirmation_resources"]) != CLAIM_LIMIT:
            raise ValueError(f"{episode_id} lacks four sealed resources")
        for controlled in episode["controlled_schedule"]:
            if len(controlled.get("workloads", [])) != EXPERIMENT_LIMIT:
                raise ValueError("controlled context lacks eight workload slots")
            all_indices.extend(
                item["generator_index"] for item in controlled["workloads"]
            )
        all_indices.extend(
            item["generator_index"] for item in episode["target_exploration"]
        )
        for resource in episode["confirmation_resources"]:
            if len(resource.get("target_schedule", [])) != (
                CONFIRMATION_TARGET_OBSERVATIONS
            ) or len(resource.get("factorial_rounds", [])) != (
                CONFIRMATION_FACTORIAL_ROUNDS
            ):
                raise ValueError("sealed resource has an invalid tape length")
            pair_draws = resource.get("factor_pair_draws")
            if (
                not isinstance(pair_draws, dict)
                or set(pair_draws)
                != {"prefix_reuse", "arrival_pattern", "request_mix"}
                or any(
                    not isinstance(draws, list)
                    or len(draws) != CONFIRMATION_FACTORIAL_ROUNDS
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or not 0 <= value < 4
                        for value in draws
                    )
                    for draws in pair_draws.values()
                )
            ):
                raise ValueError("sealed resource has invalid randomized factor pairs")
            all_indices.extend(
                item["generator_index"] for item in resource["target_schedule"]
            )
            for round_schedule in resource["factorial_rounds"]:
                if len(round_schedule) != 8:
                    raise ValueError("sealed factorial round lacks eight contexts")
                all_indices.extend(item["generator_index"] for item in round_schedule)
    oracle = record["oracle"]
    if not isinstance(oracle, dict) or set(oracle) != {
        "target_schedule",
        "factorial_rounds",
    }:
        raise ValueError("oracle schedule has an invalid shape")
    if len(oracle["target_schedule"]) != ORACLE_TARGET_OBSERVATIONS or len(
        oracle["factorial_rounds"]
    ) != ORACLE_FACTORIAL_ROUNDS:
        raise ValueError("oracle schedule has an invalid length")
    all_indices.extend(item["generator_index"] for item in oracle["target_schedule"])
    for round_schedule in oracle["factorial_rounds"]:
        if len(round_schedule) != 8:
            raise ValueError("oracle factorial round lacks eight contexts")
        all_indices.extend(item["generator_index"] for item in round_schedule)
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in all_indices
    ) or len(set(all_indices)) != len(all_indices):
        raise ValueError("private workload generator indices must be unique integers")
    record["historical_reference_manifest"] = reference
    record["design_sha256"] = supplied_digest
    return record


def public_commitments(design: Mapping[str, Any]) -> dict[str, Any]:
    validated = validate_private_design(dict(design))
    return {
        "schema_version": PUBLIC_COMMITMENTS_SCHEMA_VERSION,
        **validated["commitments"],
        "private_design_sha256": validated["design_sha256"],
    }


def initialize_private_design(
    *,
    private_seed_file: str | Path,
    historical_reference_jsonl: str | Path,
    historical_reference_manifest: str | Path,
    output_private_design: str | Path,
    output_public_commitments: str | Path,
) -> dict[str, Any]:
    seed_path = Path(private_seed_file).resolve()
    if seed_path.is_symlink() or not seed_path.is_file():
        raise ValueError("private seed must be a regular file")
    seed = seed_path.read_bytes()
    manifest = json.loads(
        Path(historical_reference_manifest).resolve().read_text(encoding="utf-8")
    )
    design = build_private_design(
        private_seed=seed,
        historical_reference_jsonl=historical_reference_jsonl,
        historical_reference_manifest=manifest,
    )
    commitments = public_commitments(design)
    _write_once(Path(output_private_design), design, mode=0o600)
    _write_once(Path(output_public_commitments), commitments, mode=0o600)
    return commitments


def _inside(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"{label} must be a child of episode run_root")
    return resolved


def materialize_provider_config(
    *,
    private_design_path: str | Path,
    preregistration_path: str | Path,
    episode_id: str,
    run_root: str | Path,
    runtime_root: str | Path,
    workspace_root: str | Path,
    historical_reference_jsonl: str | Path,
    output: str | Path,
    engine: str = "singularity",
) -> dict[str, Any]:
    """Derive one strict provider config entirely below node-local scratch."""

    root = Path(run_root).resolve()
    allowed = os.environ.get("SLURM_TMPDIR") or os.environ.get("RUN_ROOT")
    if not allowed:
        raise RuntimeError("SLURM_TMPDIR or RUN_ROOT must authorize provider scratch")
    anchor = Path(allowed).resolve()
    if root == anchor or not root.is_relative_to(anchor):
        raise ValueError("episode run_root must be a child of configured scratch")
    root.mkdir(parents=True, exist_ok=True)
    design = validate_private_design(
        json.loads(Path(private_design_path).resolve().read_text(encoding="utf-8"))
    )
    preregistration = validate_preregistration(
        json.loads(Path(preregistration_path).resolve().read_text(encoding="utf-8"))
    )
    if episode_id not in preregistration["activation_order"]:
        raise ValueError("episode is not activated by this preregistration")
    expected = {
        "target_mixture_commitment": preregistration["lab"][
            "target_mixture_commitment"
        ],
        "confirmation_schedule_commitment": preregistration["hidden_schedules"][
            "confirmation_schedule_commitment"
        ],
        "oracle_schedule_commitment": preregistration["hidden_schedules"][
            "oracle_schedule_commitment"
        ],
        "lab_commitment": preregistration["lab"]["lab_commitment"],
    }
    if design["commitments"] != expected:
        raise ValueError("private design does not match the public preregistration")
    source_reference = Path(historical_reference_jsonl).resolve()
    if sha256_file(source_reference) != preregistration["lab"][
        "historical_reference"
    ]["dataset_sha256"]:
        raise ValueError("historical reference differs from the preregistration")
    runtime = _inside(Path(runtime_root), root, "runtime_root")
    workspace = _inside(Path(workspace_root), root, "workspace_root")
    output_path = _inside(Path(output), root, "output")
    reference = root / "provider-input" / "reference-v13.jsonl"
    _copy_once(source_reference, reference)
    episode = design["episodes"][episode_id]
    catalog: list[dict[str, object]] = []

    def add(label: str, workload: Mapping[str, Any]) -> str:
        key = f"{episode_id}-{label}-{workload['generator_index']}"
        catalog.append(
            {
                "workload_key": key,
                "generator_index": workload["generator_index"],
                "realization": workload["realization"],
                "context": workload["context"],
            }
        )
        return key

    controlled = []
    for context_position, item in enumerate(episode["controlled_schedule"]):
        controlled.append(
            {
                "context": item["context"],
                "workload_keys": [
                    add(f"controlled-{context_position:02d}-{position:02d}", workload)
                    for position, workload in enumerate(item["workloads"])
                ],
            }
        )
    target = [
        add(f"target-{position:02d}", workload)
        for position, workload in enumerate(episode["target_exploration"])
    ]
    resources = []
    for resource_position, resource in enumerate(
        episode["confirmation_resources"]
    ):
        resources.append(
            {
                "resource_id": resource["resource_id"],
                "target_schedule": [
                    add(
                        f"sealed-{resource_position:02d}-target-{position:02d}",
                        workload,
                    )
                    for position, workload in enumerate(resource["target_schedule"])
                ],
                "factorial_rounds": [
                    [
                        {
                            "context": workload["context"],
                            "workload_key": add(
                                "sealed-"
                                f"{resource_position:02d}-factorial-"
                                f"{round_position:02d}-{cell_position:02d}",
                                workload,
                            ),
                        }
                        for cell_position, workload in enumerate(round_schedule)
                    ]
                    for round_position, round_schedule in enumerate(
                        resource["factorial_rounds"]
                    )
                ],
                "factor_pair_draws": resource["factor_pair_draws"],
            }
        )
    config = {
        "schema_version": PROVIDER_CONFIG_VERSION,
        "episode_id": episode_id,
        "run_root": str(root),
        "workspace_root": str(workspace),
        "simulator": {
            "engine": engine,
            "image": str(runtime / "llmservingsim.sif"),
            "source": str(runtime / "source"),
            "python_deps": str(runtime / "python"),
        },
        "workload_catalog": catalog,
        "exploratory": {
            "controlled_schedule": controlled,
            "target_schedule": target,
        },
        "confirmation_resources": resources,
        "reference_jsonl": str(reference),
        "quotas": {
            "experiments": EXPERIMENT_LIMIT,
            "policy_runs": POLICY_RUN_LIMIT,
            "claims": CLAIM_LIMIT,
        },
        "evidence": {"procedure": "e_lond", "alpha": 0.05},
        "design_binding": dict(design["commitments"]),
    }
    _write_once(output_path, config)
    loaded = load_provider_config(output_path)
    if loaded.design_binding != design["commitments"]:
        raise AssertionError("materialized provider binding changed during validation")
    return config


__all__ = [
    "CONFIRMATION_FACTORIAL_ROUNDS",
    "CONFIRMATION_TARGET_OBSERVATIONS",
    "ORACLE_FACTORIAL_ROUNDS",
    "ORACLE_TARGET_OBSERVATIONS",
    "PRIVATE_DESIGN_SCHEMA_VERSION",
    "PUBLIC_COMMITMENTS_SCHEMA_VERSION",
    "build_private_design",
    "initialize_private_design",
    "materialize_provider_config",
    "public_commitments",
    "validate_private_design",
]
