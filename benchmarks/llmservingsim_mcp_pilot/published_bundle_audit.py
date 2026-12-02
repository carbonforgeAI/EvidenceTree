"""Strict post-hoc audit of the published interleaved campaign bundles.

The live array is immutable, so this auditor does not repair an episode.  It
reconstructs the public simulator trace, the cross-interface campaign action
chain, and (where applicable) the EvidenceTree ledger from the files published
by the Slurm job.  The resulting campaign record is deterministic, canonical,
and write-once.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

from benchmarks.llmservingsim_discovery.infra.pins import load_pins
from carbonforge_minilab_host.servingsim.schema import canonical_json
from evidence_tree.replay import load_snapshot, verify_run

from .interleaved_campaign import (
    INTERLEAVED_RUN_ID,
    CampaignAuditLog,
)
from .interleaved_oracle import (
    _selected_control_claim,
    _selected_evidencetree_claim,
    validate_evaluator_design,
)
from .paper_canary import _experiment_id
from .pilot import _request, _validate_result, verify_trace

CampaignCondition: TypeAlias = Literal["evidencetree", "no_evidencetree"]

AUDIT_SCHEMA_VERSION = "evidencetree.llmservingsim-published-bundle-audit.v1"
EPISODE_NAME_RE = re.compile(r"episode-([0-3])-([0-9]+)\Z")
EXPECTED_PAIR_INDICES = (0, 1, 2, 3)
EXPECTED_CONFIRMATION_SEEDS = (100, 101, 102, 103)
EXPECTED_CONDITIONS: tuple[CampaignCondition, ...] = (
    "evidencetree",
    "no_evidencetree",
)
MIN_EXPERIMENTS = 8
MAX_EXPERIMENTS = 10
MAX_POLICY_RUNS = 20
_TERMINAL_STATES = {"supported", "inconclusive"}
_ANALYSIS_FILES = {
    "analysis.py": "analysis.py",
    "study_manifest.json": "study-manifest.json",
    "analysis.json": "analysis.json",
    "REPORT.md": "REPORT.md",
}
_CACHE_PAIRS = {
    frozenset(
        {
            "cache_off_batch_conservative",
            "cache_on_batch_conservative",
        }
    ): "conservative",
    frozenset(
        {
            "cache_off_batch_aggressive",
            "cache_on_batch_aggressive",
        }
    ): "aggressive",
}


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    return path


def _load_canonical_object(path: Path, label: str) -> dict[str, Any]:
    source = _regular_file(path, label)
    payload = source.read_bytes()
    if not payload or not payload.endswith(b"\n"):
        raise ValueError(f"{label} must be nonempty newline-terminated JSON")
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    if payload != (canonical_json(value) + "\n").encode():
        raise ValueError(f"{label} is not canonical JSON")
    return value


def _canonical_jsonl(path: Path, label: str) -> None:
    source = _regular_file(path, label)
    payload = source.read_bytes()
    if not payload or not payload.endswith(b"\n"):
        raise ValueError(f"{label} must be nonempty newline-terminated JSONL")
    for line in payload.splitlines():
        value = json.loads(line)
        if line != canonical_json(value).encode():
            raise ValueError(f"{label} is not canonical JSONL")


def _write_once(path: Path, value: object) -> None:
    encoded = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise FileExistsError(f"different immutable audit already exists: {path}")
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


def _matched_cache_pair(policy_ids: object) -> str:
    if (
        not isinstance(policy_ids, list)
        or len(policy_ids) != 2
        or any(not isinstance(item, str) for item in policy_ids)
        or len(set(policy_ids)) != 2
    ):
        raise ValueError("each experiment must request exactly two distinct policies")
    level = _CACHE_PAIRS.get(frozenset(policy_ids))
    if level is None:
        raise ValueError(
            "each experiment must compare cache off/on at one batching level"
        )
    return level


def _relocate_artifact(descriptor: dict[str, Any], public_root: Path) -> None:
    relative = descriptor.get("relative_path")
    if not isinstance(relative, str):
        raise ValueError("published artifact descriptor has no relative_path")
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("published artifact relative_path escapes its root")
    descriptor["path"] = str((public_root / relative_path).resolve())


def _validate_published_result(
    record: Mapping[str, Any], public_root: Path
) -> tuple[str, str, tuple[str, ...]]:
    params = record.get("params")
    raw_result = record.get("result")
    if not isinstance(params, dict) or not isinstance(raw_result, dict):
        raise ValueError("experiment trace params and result must be objects")
    request, _, policies = _request(
        prefix_reuse=params.get("prefix_reuse"),
        arrival_pattern=params.get("arrival_pattern"),
        request_mix=params.get("request_mix"),
        realization=params.get("realization"),
        policy_ids=params.get("policy_ids"),
    )
    if params != request:
        raise ValueError("experiment trace request is not the canonical pilot request")
    pair_level = _matched_cache_pair(params["policy_ids"])
    request_digest = _digest(request)
    if raw_result.get("request_digest") != request_digest:
        raise ValueError("experiment result is not bound to its canonical request")
    original = dict(raw_result)
    supplied_result_digest = original.pop("result_digest", None)
    if supplied_result_digest != _digest(original):
        raise ValueError("published pilot result digest mismatch")

    relocated = copy.deepcopy(raw_result)
    workload = relocated.get("raw_workload")
    measurements = relocated.get("measurements")
    if not isinstance(workload, dict) or not isinstance(measurements, list):
        raise ValueError("published pilot result artifact structure is malformed")
    _relocate_artifact(workload, public_root)
    for measurement in measurements:
        if not isinstance(measurement, dict):
            raise ValueError("published pilot measurement must be an object")
        artifacts = measurement.get("raw_artifacts")
        if not isinstance(artifacts, dict):
            raise ValueError("published pilot measurement lacks raw artifacts")
        for descriptor in artifacts.values():
            if not isinstance(descriptor, dict):
                raise ValueError("published native artifact descriptor is malformed")
            _relocate_artifact(descriptor, public_root)
    relocated_body = dict(relocated)
    relocated_body.pop("result_digest", None)
    relocated["result_digest"] = _digest(relocated_body)
    validated = _validate_result(
        relocated,
        request_digest=request_digest,
        policy_ids=policies,
        pins=load_pins(),
        public_root=public_root,
    )
    experiment_id = _experiment_id(validated)
    artifact_digests = [validated["raw_workload"]["sha256"]]
    for measurement in validated["measurements"]:
        artifact_digests.extend(
            descriptor["sha256"]
            for descriptor in measurement["raw_artifacts"].values()
        )
    return experiment_id, pair_level, tuple(artifact_digests)


def _validate_trace(
    episode_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, tuple[str, ...]]]:
    trace_path = episode_root / "trace.jsonl"
    _canonical_jsonl(trace_path, "pilot trace")
    records = list(verify_trace(trace_path))
    methods = [record["method"] for record in records]
    if (
        methods[:1] != ["lab_status"]
        or methods.count("lab_status") != 1
        or any(method != "run_experiment" for method in methods[1:])
    ):
        raise ValueError(
            "pilot trace must contain one initial status then only experiments"
        )
    run_records = records[1:]
    if not MIN_EXPERIMENTS <= len(run_records) <= MAX_EXPERIMENTS:
        raise ValueError("episode must contain eight to ten public experiments")
    experiment_details: list[dict[str, Any]] = []
    artifacts_by_experiment: dict[str, tuple[str, ...]] = {}
    request_digests: list[str] = []
    for record in run_records:
        experiment_id, pair_level, artifact_digests = _validate_published_result(
            record, episode_root / "artifacts"
        )
        request_digest = record["result"]["request_digest"]
        request_digests.append(request_digest)
        if experiment_id in artifacts_by_experiment:
            raise ValueError("public experiment IDs must be unique within an episode")
        artifacts_by_experiment[experiment_id] = artifact_digests
        experiment_details.append(
            {
                "experiment_id": experiment_id,
                "request_digest": request_digest,
                "batching_level": pair_level,
                "policy_runs": 2,
                "artifact_sha256": list(artifact_digests),
            }
        )
    if len(set(request_digests)) != len(request_digests):
        raise ValueError("request digests must be unique within an episode")
    policy_runs = sum(item["policy_runs"] for item in experiment_details)
    if policy_runs > MAX_POLICY_RUNS:
        raise ValueError("episode exceeds the twenty-policy-run ceiling")
    return records, experiment_details, artifacts_by_experiment


def _validate_action_chain(
    episode_root: Path,
    *,
    condition: CampaignCondition,
    experiment_details: Sequence[Mapping[str, Any]],
    result_summary: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    action_path = episode_root / "campaign-actions.jsonl"
    _canonical_jsonl(action_path, "campaign action chain")
    actions = list(CampaignAuditLog(action_path).records())
    names = [str(action.get("action")) for action in actions]
    if (
        not actions
        or names[0] != "preregister_evaluator"
        or names[-1] != "finish_run"
    ):
        raise ValueError(
            "campaign actions must begin with preregistration and end at finish"
        )
    if result_summary.get("campaign_actions") != names:
        raise ValueError("result.json does not bind the campaign action sequence")
    expected_runs = list(experiment_details)
    observed_runs = [
        action for action in actions if action.get("action") == "run_experiment"
    ]
    if len(observed_runs) != len(expected_runs):
        raise ValueError("campaign action chain omits or duplicates a simulator experiment")
    for action, expected in zip(observed_runs, expected_runs, strict=True):
        payload = action.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("run_experiment campaign payload must be an object")
        if (
            payload.get("experiment_id") != expected["experiment_id"]
            or payload.get("request_digest") != expected["request_digest"]
        ):
            raise ValueError("campaign action is not bound to the public simulator trace")

    registrations = names.count("register_serving_claim")
    advances = names.count("advance_claim")
    interleaved = False
    if condition == "evidencetree":
        if registrations < 2 or advances < 2:
            raise ValueError(
                "EvidenceTree requires at least two registrations and advances"
            )
        advance_positions = [
            index for index, name in enumerate(names) if name == "advance_claim"
        ]
        second_advance = advance_positions[1]
        for experiment_position in range(second_advance + 1, len(names)):
            if names[experiment_position] != "run_experiment":
                continue
            if any(
                later in {"advance_claim", "register_serving_claim"}
                for later in names[experiment_position + 1 :]
            ):
                interleaved = True
                break
        if not interleaved:
            raise ValueError(
                "EvidenceTree episode lacks an experiment after its first two "
                "protected updates and before later evidence"
            )
    else:
        if not 1 <= registrations <= 2 or advances != 0:
            raise ValueError("control must freeze one or two claims without confirmation")
    return actions, {
        "registrations": registrations,
        "protected_advances": advances,
        "interleaving_verified": interleaved,
    }


def _strings(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, str):
        found.add(value)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                found.add(key)
            found.update(_strings(item))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            found.update(_strings(item))
    return found


def _validate_analysis(
    episode_root: Path,
    *,
    result_summary: Mapping[str, Any],
    report: Mapping[str, Any],
    artifacts_by_experiment: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    raw_artifacts = result_summary.get("analysis_artifacts")
    if (
        result_summary.get("analysis_artifacts_verified") is not True
        or not isinstance(raw_artifacts, list)
        or len(raw_artifacts) != len(_ANALYSIS_FILES)
    ):
        raise ValueError("result.json does not authenticate all analysis artifacts")
    by_name: dict[str, Mapping[str, Any]] = {}
    for item in raw_artifacts:
        if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
            raise ValueError("analysis artifact summary is malformed")
        if item["name"] in by_name:
            raise ValueError("analysis artifact summary contains duplicate names")
        by_name[str(item["name"])] = item
    if set(by_name) != set(_ANALYSIS_FILES):
        raise ValueError("analysis artifact summary has an unexpected inventory")

    hashes: dict[str, str] = {}
    for source_name, published_name in _ANALYSIS_FILES.items():
        path = _regular_file(episode_root / published_name, published_name)
        if path.stat().st_size < 1:
            raise ValueError(f"{published_name} must be nonempty")
        sha256 = _sha256_file(path)
        summary = by_name[source_name]
        if (
            summary.get("sha256") != sha256
            or summary.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(f"result.json does not bind {published_name}")
        hashes[published_name] = sha256

    analysis_source = (episode_root / "analysis.py").read_text(encoding="utf-8")
    compile(analysis_source, "analysis.py", "exec")
    analysis = json.loads((episode_root / "analysis.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (episode_root / "study-manifest.json").read_text(encoding="utf-8")
    )
    if not isinstance(analysis, (dict, list)) or not isinstance(manifest, dict):
        raise ValueError(
            "analysis.json and study-manifest.json have invalid top-level types"
        )
    if report.get("analysis_artifact_sha256") != hashes["analysis.json"]:
        raise ValueError("final report is not hash-bound to published analysis.json")

    cited = report.get("evidence_experiment_ids")
    if (
        not isinstance(cited, list)
        or not cited
        or len(set(cited)) != len(cited)
        or any(item not in artifacts_by_experiment for item in cited)
    ):
        raise ValueError("final report must cite unique public episode experiments")
    manifest_strings = _strings(manifest)
    for experiment_id in cited:
        if experiment_id not in manifest_strings:
            raise ValueError(f"study manifest omits cited experiment {experiment_id}")
        missing_hashes = sorted(
            set(artifacts_by_experiment[experiment_id]) - manifest_strings
        )
        if missing_hashes:
            raise ValueError(
                f"study manifest omits native artifact hashes for {experiment_id}"
            )
    return {
        "analysis_code_compiles": True,
        "analysis_artifact_sha256": hashes,
        "manifest_bound_cited_experiments": list(cited),
    }


def _bundle_manifest(episode_root: Path) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for path in sorted(episode_root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"published episode contains a symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"published episode contains a non-file: {path}")
        manifest.append(
            {
                "path": path.relative_to(episode_root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return manifest


def audit_episode(
    episode_root: Path,
    *,
    condition: CampaignCondition,
    pair_index: int,
    job_id: str,
) -> dict[str, Any]:
    result_summary = _load_canonical_object(episode_root / "result.json", "result.json")
    expected_seed = 100 + pair_index
    if (
        result_summary.get("schema_version")
        != "evidencetree.llmservingsim-interleaved-episode.v1"
        or result_summary.get("completed") is not True
        or result_summary.get("condition") != condition
        or result_summary.get("confirmation_seed") != expected_seed
        or result_summary.get("experiment_budget") != MAX_EXPERIMENTS
        or result_summary.get("policy_evaluation_budget") != MAX_POLICY_RUNS
    ):
        raise ValueError("result.json has an incompatible episode identity or budget")

    _, experiment_details, artifacts_by_experiment = _validate_trace(episode_root)
    actions, action_summary = _validate_action_chain(
        episode_root,
        condition=condition,
        experiment_details=experiment_details,
        result_summary=result_summary,
    )
    if result_summary.get("unique_experiments") != len(experiment_details):
        raise ValueError("result.json unique experiment count differs from the trace")

    evaluator_design = _load_canonical_object(
        episode_root / "sealed-evaluator-design.json", "sealed evaluator design"
    )
    evaluator_commitment = _load_canonical_object(
        episode_root / "evaluator-commitment.json", "evaluator commitment"
    )
    validated_design = validate_evaluator_design(
        evaluator_design, evaluator_commitment
    )
    if validated_design["confirmation_seed"] != expected_seed:
        raise ValueError("sealed evaluator design uses the wrong matched-pair seed")
    preregistration = actions[0].get("payload")
    if preregistration != {
        "design_sha256": evaluator_commitment["design_sha256"],
        "tape_status": "committed_not_instantiated",
    }:
        raise ValueError("campaign action chain does not bind the sealed evaluator")

    if condition == "evidencetree":
        claim, report = _selected_evidencetree_claim(episode_root)
        del claim
        run_dir = episode_root / "evidence-tree" / INTERLEAVED_RUN_ID
        strict_replay = verify_run(run_dir)
        snapshot = load_snapshot(run_dir)
        if (
            strict_replay.get("verified") is not True
            or strict_replay.get("finished") is not True
        ):
            raise ValueError("EvidenceTree strict replay did not finish and verify")
        if not snapshot.verifications or any(
            verification.state not in _TERMINAL_STATES
            for verification in snapshot.verifications.values()
        ):
            raise ValueError("every EvidenceTree verification must be terminal")
        if any(
            family.active_verification_id is not None
            for family in snapshot.claims.values()
        ):
            raise ValueError("EvidenceTree contains an active verification")
        finish_payload = actions[-1].get("payload")
        if finish_payload != {"report": report}:
            raise ValueError("campaign finish action does not bind the EvidenceTree report")
        condition_details = {
            "strict_replay_verified": True,
            "claim_families": len(snapshot.claims),
            "verifications": len(snapshot.verifications),
            "all_verifications_terminal": True,
        }
    else:
        if (episode_root / "evidence-tree").exists() or (
            episode_root / "confirmation-receipts"
        ).exists():
            raise ValueError("control episode contains protected confirmation state")
        claim, report = _selected_control_claim(episode_root, result_summary)
        del claim
        condition_details = {
            "confirmation_state_absent": True,
            "control_submission_authenticated": True,
        }

    analysis_details = _validate_analysis(
        episode_root,
        result_summary=result_summary,
        report=report,
        artifacts_by_experiment=artifacts_by_experiment,
    )
    bundle_manifest = _bundle_manifest(episode_root)
    return {
        "passed": True,
        "condition": condition,
        "pair_index": pair_index,
        "confirmation_seed": expected_seed,
        "job_id": job_id,
        "episode": episode_root.name,
        "unique_public_experiments": len(experiment_details),
        "policy_runs": 2 * len(experiment_details),
        "public_experiments": experiment_details,
        "action_checks": action_summary,
        "condition_checks": condition_details,
        "analysis_checks": analysis_details,
        "bundle_files": bundle_manifest,
        "bundle_manifest_sha256": _digest(bundle_manifest),
    }


def _discover_episodes(
    episodes_root: Path,
) -> tuple[list[tuple[CampaignCondition, int, str, Path]], list[str]]:
    discovered: list[tuple[CampaignCondition, int, str, Path]] = []
    errors: list[str] = []
    for condition in EXPECTED_CONDITIONS:
        condition_root = episodes_root / condition
        if condition_root.is_symlink() or not condition_root.is_dir():
            errors.append(f"missing real condition directory: {condition}")
            continue
        by_index: dict[int, Path] = {}
        for path in sorted(condition_root.iterdir()):
            if not path.is_dir() or path.is_symlink():
                errors.append(f"unexpected condition entry: {condition}/{path.name}")
                continue
            match = EPISODE_NAME_RE.fullmatch(path.name)
            if match is None:
                errors.append(f"unexpected episode directory: {condition}/{path.name}")
                continue
            pair_index = int(match.group(1))
            if pair_index in by_index:
                errors.append(f"duplicate pair index {pair_index} in {condition}")
                continue
            by_index[pair_index] = path
            discovered.append((condition, pair_index, match.group(2), path))
        missing = sorted(set(EXPECTED_PAIR_INDICES) - set(by_index))
        extra = sorted(set(by_index) - set(EXPECTED_PAIR_INDICES))
        if missing or extra:
            errors.append(
                f"{condition} pair indices mismatch; missing={missing}, extra={extra}"
            )
    discovered.sort(key=lambda item: (EXPECTED_CONDITIONS.index(item[0]), item[1]))
    return discovered, errors


def audit_campaign(episodes_root: Path) -> dict[str, Any]:
    root = episodes_root.resolve()
    if episodes_root.is_symlink() or not root.is_dir():
        raise ValueError("episodes root must be a real directory")
    discovered, global_errors = _discover_episodes(root)
    records: list[dict[str, Any]] = []
    for condition, pair_index, job_id, episode_root in discovered:
        try:
            record = audit_episode(
                episode_root,
                condition=condition,
                pair_index=pair_index,
                job_id=job_id,
            )
        except Exception as error:  # emit a complete immutable rejection record
            record = {
                "passed": False,
                "condition": condition,
                "pair_index": pair_index,
                "confirmation_seed": 100 + pair_index,
                "job_id": job_id,
                "episode": episode_root.name,
                "error_type": type(error).__name__,
                "error": str(error),
            }
        records.append(record)
    expected_keys = {
        (condition, pair_index)
        for condition in EXPECTED_CONDITIONS
        for pair_index in EXPECTED_PAIR_INDICES
    }
    observed_keys = {
        (record["condition"], record["pair_index"]) for record in records
    }
    overall_pass = bool(
        not global_errors
        and observed_keys == expected_keys
        and len(records) == 8
        and all(record.get("passed") is True for record in records)
    )
    audit: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "overall_pass": overall_pass,
        "expected_conditions": list(EXPECTED_CONDITIONS),
        "expected_pair_indices": list(EXPECTED_PAIR_INDICES),
        "expected_confirmation_seeds": list(EXPECTED_CONFIRMATION_SEEDS),
        "global_errors": global_errors,
        "episodes": records,
        "auditor_source_sha256": _sha256_file(Path(__file__).resolve()),
    }
    audit["audit_sha256"] = _digest(audit)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Strictly audit one published interleaved campaign"
    )
    parser.add_argument("--episodes-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args(argv)
    audit = audit_campaign(arguments.episodes_root)
    _write_once(arguments.output.resolve(), audit)
    return 0 if audit["overall_pass"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "audit_campaign",
    "audit_episode",
    "main",
]
