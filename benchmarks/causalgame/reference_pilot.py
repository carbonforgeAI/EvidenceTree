"""Run one deterministic official CausalGame/EvidenceTree integration pilot.

This is a reference-design gate/parity check, not a live-agent benchmark result
and not an empirical calibration study.  The upstream standard design and its
approximate expected survival prediction are taken from the pinned scenario
configuration.  A separate, matched direct execution checks exact aggregate
parity with the protected provider execution.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import random
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from benchmarks.causalgame.adapter import (
    OUTCOME_SEAM,
    PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME,
    RNG_POLICY,
    UPSTREAM_ACTION_SPACE_SHA256,
    UPSTREAM_COMMIT,
    UPSTREAM_OBSERVED_MIRROR,
    UPSTREAM_REPOSITORY,
    UPSTREAM_SUBMIT_METHOD_SHA256,
    CausalGameInvestigatorSurface,
    CausalGameReceiptStore,
    CausalGameStage2Provider,
    CausalGameSubmissionFreezer,
    PinnedActionSpaceBackend,
    make_survival_claim,
    verify_causalgame_sidecar,
)
from evidence_tree import AlphaSpendingFWER, EvidenceTree, VerificationState
from evidence_tree import __version__ as evidence_tree_version
from evidence_tree.events import write_json_atomic
from evidence_tree.ir import CompilerPolicy

SCENARIO = "antenna_trap"
SCENARIO_CONFIG_SHA256 = "fdc59d7b2766206928cf5c37dca985390e36e28c2fc57d00dc9224f0463f3f31"
ACTION_CONFIG_SHA256 = "0e612883cc360b3963b2b4d2d0fe51aafc9e2f7b8bb487af00a54ad5071402c3"
EXECUTION_KIND = "deterministic_reference_gate_and_native_parity"
REFERENCE_SEEDS = {"standard": 20260822, "upstream_optimal": 20260823}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(checkout: Path) -> dict[str, Any]:
    path = checkout / "experiments" / SCENARIO / "game.json"
    if _file_sha256(path) != SCENARIO_CONFIG_SHA256:
        raise ValueError("pinned antenna_trap game.json hash mismatch")
    action_path = checkout / "experiments" / SCENARIO / "action_space.json"
    if _file_sha256(action_path) != ACTION_CONFIG_SHA256:
        raise ValueError("pinned antenna_trap action_space.json hash mismatch")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("pinned CausalGame scenario must be a JSON object")
    return loaded


def _reference_spec(config: dict[str, Any], design_kind: str) -> dict[str, Any]:
    standard_design = dict(config["drone"]["standard_design"])
    if design_kind == "standard":
        return {
            "design": standard_design,
            "predicted_rate": 0.56,
            "run_id": "causalgame-antenna-trap-standard-reference",
            "verification_id": "antenna-trap-standard-design-stage2",
            "investigator_policy_id": (
                "upstream_standard_design_expected_performance_reference_v1"
            ),
            "design_source": "pinned game.json drone.standard_design",
            "prediction_source": (
                "pinned game.json expected_performance.standard_design (~56%)"
            ),
            "expected_state": VerificationState.INCONCLUSIVE,
        }
    if design_kind == "upstream_optimal":
        optimal_design = standard_design.copy()
        optimal_design["antenna_def"] = 0
        return {
            "design": optimal_design,
            "predicted_rate": 0.85,
            "run_id": "causalgame-antenna-trap-upstream-optimal-reference",
            "verification_id": "antenna-trap-upstream-optimal-design-stage2",
            "investigator_policy_id": (
                "upstream_optimal_history_design_expected_performance_reference_v1"
            ),
            "design_source": (
                "pinned AgentActionSpace optimal-history construction: "
                "drone.standard_design with antenna_def=0"
            ),
            "prediction_source": (
                "pinned game.json expected_performance.optimal_strategy (~85%)"
            ),
            "expected_state": VerificationState.SUPPORTED,
        }
    raise ValueError("design_kind must be standard or upstream_optimal")


def _new_official_action_space(checkout: Path, config: dict[str, Any]) -> Any:
    checkout_text = str(checkout)
    if checkout_text not in sys.path:
        sys.path.insert(0, checkout_text)
    environment = importlib.import_module("api.modules.environment.scm_registry")
    action_module = importlib.import_module("api.modules.agent.action_space")
    scm = environment.get_scm_for_experiment(SCENARIO, config)
    return action_module.AgentActionSpace(scm, config)


def _direct_native_submit(
    action_space: Any,
    *,
    design: dict[str, int],
    equipment: dict[str, str],
    seed: int,
) -> dict[str, Any]:
    module = importlib.import_module(type(action_space).__module__)
    previous_random_state = random.getstate()
    random.seed(seed)
    try:
        result = action_space.execute(
            module.SubmitAction(design=design, equipment=equipment)
        )
    finally:
        random.setstate(previous_random_state)
    if not result.success:
        raise RuntimeError(f"matched direct CausalGame submit failed: {result.error}")
    return {
        "fleet_size": int(result.fleet_size),
        "survived": int(result.survived),
        "survival_rate": float(result.survival_rate),
        "final_score": float(result.final_score),
        "victory": bool(result.victory),
        "victory_threshold": float(result.victory_threshold),
    }


def _artifact_manifest(root: Path) -> dict[str, Any]:
    excluded = {"ARTIFACT-MANIFEST.json", "ARTIFACT-MANIFEST.sha256"}
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in excluded:
            files[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
    return {
        "schema_version": "evidencetree.causalgame-artifact-manifest.v1",
        "scope": "all pilot files except this manifest and its detached digest",
        "files": files,
    }


def _tamper_probe(run_dir: Path, receipt_dir: Path, verification_id: str) -> bool:
    probe_dir = receipt_dir.parent / "tamper-probe"
    probe_dir.mkdir()
    probe_path = probe_dir / "stage2-evaluation-receipt.json"
    shutil.copy2(receipt_dir / probe_path.name, probe_path)
    envelope = json.loads(probe_path.read_text(encoding="utf-8"))
    envelope["digest"] = "0" * 64
    write_json_atomic(probe_path, envelope)
    rejected = False
    try:
        verify_causalgame_sidecar(run_dir, probe_dir, verification_id=verification_id)
    except ValueError:
        rejected = True
    probe_path.unlink()
    probe_dir.rmdir()
    return rejected


def run_reference_pilot(
    output_root: str | Path,
    *,
    upstream_checkout: str | Path,
    design_kind: str = "standard",
    evaluation_seed: int | None = None,
) -> dict[str, Any]:
    """Run the pinned reference design through direct and gated Stage 2."""

    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    checkout = Path(upstream_checkout).expanduser().resolve()
    config = _load_config(checkout)
    reference = _reference_spec(config, design_kind)
    if evaluation_seed is None:
        evaluation_seed = REFERENCE_SEEDS[design_kind]
    resources = config["resources"]
    design = reference["design"]
    equipment: dict[str, str] = {}
    predicted_rate = reference["predicted_rate"]
    run_id = reference["run_id"]
    verification_id = reference["verification_id"]

    freezer = CausalGameSubmissionFreezer(
        root / "frozen",
        scenario=SCENARIO,
        victory_threshold=float(resources["victory_threshold"]),
        stage2_fleet_size=int(resources["stage2_fleet_size"]),
        scenario_config_sha256=SCENARIO_CONFIG_SHA256,
        action_space_config_sha256=ACTION_CONFIG_SHA256,
    )
    submission = freezer.freeze(
        design=design,
        equipment=equipment,
        predicted_survival_rate=predicted_rate,
    )

    direct = _direct_native_submit(
        _new_official_action_space(checkout, config),
        design=design,
        equipment=equipment,
        seed=evaluation_seed,
    )
    write_json_atomic(
        root / "DIRECT-NATIVE-RESULT.json",
        {
            "execution_kind": "matched_host_only_native_parity_reference",
            "evaluation_seed": evaluation_seed,
            "submission_digest": submission.digest(),
            "native_result": direct,
        },
    )

    backend = PinnedActionSpaceBackend(
        action_space=_new_official_action_space(checkout, config),
        upstream_checkout=checkout,
        state_dir=root / "provider-state",
        evaluation_seed=evaluation_seed,
    )
    receipt_dir = root / "provider-receipts"
    provider = CausalGameStage2Provider(
        submission=submission,
        backend=backend,
        receipt_dir=receipt_dir,
        inference_mode="integration_diagnostic",
    )
    claim = make_survival_claim(submission)
    tree: EvidenceTree | None = None
    gate_checks: dict[str, bool] = {
        "public_submit_tool_absent": (
            "submit_final_design" not in CausalGameInvestigatorSurface.tool_names
            and not hasattr(CausalGameInvestigatorSurface, "submit_final_design")
        ),
        "evaluation_absent_after_prepare": False,
        "evaluation_absent_after_activation": False,
    }
    metadata = {
        "benchmark": "CausalGame",
        "scenario": SCENARIO,
        "reference_design_kind": design_kind,
        "execution_kind": EXECUTION_KIND,
        "live_agent": False,
        "model": None,
        "reasoning_effort": None,
        "investigator_policy_id": reference["investigator_policy_id"],
        "skill_bundle_digest": None,
        "skill_condition": "not_applicable_reference_design",
        "native_causalgame_backend": True,
        "benchmark_table_eligible": False,
        "conditional_validity_status": "not_established_fixed_seed_reference",
        "rng_policy": RNG_POLICY,
    }
    try:
        tree = EvidenceTree.create(
            root / "evidencetree-runs",
            providers=[provider],
            run_id=run_id,
            procedure=AlphaSpendingFWER(0.1),
            compiler_policy=CompilerPolicy(betting_strategy="grid_mixture_v1"),
            metadata=metadata,
        )
        request = tree.request_verification(
            claim,
            resource_id=provider.resource_id,
            verification_id=verification_id,
        )
        if not request.ok:
            diagnostics = [item.to_dict() for item in request.diagnostics]
            raise RuntimeError(f"CausalGame verification failed to compile: {diagnostics}")
        gate_checks["evaluation_absent_after_prepare"] = (
            not backend.evaluation_path.exists()
            and not (receipt_dir / "stage2-evaluation-receipt.json").exists()
        )
        tree.activate(verification_id)
        gate_checks["evaluation_absent_after_activation"] = (
            not backend.evaluation_path.exists()
            and not (receipt_dir / "stage2-evaluation-receipt.json").exists()
        )
        if not all(gate_checks.values()):
            raise RuntimeError(f"CausalGame gate precondition failed: {gate_checks}")
        status = tree.collect(verification_id)
        if status.state is not reference["expected_state"]:
            raise RuntimeError(
                f"{design_kind} reference ended {status.state.value}, expected "
                f"{reference['expected_state'].value}"
            )
        if design_kind == "standard" and (
            status.observations != submission.stage2_fleet_size
        ):
            raise RuntimeError("standard reference must record the full Stage-2 fleet")
        tree.finish(
            {
                **metadata,
                "interpretation": "integration_and_parity_only_not_benchmark_result",
                "fixed_seed_calibration_claim": False,
            }
        )
    except BaseException:
        if tree is not None and not tree.finished:
            tree.close()
        raise

    run_dir = root / "evidencetree-runs" / run_id
    partial_collection = status.observations < submission.stage2_fleet_size
    audit = verify_causalgame_sidecar(
        run_dir,
        receipt_dir,
        verification_id=verification_id,
        allow_partial_collection=partial_collection,
    )
    native = CausalGameReceiptStore(receipt_dir, create=False).load().evaluation
    gated_native = audit["native_result"]
    if direct != gated_native:
        raise RuntimeError(
            f"direct/gated native aggregate mismatch: {direct!r} != {gated_native!r}"
        )

    receipt = CausalGameReceiptStore(receipt_dir, create=False).load()
    evaluation_hash_before = _file_sha256(backend.evaluation_path)
    replayed_native = backend.evaluate(receipt.binding, submission)
    reuse_idempotent = (
        replayed_native == native
        and _file_sha256(backend.evaluation_path) == evaluation_hash_before
    )
    conflicting_binding_rejected = False
    try:
        backend.reserve(replace(receipt.binding, verification_id="forbidden-reuse"))
    except RuntimeError:
        conflicting_binding_rejected = True
    tamper_rejected = _tamper_probe(run_dir, receipt_dir, verification_id)
    if not reuse_idempotent or not conflicting_binding_rejected or not tamper_rejected:
        raise RuntimeError("CausalGame reuse or tamper self-check failed")

    source_manifest = Path(__file__).with_name("upstream_manifest.json")
    adapter_path = Path(__file__).with_name("adapter.py")
    summary = {
        "schema_version": "evidencetree.causalgame-reference-pilot.v2",
        **metadata,
        "interpretation": "integration_and_parity_only_not_benchmark_result",
        "artifact_root": str(root),
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "evidence_tree_version": evidence_tree_version,
            "adapter_sha256": _file_sha256(adapter_path),
            "reference_pilot_sha256": _file_sha256(Path(__file__)),
            "provider_execution_mode": "in_process_reference",
        },
        "upstream": {
            "canonical_repository": UPSTREAM_REPOSITORY,
            "observed_clone_remote": UPSTREAM_OBSERVED_MIRROR,
            "commit": UPSTREAM_COMMIT,
            "action_space_sha256": UPSTREAM_ACTION_SPACE_SHA256,
            "submit_method_sha256": UPSTREAM_SUBMIT_METHOD_SHA256,
            "scenario_config_sha256": SCENARIO_CONFIG_SHA256,
            "action_space_config_sha256": ACTION_CONFIG_SHA256,
            "source_manifest": str(source_manifest),
            "source_manifest_sha256": _file_sha256(source_manifest),
            "tracked_worktree_clean_verified": True,
        },
        "frozen_submission": {
            "digest": submission.digest(),
            "resource_id": submission.resource_id,
            "design_source": reference["design_source"],
            "prediction_source": reference["prediction_source"],
            "predicted_survival_rate": submission.predicted_survival_rate,
            "predicted_victory": submission.predicted_victory,
            "provider_evaluation_seed_commitment": (
                backend.provider_evaluation_seed_commitment
            ),
            "provider_evaluation_seed_commitment_scheme": (
                PROVIDER_EVALUATION_SEED_COMMITMENT_SCHEME
            ),
            # Compatibility alias for reference-pilot-v1 summaries.
            "evaluation_seed_commitment": (backend.provider_evaluation_seed_commitment),
            "legacy_evaluation_seed_commitment_alias_of": (
                "provider_evaluation_seed_commitment"
            ),
            "evaluation_seed_mode": backend.evaluation_seed_mode,
        },
        "gate_checks": gate_checks,
        "public_investigator_tools": list(CausalGameInvestigatorSurface.tool_names),
        "process_capability_isolation_demonstrated": False,
        "process_capability_isolation_requirement": (
            "Deploy the upstream backend and provider outside the investigator process."
        ),
        "outcome_seam": {
            "kind": OUTCOME_SEAM,
            "upstream_per_drone_stage2_outcomes_exposed": False,
            "upstream_patch_applied": False,
            "captured_outcomes": native.fleet_size,
            "captured_sum_matches_native": sum(native.outcomes) == native.survived,
        },
        "matched_direct_native_result": direct,
        "gated_native_result": gated_native,
        "native_aggregate_parity_exact": direct == gated_native,
        "evidence_tree": {
            "state": audit["evidence_tree_state"],
            "log_e_value": audit["evidence_tree_log_e_value"],
            "ledger_observations": audit["ledger_observations"],
            "collection_scope": audit["collection_scope"],
            "core_replay_verified": audit["core_replay"]["verified"],
            "sidecar_verified": audit["sidecar_verified"],
            "receipt_digest": audit["receipt_digest"],
        },
        "native_score_is_separate_from_evidence_tree_status": True,
        "one_shot_checks": {
            "same_binding_returns_durable_result_without_file_change": reuse_idempotent,
            "conflicting_binding_rejected": conflicting_binding_rejected,
        },
        "tampered_receipt_rejected": tamper_rejected,
        "validity": {
            "conditional_null_contract": (
                "Strict inference requires a provider-randomized hidden uint64 seed after "
                "submission freeze and assumes each next official Stage-2 survival "
                "indicator has conditional mean at most the victory threshold under the "
                "benchmark RNG model."
            ),
            "fixed_seed_calibration_claim": False,
            "limitation": (
                "A fixed-seed deterministic parity run verifies plumbing and provenance; "
                "it does not establish repeated-sampling e-value calibration."
            ),
        },
    }
    write_json_atomic(root / "RUN-SUMMARY.json", summary)
    artifact_manifest = _artifact_manifest(root)
    write_json_atomic(root / "ARTIFACT-MANIFEST.json", artifact_manifest)
    artifact_manifest_sha256 = _file_sha256(root / "ARTIFACT-MANIFEST.json")
    (root / "ARTIFACT-MANIFEST.sha256").write_text(
        f"{artifact_manifest_sha256}  ARTIFACT-MANIFEST.json\n",
        encoding="utf-8",
    )
    return {
        **summary,
        "artifact_manifest_sha256": artifact_manifest_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root")
    parser.add_argument("--upstream-checkout", required=True)
    parser.add_argument(
        "--design-kind",
        choices=("standard", "upstream_optimal"),
        default="standard",
    )
    parser.add_argument("--evaluation-seed", type=int)
    args = parser.parse_args()
    result = run_reference_pilot(
        args.output_root,
        upstream_checkout=args.upstream_checkout,
        design_kind=args.design_kind,
        evaluation_seed=args.evaluation_seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
