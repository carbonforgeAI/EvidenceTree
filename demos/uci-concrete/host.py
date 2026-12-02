"""Trusted EvidenceTree host for the project-local UCI Concrete demo."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from evidence_tree import ELOND, Claim, EvidenceTree
from evidence_tree.ir import MeasurementContract, ObservationModel, VerificationProtocol
from evidence_tree.mcp_server import MCPHost
from evidence_tree.procedures import procedure_from_dict
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)
from evidence_tree.replay import load_snapshot

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from candidate_model import (  # noqa: E402
    SOURCE_FEATURES,
    predict_candidate,
    validate_candidate,
)

RESOURCE_PREFIX = "uci-concrete/heldout-v"
ENDPOINT = "paired clipped absolute-error improvement divided by 100 MPa"
FEATURES = SOURCE_FEATURES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw


def _manifest() -> dict[str, Any]:
    path = PROJECT_ROOT / "data" / "split-manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run scripts/setup_data.py")
    manifest = _load_json(path)
    resources = manifest.get("confirmation_resources")
    if not isinstance(resources, list) or not resources:
        raise ValueError("split manifest has no confirmation resource bank")
    return manifest


def _scoped_json_path(value: object, directory: Path, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"claim.metadata.{field} must name a frozen JSON artifact")
    root = directory.resolve()
    resolved = (PROJECT_ROOT / value).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError(f"{field} must stay under {root}") from None
    if resolved.suffix != ".json" or not resolved.is_file():
        raise FileNotFoundError(f"frozen artifact does not exist: {resolved}")
    return resolved


def _candidate_path(value: object) -> Path:
    return _scoped_json_path(
        value, PROJECT_ROOT / "models" / "candidates", "candidate_path"
    )


def _prospectus_path(value: object) -> Path:
    return _scoped_json_path(
        value, PROJECT_ROOT / "analysis" / "prospectuses", "prospectus_path"
    )


class ConcreteHeldOutProvider:
    """One deterministic one-shot shard, bound to one frozen candidate."""

    provider_id = "uci-concrete-local-provider"

    def __init__(
        self,
        resource: dict[str, Any],
        *,
        run_dir: Path,
        expected_candidate: tuple[str, str] | None = None,
    ) -> None:
        self.resource_id = str(resource["resource_id"])
        self._run_dir = run_dir
        self._rows = int(resource["rows"])
        self._confirmation_path = (PROJECT_ROOT / str(resource["path"])).resolve()
        self._confirmation_digest = str(resource["sha256"])
        if not self._confirmation_path.is_file():
            raise FileNotFoundError(
                f"missing confirmation shard {self._confirmation_path}; run setup"
            )
        if _sha256(self._confirmation_path) != self._confirmation_digest:
            raise ValueError(f"confirmation shard digest mismatch: {self.resource_id}")
        self._candidate_path: Path | None = None
        self._candidate_digest: str | None = None
        self._candidate: dict[str, Any] | None = None
        if expected_candidate is not None:
            path, digest = expected_candidate
            self._bind_candidate(path, digest)
        self._reservation: ResourceBinding | None = None

    def _bind_candidate(self, path_value: str, expected_digest: str) -> None:
        path = _candidate_path(path_value)
        digest = _sha256(path)
        if digest != expected_digest:
            raise ValueError(
                f"{path_value} changed after {self.resource_id} was bound; restore "
                "the frozen artifact before resuming"
            )
        candidate = _load_json(path)
        validate_candidate(candidate)
        self._candidate_path = path
        self._candidate_digest = digest
        self._candidate = candidate

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        path_value = claim.metadata.get("candidate_path")
        digest_value = claim.metadata.get("candidate_sha256")
        prospectus_value = claim.metadata.get("prospectus_path")
        prospectus_digest = claim.metadata.get("prospectus_sha256")
        if not all(
            isinstance(value, str)
            for value in (
                path_value,
                digest_value,
                prospectus_value,
                prospectus_digest,
            )
        ):
            raise ValueError(
                "claim metadata must include candidate_path, candidate_sha256, "
                "prospectus_path, and prospectus_sha256"
            )
        assert isinstance(path_value, str)
        assert isinstance(digest_value, str)
        assert isinstance(prospectus_value, str)
        assert isinstance(prospectus_digest, str)
        self._bind_candidate(path_value, digest_value)
        prospectus_path = _prospectus_path(prospectus_value)
        if _sha256(prospectus_path) != prospectus_digest:
            raise ValueError("prospectus changed after its digest was declared")
        prospectus = _load_json(prospectus_path)
        if (
            prospectus.get("schema_version") != 1
            or prospectus.get("kind") != "uci_concrete_candidate_prospectus"
        ):
            raise ValueError("unsupported prospectus schema")
        readiness = prospectus.get("readiness")
        if not isinstance(readiness, dict) or readiness.get("eligible") is not True:
            raise ValueError("prospectus did not pass the discovery readiness gate")
        candidate_plan = prospectus.get("candidate")
        if not isinstance(candidate_plan, dict) or (
            candidate_plan.get("path") != path_value
            or candidate_plan.get("sha256") != digest_value
        ):
            raise ValueError("prospectus does not bind the submitted candidate")
        assert self._candidate is not None
        if (
            candidate_plan.get("name") != self._candidate.get("candidate_name")
            or candidate_plan.get("feature_map")
            != self._candidate.get("feature_map")
            or candidate_plan.get("ridge_lambda")
            != self._candidate.get("ridge_lambda")
        ):
            raise ValueError("prospectus candidate description is inconsistent")
        claim_plan = prospectus.get("claim_plan")
        if not isinstance(claim_plan, dict):
            raise ValueError("prospectus has no scientific claim plan")
        planned_claim = Claim.from_dict(
            {
                "ir_version": 2,
                "statement": claim_plan.get("statement"),
                "population": claim_plan.get("population"),
                "endpoint": claim_plan.get("endpoint"),
                "estimand": claim_plan.get("estimand"),
                "hypothesis": {
                    "kind": claim_plan.get("hypothesis_kind"),
                    "direction": claim_plan.get("direction"),
                    "null_boundary": claim_plan.get("null_boundary"),
                },
                "metadata": {},
            }
        )
        if (
            claim_plan.get("scientific_digest")
            != planned_claim.scientific_digest()
            or planned_claim.scientific_digest() != claim.scientific_digest()
        ):
            raise ValueError("submitted scientific claim differs from the prospectus")
        resource_plan = prospectus.get("resource_plan")
        planned_ids = (
            resource_plan.get("resource_ids")
            if isinstance(resource_plan, dict)
            else None
        )
        if (
            not isinstance(planned_ids, list)
            or not planned_ids
            or any(not isinstance(item, str) for item in planned_ids)
        ):
            raise ValueError("prospectus has no valid ordered resource allocation")
        prior_verifications = 0
        if (self._run_dir / "manifest.json").is_file():
            snapshot = load_snapshot(self._run_dir)
            family = snapshot.claims.get(claim.scientific_digest())
            if family is not None:
                prior_verifications = len(family.verification_ids)
                expected_claim_index = family.claim_index
                expected_completed_supports = family.completed_supports
                expected_alpha = family.allocated_alpha
            else:
                expected_claim_index = len(snapshot.claims) + 1
                expected_completed_supports = sum(
                    item.supported for item in snapshot.claims.values()
                )
                procedure = procedure_from_dict(snapshot.manifest["procedure"])
                expected_alpha = procedure.allocation(
                    expected_claim_index, expected_completed_supports
                )
            multiplicity = prospectus.get("multiplicity_plan")
            simulation = prospectus.get("power_simulation")
            if not isinstance(multiplicity, dict) or not isinstance(simulation, dict):
                raise ValueError("prospectus lacks multiplicity-aware power planning")
            if (
                multiplicity.get("claim_index") != expected_claim_index
                or multiplicity.get("completed_supports")
                != expected_completed_supports
                or not math.isclose(
                    float(simulation.get("allocated_alpha", math.nan)),
                    expected_alpha,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
            ):
                raise ValueError(
                    "prospectus is stale for the current EvidenceTree family state"
                )
        if prior_verifications >= len(planned_ids):
            raise ValueError("prospectus validation budget is exhausted")
        if planned_ids[prior_verifications] != self.resource_id:
            raise ValueError(
                "resource request differs from the next prospectus allocation: "
                f"expected {planned_ids[prior_verifications]!r}"
            )
        assert self._candidate_path is not None
        assert self._candidate_digest is not None
        contract = MeasurementContract(
            contract_id="uci-concrete-paired-error-v1",
            endpoint=ENDPOINT,
            experimental_unit="one prespecified UCI Concrete confirmation row",
            observation=ObservationModel("bounded_scalar", -1.0, 1.0),
            measurement=(
                "clip(abs(target - training_mean) - abs(target - frozen_prediction), "
                "-100, 100) / 100"
            ),
            support_justification=(
                "clipping paired absolute-error improvements to [-100, 100] MPa "
                "places every normalized observation in [-1, 1]"
            ),
            conditional_null_assumption=(
                "under the declared null, each next row in the provider-fixed shard "
                "order obeys the claim's conditional-mean boundary"
            ),
        )
        manifest = _manifest()
        return ConfirmationPlan(
            provider_id=self.provider_id,
            provider_version="2",
            resource_id=self.resource_id,
            declared_access_mode="attested",
            measurement_contract=contract,
            protocol=VerificationProtocol(
                design_id=f"uci-concrete-fixed-shard-v2:{self.resource_id}",
                method="prospective paired held-out prediction comparison",
                comparison="frozen candidate versus discovery-target mean",
                measurement_contract_id=contract.contract_id,
                experimental_allocation={
                    "resource_id": self.resource_id,
                    "split_seed": manifest["split_seed"],
                },
                information_boundary=(
                    "candidate path and digest are frozen during preparation; shard "
                    "rows are first parsed by stream after activation"
                ),
                maximum_observations=self._rows,
            ),
            metadata={
                "archive_sha256": manifest["archive_sha256"],
                "candidate_path": self._candidate_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "candidate_sha256": self._candidate_digest,
                "confirmation_sha256": self._confirmation_digest,
                "prospectus_path": prospectus_value,
                "prospectus_sha256": prospectus_digest,
                "local_demo_only": True,
            },
        )

    def reserve(self, binding: ResourceBinding) -> None:
        if self._candidate is None:
            raise RuntimeError("the provider has no frozen candidate")
        if self._reservation is None:
            self._reservation = binding
        elif self._reservation != binding:
            raise RuntimeError(f"{self.resource_id} is already reserved")

    def _predict(self, row: dict[str, str]) -> float:
        if self._candidate is None:
            raise RuntimeError("the provider has no frozen candidate")
        raw = [[float(row[feature]) for feature in FEATURES]]
        prediction = float(predict_candidate(self._candidate, raw)[0])
        if not math.isfinite(prediction):
            raise ValueError("candidate produced a non-finite prediction")
        return prediction

    def stream(self, binding: ResourceBinding) -> Iterable[ConfirmationObservation]:
        if binding != self._reservation:
            raise ValueError(f"unknown binding for {self.resource_id}")
        assert self._candidate is not None
        baseline = float(self._candidate["baseline_prediction"])
        with self._confirmation_path.open(newline="", encoding="utf-8") as source:
            for position, row in enumerate(csv.DictReader(source), start=1):
                target = float(row["compressive_strength_mpa"])
                improvement = abs(target - baseline) - abs(target - self._predict(row))
                value = max(-1.0, min(1.0, improvement / 100.0))
                yield ConfirmationObservation(
                    position=position,
                    observation_id=f"{self.resource_id}:row-{row['uci_row_id']}",
                    value=value,
                )


def _active_candidate_bindings(run_dir: Path) -> dict[str, tuple[str, str]]:
    if not (run_dir / "manifest.json").is_file():
        return {}
    snapshot = load_snapshot(run_dir)
    bindings: dict[str, tuple[str, str]] = {}
    for view in snapshot.verifications.values():
        if view.state not in {"prepared", "active"}:
            continue
        metadata = view.plan.get("metadata", {})
        path = metadata.get("candidate_path")
        digest = metadata.get("candidate_sha256")
        resource_id = view.plan.get("resource_id")
        if not all(isinstance(value, str) for value in (path, digest, resource_id)):
            raise ValueError("active ledger entry lacks a frozen candidate binding")
        bindings[resource_id] = (path, digest)
    return bindings


def build_host() -> MCPHost:
    run_dir = Path(
        os.environ.get("EVIDENCE_TREE_RUN_DIR")
        or os.environ.get(
            "EVIDENCE_TREE_CONCRETE_RUN_DIR",
            str(PROJECT_ROOT / "runs" / "evidencetree" / "concrete-v1"),
        )
    ).expanduser().resolve()
    manifest = _manifest()
    active_bindings = _active_candidate_bindings(run_dir)
    providers = [
        ConcreteHeldOutProvider(
            resource,
            run_dir=run_dir,
            expected_candidate=active_bindings.get(str(resource["resource_id"])),
        )
        for resource in manifest["confirmation_resources"]
    ]
    if (run_dir / "manifest.json").is_file():
        tree = EvidenceTree.resume(run_dir, providers=providers)
    else:
        tree = EvidenceTree.create(
            run_dir.parent,
            run_id=run_dir.name,
            providers=providers,
            procedure=ELOND(0.10),
            metadata={
                "dataset": "UCI Concrete Compressive Strength",
                "demo_project": str(PROJECT_ROOT),
                "confirmation_resources": len(providers),
            },
        )
    return MCPHost(tree=tree, workspace=PROJECT_ROOT, git_policy="record")
