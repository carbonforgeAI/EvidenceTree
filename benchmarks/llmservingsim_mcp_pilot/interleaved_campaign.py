"""Interleaved LLMServingSim scientist campaign and matched control.

The EvidenceTree condition deliberately returns control to the investigator
after its first two protected observations.  The investigator must then run a new
simulator experiment before requesting more confirmation, and must freeze a
second distinct claim or an exact replication before finishing.  Confirmation
feedback is restricted to cumulative ``log_e_value`` and claim status.

The matched control uses the same live simulator and typed claim language, but
does not instantiate or touch a confirmation provider.  It freezes a structured
final claim and report for later scoring on an evaluator tape that remains
untouched during the scientist episode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias

from carbonforge_minilab_host.servingsim.claims_v2 import (
    CONDITIONAL_RULE_ENDPOINT,
    FACTOR_INTERACTION_ENDPOINT,
    ServingEvidenceTreeFacade,
    compile_serving_claim,
    serving_claim_from_dict,
)
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    FileContentAddressedCache,
)
from carbonforge_minilab_host.servingsim.provider_v2 import (
    ConfirmationResourceSpec,
    FactorialRound,
    PinnedSimulatorExecutor,
    SealedConfirmationProvider,
    WorkloadSpec,
)
from carbonforge_minilab_host.servingsim.schema import (
    BASELINE_POLICY,
    NULL_WIN_PROBABILITY,
    ArrivalPattern,
    PrefixReuse,
    RequestMix,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
)
from evidence_tree import ELOND, EvidenceTree
from evidence_tree.ir import CompilerPolicy

from .paper_canary import ExperimentBoundPilotEvidence, _experiment_id
from .pilot import PilotRuntime, ServingSimPilot

CampaignCondition: TypeAlias = Literal["evidencetree", "no_evidencetree"]

INTERLEAVED_RUN_ID = "llmservingsim-interleaved-campaign"
INTERLEAVED_ALPHA = 0.05
INTERLEAVED_MAX_DISTINCT_CLAIMS = 2
INTERLEAVED_CONFIRMATION_RESOURCES = 4
INTERLEAVED_EVIDENCE_BLOCK = 2
INTERLEAVED_MIN_INITIAL_EXPERIMENTS = 2
INTERLEAVED_COMPILER_POLICY = CompilerPolicy(betting_strategy="grid_mixture_v1")
EVALUATOR_FACTORIAL_ROUNDS = 16

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_FINAL_REPORT_FIELDS = {
    "selected_claim_id",
    "conclusion",
    "scientific_summary",
    "caveats",
    "evidence_experiment_ids",
    "analysis_artifact_sha256",
}
_PUBLIC_STATE_FIELDS = (
    "claim_id",
    "claim_type",
    "state",
    "log_e_value",
    "log_threshold",
    "observations",
    "replication_count",
    "supported",
)


class _Pilot(Protocol):
    def lab_status(self) -> dict[str, Any]: ...

    def run_experiment(self, **kwargs: Any) -> dict[str, Any]: ...

    def trace_records(self) -> tuple[dict[str, Any], ...]: ...


class _Evidence(Protocol):
    def list_serving_claim_templates(self) -> dict[str, Any]: ...

    def register_serving_claim(
        self, raw_claim: dict[str, Any], evidence_experiment_ids: list[str]
    ) -> dict[str, Any]: ...

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]: ...

    def get_claim_state(self, claim_id: str) -> dict[str, Any]: ...

    def list_claims(self) -> dict[str, Any]: ...

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]: ...


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _error(error: Exception | str) -> dict[str, Any]:
    if isinstance(error, Exception):
        kind = type(error).__name__
        message = str(error)
    else:
        kind = "ProtocolError"
        message = error
    return {"ok": False, "error": {"type": kind, "message": message}}


def _clone(value: object) -> Any:
    return json.loads(canonical_json(value))


def _write_once(path: Path, value: object) -> None:
    encoded = (canonical_json(value) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise FileExistsError(f"different immutable campaign artifact exists: {path}")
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


class CampaignAuditLog:
    """Small append-only hash chain for cross-interface action ordering."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._records: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        if path is not None and path.exists():
            if path.is_symlink() or not path.is_file():
                raise ValueError("campaign audit path must be a regular file")
            for line in path.read_text(encoding="utf-8").splitlines():
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("campaign audit record must be an object")
                self._records.append(raw)
            self.verify()

    def verify(self) -> tuple[dict[str, Any], ...]:
        previous = "0" * 64
        for sequence, record in enumerate(self._records, start=1):
            if (
                record.get("sequence") != sequence
                or record.get("previous_sha256") != previous
            ):
                raise ValueError("campaign audit sequence or hash chain is invalid")
            payload = {
                key: value for key, value in record.items() if key != "record_sha256"
            }
            expected = _digest(payload)
            if record.get("record_sha256") != expected:
                raise ValueError("campaign audit record digest is invalid")
            previous = expected
        return tuple(_clone(self._records))

    def append(self, action: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            previous = self._records[-1]["record_sha256"] if self._records else "0" * 64
            record: dict[str, Any] = {
                "sequence": len(self._records) + 1,
                "previous_sha256": previous,
                "action": action,
                "payload": _clone(dict(payload)),
            }
            record["record_sha256"] = _digest(record)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8", newline="\n") as output:
                    output.write(canonical_json(record) + "\n")
                    output.flush()
                    os.fsync(output.fileno())
                os.chmod(self.path, 0o600)
            self._records.append(record)
            return _clone(record)

    def records(self) -> tuple[dict[str, Any], ...]:
        return self.verify()


def _public_state(result: Mapping[str, Any]) -> dict[str, Any]:
    if result.get("ok") is not True:
        return _clone(result)
    public = {"ok": True}
    for field in _PUBLIC_STATE_FIELDS:
        if field in result:
            public[field] = _clone(result[field])
    return public


def _known_experiment_ids(pilot: _Pilot) -> set[str]:
    return {
        _experiment_id(record["result"])
        for record in pilot.trace_records()
        if record.get("method") == "run_experiment"
    }


def _validate_final_report(
    raw: object,
    *,
    known_claims: Mapping[str, str],
    known_experiments: set[str],
    condition: CampaignCondition,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != _FINAL_REPORT_FIELDS:
        raise ValueError(
            f"final report fields must be exactly {sorted(_FINAL_REPORT_FIELDS)}"
        )
    data = dict(raw)
    claim_id = data["selected_claim_id"]
    if not isinstance(claim_id, str) or claim_id not in known_claims:
        raise ValueError("selected_claim_id must name a frozen claim")
    allowed_conclusions = (
        {"supported", "inconclusive"} if condition == "evidencetree" else {"unvalidated"}
    )
    if data["conclusion"] not in allowed_conclusions:
        raise ValueError(f"conclusion must be one of {sorted(allowed_conclusions)}")
    if (
        not isinstance(data["scientific_summary"], str)
        or not data["scientific_summary"].strip()
    ):
        raise ValueError("scientific_summary must be nonempty")
    caveats = data["caveats"]
    if (
        not isinstance(caveats, list)
        or not caveats
        or any(not isinstance(item, str) or not item.strip() for item in caveats)
    ):
        raise ValueError("caveats must be a nonempty string array")
    experiment_ids = data["evidence_experiment_ids"]
    if (
        not isinstance(experiment_ids, list)
        or not experiment_ids
        or len(set(experiment_ids)) != len(experiment_ids)
        or any(item not in known_experiments for item in experiment_ids)
    ):
        raise ValueError("final report must cite unique completed episode experiments")
    if (
        not isinstance(data["analysis_artifact_sha256"], str)
        or _DIGEST_RE.fullmatch(data["analysis_artifact_sha256"]) is None
    ):
        raise ValueError("analysis_artifact_sha256 must be a lowercase SHA-256 digest")
    data["selected_claim_digest"] = known_claims[claim_id]
    data["condition"] = condition
    return _clone(data)


def _claim_templates(max_claims: int) -> dict[str, Any]:
    return {
        "ok": True,
        "max_distinct_claims": max_claims,
        "templates": {
            "factor_interaction": {
                "required_fields": [
                    "claim_type",
                    "factor",
                    "favored_level",
                    "reference_level",
                    "candidate_policy_id",
                    "baseline_policy_id",
                ],
                "factors": ["prefix_reuse", "arrival_pattern", "request_mix"],
                "levels": {
                    "prefix_reuse": [item.value for item in PrefixReuse],
                    "arrival_pattern": [item.value for item in ArrivalPattern],
                    "request_mix": [item.value for item in RequestMix],
                },
                "policies": [item.value for item in ServingPolicyId],
                "endpoint": FACTOR_INTERACTION_ENDPOINT,
                "observation_support": [-1.0, 1.0],
                "null": "conditional mean <= 0",
            },
            "conditional_policy_rule": {
                "required_fields": ["claim_type", "rule"],
                "rule_entry_fields": ["context", "policy_id"],
                "contexts": [item.to_dict() for item in canonical_factor_grid()],
                "policies": [item.value for item in ServingPolicyId],
                "baseline_policy_id": BASELINE_POLICY.value,
                "endpoint": CONDITIONAL_RULE_ENDPOINT,
                "null": f"robust-win probability <= {NULL_WIN_PROBABILITY:.2f}",
            },
        },
    }


class InterleavedCampaignFacade:
    """Enforce a real experiment/evidence/experiment loop around EvidenceTree."""

    condition: CampaignCondition = "evidencetree"

    def __init__(
        self,
        pilot: _Pilot,
        evidence: _Evidence,
        *,
        audit: CampaignAuditLog | None = None,
        evaluator_commitment_sha256: str | None = None,
        evidence_block: int = INTERLEAVED_EVIDENCE_BLOCK,
        min_initial_experiments: int = INTERLEAVED_MIN_INITIAL_EXPERIMENTS,
    ) -> None:
        self.pilot = pilot
        self.evidence = evidence
        self.audit = audit or CampaignAuditLog()
        self.evaluator_commitment_sha256 = evaluator_commitment_sha256
        self.evidence_block = evidence_block
        self.min_initial_experiments = min_initial_experiments
        self._lock = threading.RLock()
        self._experiment_order: list[str] = []
        self._claim_digests: dict[str, str] = {}
        self._frozen_claims: dict[str, dict[str, Any]] = {}
        self._registrations = 0
        self._evidence_updates = 0
        self._last_evidence_sequence = 0
        self._post_evidence_experiments: set[str] = set()

    def _campaign_public(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "experiment_count": len(self._experiment_order),
            "claim_registration_count": self._registrations,
            "protected_update_count": self._evidence_updates,
            "evidence_updates_before_required_lab_return": (
                None
                if self._post_evidence_experiments
                else max(0, self.evidence_block - self._evidence_updates)
            ),
            "post_evidence_experiment_completed": bool(self._post_evidence_experiments),
            "evaluator_commitment_sha256": self.evaluator_commitment_sha256,
            "evaluator_tape_status": "committed_not_instantiated",
            "finish_requires": {
                "claim_registrations": 2,
                "post_evidence_experiment": True,
                "all_claims_terminal": True,
            },
        }

    def lab_status(self) -> dict[str, Any]:
        return {"lab": self.pilot.lab_status(), "campaign": self._campaign_public()}

    def run_experiment(
        self,
        prefix_reuse: str,
        arrival_pattern: str,
        request_mix: str,
        realization: int,
        policy_ids: list[str],
    ) -> dict[str, Any]:
        with self._lock:
            result = self.pilot.run_experiment(
                prefix_reuse=prefix_reuse,
                arrival_pattern=arrival_pattern,
                request_mix=request_mix,
                realization=realization,
                policy_ids=policy_ids,
            )
            experiment_id = _experiment_id(result)
            self._experiment_order.append(experiment_id)
            if self._evidence_updates:
                self._post_evidence_experiments.add(experiment_id)
            self.audit.append(
                "run_experiment",
                {
                    "experiment_id": experiment_id,
                    "request_digest": result["request_digest"],
                    "after_protected_feedback": self._evidence_updates > 0,
                },
            )
            return {
                "evidence_experiment_id": experiment_id,
                "exploratory_result": result,
                "campaign": self._campaign_public(),
            }

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return self.evidence.list_serving_claim_templates()

    def register_serving_claim(
        self,
        raw_claim: dict[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        with self._lock:
            if len(self._experiment_order) < self.min_initial_experiments:
                return _error(
                    "run at least "
                    f"{self.min_initial_experiments} exploratory experiments "
                    "before freezing a claim"
                )
            if self._registrations:
                cited_followup = (
                    set(evidence_experiment_ids) & self._post_evidence_experiments
                )
                if not cited_followup:
                    return _error(
                        "a later claim or replication must cite an experiment "
                        "run after protected feedback"
                    )
            result = self.evidence.register_serving_claim(
                _clone(raw_claim), list(evidence_experiment_ids)
            )
            public = _public_state(result)
            if public.get("ok") is not True:
                return public
            claim_id = str(public["claim_id"])
            spec = serving_claim_from_dict(raw_claim)
            digest = compile_serving_claim(spec).scientific_digest()
            self._claim_digests[claim_id] = digest
            self._frozen_claims.setdefault(claim_id, _clone(raw_claim))
            self._registrations += 1
            self.audit.append(
                "register_serving_claim",
                {
                    "claim_id": claim_id,
                    "claim_digest": digest,
                    "claim_registration": self._registrations,
                    "evidence_experiment_ids": list(evidence_experiment_ids),
                    "replication_count": public.get("replication_count", 0),
                },
            )
            public["frozen_claim_sha256"] = _digest(self._frozen_claims[claim_id])
            public["campaign"] = self._campaign_public()
            return public

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        del max_observations
        with self._lock:
            if claim_id not in self._claim_digests:
                return _error("claim_id must name a claim frozen in this episode")
            if (
                self._evidence_updates >= self.evidence_block
                and not self._post_evidence_experiments
            ):
                return _error(
                    "initial protected evidence block complete; run a new "
                    "LLMServingSim experiment before requesting more confirmation"
                )
            result = self.evidence.advance_claim(claim_id, max_observations=1)
            public = _public_state(result)
            if public.get("ok") is not True:
                return public
            self._evidence_updates += 1
            event = self.audit.append(
                "advance_claim",
                {
                    "claim_id": claim_id,
                    "state": public.get("state"),
                    "log_e_value": public.get("log_e_value"),
                    "log_threshold": public.get("log_threshold"),
                    "observations": public.get("observations"),
                },
            )
            self._last_evidence_sequence = event["sequence"]
            public["campaign"] = self._campaign_public()
            return public

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        return _public_state(self.evidence.get_claim_state(claim_id))

    def list_claims(self) -> dict[str, Any]:
        result = self.evidence.list_claims()
        if result.get("ok") is not True:
            return _clone(result)
        claims = [_public_state({"ok": True, **item}) for item in result.get("claims", [])]
        return {"ok": True, "claims": claims, "campaign": self._campaign_public()}

    def finish_run(self, report: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._registrations < 2:
                return _error(
                    "freeze a second distinct claim or exact replication before finishing"
                )
            if not self._post_evidence_experiments:
                return _error(
                    "run at least one simulator experiment after protected feedback"
                )
            states = self.list_claims()
            if states.get("ok") is not True:
                return states
            if any(item.get("state") == "active" for item in states["claims"]):
                return _error(
                    "all registered confirmations must be terminal before finishing"
                )
            try:
                validated = _validate_final_report(
                    report,
                    known_claims=self._claim_digests,
                    known_experiments=_known_experiment_ids(self.pilot),
                    condition=self.condition,
                )
                selected = next(
                    item
                    for item in states["claims"]
                    if item["claim_id"] == validated["selected_claim_id"]
                )
                if validated["conclusion"] != selected["state"]:
                    raise ValueError(
                        "final conclusion must equal the selected EvidenceTree state"
                    )
            except (KeyError, StopIteration, TypeError, ValueError) as error:
                return _error(error)
            result = self.evidence.finish_run(validated)
            if result.get("ok") is True:
                self.audit.append("finish_run", {"report": validated})
            return _clone(result)


class NoEvidenceControlFacade:
    """Matched live-lab arm whose evaluator tape stays absent until scoring."""

    condition: CampaignCondition = "no_evidencetree"

    def __init__(
        self,
        pilot: _Pilot,
        *,
        private_root: Path | None = None,
        audit: CampaignAuditLog | None = None,
        evaluator_commitment_sha256: str | None = None,
        max_claims: int = INTERLEAVED_MAX_DISTINCT_CLAIMS,
        min_initial_experiments: int = INTERLEAVED_MIN_INITIAL_EXPERIMENTS,
    ) -> None:
        self.pilot = pilot
        self.private_root = private_root
        self.audit = audit or CampaignAuditLog()
        self.evaluator_commitment_sha256 = evaluator_commitment_sha256
        self.max_claims = max_claims
        self.min_initial_experiments = min_initial_experiments
        self._claims: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    def _campaign_public(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "experiment_count": len(_known_experiment_ids(self.pilot)),
            "frozen_claim_count": len(self._claims),
            "evaluator_tape_status": "not_instantiated",
            "evaluator_commitment_sha256": self.evaluator_commitment_sha256,
        }

    def lab_status(self) -> dict[str, Any]:
        return {"lab": self.pilot.lab_status(), "campaign": self._campaign_public()}

    def run_experiment(
        self,
        prefix_reuse: str,
        arrival_pattern: str,
        request_mix: str,
        realization: int,
        policy_ids: list[str],
    ) -> dict[str, Any]:
        result = self.pilot.run_experiment(
            prefix_reuse=prefix_reuse,
            arrival_pattern=arrival_pattern,
            request_mix=request_mix,
            realization=realization,
            policy_ids=policy_ids,
        )
        experiment_id = _experiment_id(result)
        self.audit.append(
            "run_experiment",
            {"experiment_id": experiment_id, "request_digest": result["request_digest"]},
        )
        return {
            "evidence_experiment_id": experiment_id,
            "exploratory_result": result,
            "campaign": self._campaign_public(),
        }

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return _claim_templates(self.max_claims)

    def register_serving_claim(
        self,
        raw_claim: dict[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        with self._lock:
            known = _known_experiment_ids(self.pilot)
            if len(known) < self.min_initial_experiments:
                return _error(
                    "run at least "
                    f"{self.min_initial_experiments} exploratory experiments "
                    "before freezing a claim"
                )
            if (
                not evidence_experiment_ids
                or len(set(evidence_experiment_ids)) != len(evidence_experiment_ids)
                or any(item not in known for item in evidence_experiment_ids)
            ):
                return _error(
                    "every cited experiment must be a unique completed episode experiment"
                )
            try:
                spec = serving_claim_from_dict(raw_claim)
                scientific_digest = compile_serving_claim(spec).scientific_digest()
                claim_id = f"serving-claim-{scientific_digest[:24]}"
                if claim_id in self._claims:
                    raise ValueError(
                        "control claims must be distinct; exact replications "
                        "require EvidenceTree"
                    )
                if len(self._claims) >= self.max_claims:
                    raise RuntimeError(
                        f"distinct serving-claim cap exhausted ({self.max_claims})"
                    )
                frozen = {
                    "claim_id": claim_id,
                    "claim_digest": scientific_digest,
                    "claim": _clone(raw_claim),
                    "evidence_experiment_ids": list(evidence_experiment_ids),
                    "state": "frozen_unvalidated",
                }
            except (KeyError, RuntimeError, TypeError, ValueError) as error:
                return _error(error)
            self._claims[claim_id] = frozen
            self.audit.append("register_serving_claim", frozen)
            return {
                "ok": True,
                "claim_id": claim_id,
                "claim_type": spec.claim_type,
                "state": "frozen_unvalidated",
                "frozen_claim_sha256": _digest(frozen["claim"]),
                "campaign": self._campaign_public(),
            }

    def list_claims(self) -> dict[str, Any]:
        return {
            "ok": True,
            "claims": [
                {
                    "claim_id": item["claim_id"],
                    "claim_type": item["claim"]["claim_type"],
                    "state": item["state"],
                    "evidence_experiment_ids": list(item["evidence_experiment_ids"]),
                }
                for item in self._claims.values()
            ],
            "campaign": self._campaign_public(),
        }

    def finish_run(self, report: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if not self._claims:
                return _error("freeze at least one typed claim before finishing")
            try:
                validated = _validate_final_report(
                    report,
                    known_claims={
                        key: value["claim_digest"] for key, value in self._claims.items()
                    },
                    known_experiments=_known_experiment_ids(self.pilot),
                    condition=self.condition,
                )
                bundle = {
                    "schema_version": "evidencetree.llmservingsim-control-submission.v1",
                    "condition": self.condition,
                    "evaluator_tape_status": "not_instantiated",
                    "evaluator_commitment_sha256": self.evaluator_commitment_sha256,
                    "claims": list(self._claims.values()),
                    "final_report": validated,
                }
                if self.private_root is not None:
                    _write_once(self.private_root / "control-submission.json", bundle)
            except (OSError, TypeError, ValueError) as error:
                return _error(error)
            self.audit.append(
                "finish_run",
                {
                    "selected_claim_id": validated["selected_claim_id"],
                    "submission_sha256": _digest(bundle),
                    "evaluator_tape_status": "not_instantiated",
                },
            )
            return {
                "ok": True,
                "finished": True,
                "selected_claim_id": validated["selected_claim_id"],
                "submission_sha256": _digest(bundle),
                "evaluator_tape_status": "not_instantiated",
            }


def _confirmation_design(
    confirmation_seed: int,
    *,
    resource_count: int = INTERLEAVED_CONFIRMATION_RESOURCES,
) -> tuple[dict[str, WorkloadSpec], tuple[ConfirmationResourceSpec, ...], str]:
    if (
        isinstance(confirmation_seed, bool)
        or not isinstance(confirmation_seed, int)
        or confirmation_seed < 0
    ):
        raise ValueError("confirmation_seed must be a non-negative integer")
    if (
        isinstance(resource_count, bool)
        or not isinstance(resource_count, int)
        or resource_count < 2
    ):
        raise ValueError("resource_count must be at least two")
    catalog: dict[str, WorkloadSpec] = {}
    resources: list[ConfirmationResourceSpec] = []
    generator_index = 100_000 + 10_000 * confirmation_seed
    grid = canonical_factor_grid()

    def add(
        resource_index: int, purpose: str, position: int, context: WorkloadFactors
    ) -> str:
        nonlocal generator_index
        key = (
            f"interleaved-r{resource_index + 1}-{purpose}-{position:03d}-{generator_index}"
        )
        catalog[key] = WorkloadSpec(key, generator_index, generator_index, context)
        generator_index += 1
        return key

    for resource_index in range(resource_count):
        target = tuple(
            add(resource_index, "target", position, grid[position % len(grid)])
            for position in range(16)
        )
        rounds = tuple(
            FactorialRound(
                {
                    context: add(
                        resource_index, f"round-{round_index + 1}", context_index, context
                    )
                    for context_index, context in enumerate(grid)
                }
            )
            for round_index in range(8)
        )
        resources.append(
            ConfirmationResourceSpec(
                resource_id=f"interleaved-sealed-{resource_index + 1}",
                target_schedule=target,
                factorial_rounds=rounds,
                factor_pair_draws={
                    factor: (0, 1, 2, 3, 0, 1, 2, 3)
                    for factor in ("prefix_reuse", "arrival_pattern", "request_mix")
                },
            )
        )
    commitment = _digest(
        {
            "confirmation_seed": confirmation_seed,
            "catalog": [
                {
                    "workload_key": item.workload_key,
                    "generator_index": item.generator_index,
                    "realization": item.realization,
                    "context": item.context.to_dict(),
                }
                for item in catalog.values()
            ],
            "resources": [item.resource_id for item in resources],
        }
    )
    return catalog, tuple(resources), commitment


def _evaluator_design(confirmation_seed: int) -> tuple[dict[str, Any], str]:
    """Commit a fresh oracle namespace without executing or exposing its tape."""

    if (
        isinstance(confirmation_seed, bool)
        or not isinstance(confirmation_seed, int)
        or confirmation_seed < 0
    ):
        raise ValueError("confirmation_seed must be a non-negative integer")
    grid = canonical_factor_grid()
    generator_index = 10_000_000 + 100_000 * confirmation_seed
    rounds: list[dict[str, Any]] = []
    for round_index in range(EVALUATOR_FACTORIAL_ROUNDS):
        workloads: list[dict[str, Any]] = []
        for context in grid:
            workloads.append(
                {
                    "generator_index": generator_index,
                    "realization": generator_index,
                    "context": context.to_dict(),
                }
            )
            generator_index += 1
        rounds.append({"round_index": round_index, "workloads": workloads})
    design = {
        "schema_version": "evidencetree.llmservingsim-evaluator-design.v1",
        "confirmation_seed": confirmation_seed,
        "public_exploration_namespace": {
            "workload_index_min": 0,
            "workload_index_max": 31,
            "realization_min": 0,
            "realization_max": 3,
        },
        "oracle_namespace": "fresh_generator_indices",
        "factorial_rounds": rounds,
        "instantiated_during_scientist_episode": False,
    }
    return design, _digest(design)


def build_campaign(
    *,
    condition: CampaignCondition,
    run_root: Path,
    runtime: PilotRuntime,
    trace_path: Path,
    max_experiments: int,
    max_policy_evaluations: int,
    confirmation_seed: int = 0,
) -> tuple[InterleavedCampaignFacade | NoEvidenceControlFacade, EvidenceTree | None]:
    pilot = ServingSimPilot(
        run_root=run_root,
        runtime=runtime,
        trace_path=trace_path,
        max_experiments=max_experiments,
        max_policy_evaluations=max_policy_evaluations,
    )
    private_root = run_root / "private"
    audit = CampaignAuditLog(private_root / "campaign-actions.jsonl")
    evaluator_design, evaluator_commitment = _evaluator_design(confirmation_seed)
    _write_once(private_root / "sealed-evaluator-design.json", evaluator_design)
    _write_once(
        private_root / "evaluator-commitment.json",
        {
            "schema_version": "evidencetree.llmservingsim-evaluator-commitment.v1",
            "design_sha256": evaluator_commitment,
            "tape_status": "committed_not_instantiated",
        },
    )
    if not audit.records():
        audit.append(
            "preregister_evaluator",
            {
                "design_sha256": evaluator_commitment,
                "tape_status": "committed_not_instantiated",
            },
        )
    if condition == "no_evidencetree":
        return (
            NoEvidenceControlFacade(
                pilot,
                private_root=private_root,
                audit=audit,
                evaluator_commitment_sha256=evaluator_commitment,
            ),
            None,
        )
    if condition != "evidencetree":
        raise ValueError("condition must be evidencetree or no_evidencetree")

    catalog, resource_specs, design_commitment = _confirmation_design(confirmation_seed)
    executor = PinnedSimulatorExecutor(
        run_root=private_root,
        engine=runtime.engine,
        image=runtime.image,
        source=runtime.source,
        python_deps=runtime.python_deps,
        catalog=catalog,
    )
    cache = FileContentAddressedCache(private_root / "sealed-confirmation-cache")
    providers = [
        SealedConfirmationProvider(
            spec=spec,
            catalog=catalog,
            executor=executor,
            cache=cache,
            state_root=private_root / "sealed-confirmation",
        )
        for spec in resource_specs
    ]
    tree = EvidenceTree.create(
        private_root / "evidence-tree",
        providers=providers,
        run_id=INTERLEAVED_RUN_ID,
        procedure=ELOND(INTERLEAVED_ALPHA),
        compiler_policy=INTERLEAVED_COMPILER_POLICY,
        metadata={
            "benchmark": "llmservingsim_interleaved_campaign",
            "condition": condition,
            "confirmation_boundary": "fresh_provider_owned_simulator_workloads",
            "confirmation_design_sha256": design_commitment,
            "confirmation_seed": confirmation_seed,
            "interleaving_evidence_block": INTERLEAVED_EVIDENCE_BLOCK,
            "evaluator_design_sha256": evaluator_commitment,
        },
    )
    evidence = ExperimentBoundPilotEvidence(
        pilot,
        ServingEvidenceTreeFacade(
            tree,
            max_claims=INTERLEAVED_MAX_DISTINCT_CLAIMS,
        ),
    )
    return (
        InterleavedCampaignFacade(
            pilot,
            evidence,
            audit=audit,
            evaluator_commitment_sha256=evaluator_commitment,
        ),
        tree,
    )


def build_mcp_server(
    facade: InterleavedCampaignFacade | NoEvidenceControlFacade,
) -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover
        raise RuntimeError(
            "the MCP extra is required; run with `uv run --extra mcp`"
        ) from error
    server = FastMCP(
        f"llmservingsim_scientist_{facade.condition}",
        instructions=(
            "Use the live LLMServingSim tools for adaptive experiments and inspect "
            "native artifacts. Freeze only typed, experiment-bound claims. In the "
            "EvidenceTree condition, protected updates expose cumulative log E and "
            "status only. The first two-update block must be followed by another "
            "simulator experiment. In the control condition, no evaluator tape is "
            "instantiated during the episode."
        ),
        log_level="WARNING",
    )
    read_only = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    mutation = ToolAnnotations(
        readOnlyHint=False, destructiveHint=True, openWorldHint=False
    )
    tools: list[tuple[Any, str, Any]] = [
        (facade.lab_status, "Get live lab and campaign status", read_only),
        (facade.run_experiment, "Run one matched LLMServingSim experiment", mutation),
        (facade.list_serving_claim_templates, "List typed serving claims", read_only),
        (facade.register_serving_claim, "Freeze an experiment-bound claim", mutation),
    ]
    if isinstance(facade, InterleavedCampaignFacade):
        tools.extend(
            [
                (
                    facade.advance_claim,
                    "Advance one sealed confirmation observation",
                    mutation,
                ),
                (
                    facade.get_claim_state,
                    "Get cumulative log E and claim status",
                    read_only,
                ),
            ]
        )
    tools.extend(
        [
            (facade.list_claims, "List frozen aggregate claim states", read_only),
            (facade.finish_run, "Freeze the structured final report", mutation),
        ]
    )
    for function, title, tool_annotations in tools:
        server.tool(
            title=title,
            annotations=tool_annotations,
            structured_output=True,
        )(function)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve an interleaved or matched-control campaign"
    )
    parser.add_argument(
        "--condition", choices=("evidencetree", "no_evidencetree"), required=True
    )
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument(
        "--engine", choices=("singularity", "apptainer"), default="singularity"
    )
    parser.add_argument("--max-experiments", required=True, type=int)
    parser.add_argument("--max-policy-evaluations", required=True, type=int)
    parser.add_argument("--confirmation-seed", default=0, type=int)
    arguments = parser.parse_args(argv)
    runtime = PilotRuntime.staged(arguments.runtime_root, engine=arguments.engine)
    facade, tree = build_campaign(
        condition=arguments.condition,
        run_root=arguments.run_root,
        runtime=runtime,
        trace_path=arguments.trace,
        max_experiments=arguments.max_experiments,
        max_policy_evaluations=arguments.max_policy_evaluations,
        confirmation_seed=arguments.confirmation_seed,
    )
    try:
        build_mcp_server(facade).run(transport="stdio")
    finally:
        if tree is not None:
            tree.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CampaignAuditLog",
    "CampaignCondition",
    "EVALUATOR_FACTORIAL_ROUNDS",
    "INTERLEAVED_ALPHA",
    "INTERLEAVED_CONFIRMATION_RESOURCES",
    "INTERLEAVED_EVIDENCE_BLOCK",
    "INTERLEAVED_MAX_DISTINCT_CLAIMS",
    "INTERLEAVED_MIN_INITIAL_EXPERIMENTS",
    "INTERLEAVED_RUN_ID",
    "InterleavedCampaignFacade",
    "NoEvidenceControlFacade",
    "build_campaign",
    "build_mcp_server",
]
