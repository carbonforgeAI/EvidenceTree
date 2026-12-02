"""Schema-v5 reconstruction and strict verification."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evidence_tree.compiler import compile_verification
from evidence_tree.events import EVENT_TYPES, SCHEMA_VERSION, Event, read_events
from evidence_tree.ir import CompiledVerification, CompileRequest, CompilerPolicy
from evidence_tree.models import VerificationState
from evidence_tree.procedures import procedure_from_dict
from evidence_tree.provider import ConfirmationPlan, ResourceBinding
from evidence_tree.stats import instantiate_eprocess

_PACKAGE_NAME = "evidence-tree"
_PACKAGE_VERSION = "0.5.0"
_WRITER_CONTRACT = "single_logical_writer"
_PROVIDER_CONTRACT = "one_shot_resource_v1"


@dataclass
class VerificationView:
    verification_id: str
    plan: dict[str, Any]
    compiled: dict[str, Any]
    claim_digest: str
    state: str = VerificationState.PREPARED.value
    claim_index: int | None = None
    completed_supports: int | None = None
    allocated_alpha: float | None = None
    log_threshold: float | None = None
    claim_log_e_baseline: float | None = None
    log_e_value: float = 0.0
    observations: list[dict[str, Any]] = field(default_factory=list)
    binding: dict[str, Any] = field(default_factory=dict)
    prepared_sequence: int | None = None
    activated_sequence: int | None = None
    closed_sequence: int | None = None
    close_reason: str | None = None


@dataclass
class ClaimView:
    claim_digest: str
    claim_index: int
    completed_supports: int
    allocated_alpha: float
    log_threshold: float
    closed_log_e: float = 0.0
    supported: bool = False
    active_verification_id: str | None = None
    verification_ids: list[str] = field(default_factory=list)
    registered_sequence: int | None = None


@dataclass
class RunSnapshot:
    run_dir: Path
    manifest: dict[str, Any]
    events: list[Event]
    verifications: dict[str, VerificationView]
    claims: dict[str, ClaimView]
    finished: bool
    summary: dict[str, Any]

    @property
    def active_verification_ids(self) -> tuple[str, ...]:
        return tuple(
            item.verification_id
            for item in self.verifications.values()
            if item.state == VerificationState.ACTIVE.value
        )


def _exact_object(value: object, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = sorted(fields - set(value))
    unknown = sorted(set(value) - fields)
    if missing or unknown:
        raise ValueError(f"{name} mismatch; missing={missing}, unknown={unknown}")
    return value


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path} must be a nonempty string")
    return value


def _finite_number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{path} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{path} must be a finite number")
    return result


def _positive_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path} must be a positive integer")
    return value


def _nonnegative_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{path} must be a nonnegative integer")
    return value


def _parse_manifest(raw: object) -> dict[str, Any]:
    manifest = _exact_object(
        raw,
        {
            "schema_version",
            "package",
            "package_version",
            "run_id",
            "created_utc",
            "procedure",
            "compiler_policy",
            "metadata",
            "writer_contract",
            "provider_contract",
        },
        "manifest",
    )
    schema_version = manifest["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
    ):
        raise ValueError("unsupported manifest schema_version")
    if manifest["package"] != _PACKAGE_NAME:
        raise ValueError(f"manifest.package must be {_PACKAGE_NAME!r}")
    if manifest["package_version"] != _PACKAGE_VERSION:
        raise ValueError(
            f"manifest.package_version must be {_PACKAGE_VERSION!r} for schema v5"
        )
    _text(manifest["run_id"], "manifest.run_id")
    _text(manifest["created_utc"], "manifest.created_utc")
    for object_field in ("procedure", "compiler_policy", "metadata"):
        if not isinstance(manifest[object_field], dict):
            raise ValueError(f"manifest.{object_field} must be a JSON object")
    if manifest["writer_contract"] != _WRITER_CONTRACT:
        raise ValueError(f"manifest.writer_contract must be {_WRITER_CONTRACT!r}")
    if manifest["provider_contract"] != _PROVIDER_CONTRACT:
        raise ValueError(f"manifest.provider_contract must be {_PROVIDER_CONTRACT!r}")
    return manifest


def load_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing manifest: {path}")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("manifest must contain an object")
    return loaded


def _read_trace(run_dir: Path) -> tuple[dict[str, Any], list[Event]]:
    manifest = _parse_manifest(load_manifest(run_dir))
    events = read_events(run_dir, strict=True)
    if any(event.schema_version != SCHEMA_VERSION for event in events):
        raise ValueError("unsupported event schema_version")
    return manifest, events


def _exact_payload(payload: dict[str, Any], fields: set[str], event_type: str) -> None:
    _exact_object(payload, fields, f"{event_type} payload")


def _replay(run_dir: Path) -> tuple[RunSnapshot, dict[str, Any]]:
    run_dir = Path(run_dir).resolve()
    manifest, events = _read_trace(run_dir)
    run_id = _text(manifest["run_id"], "manifest.run_id")
    procedure = procedure_from_dict(manifest["procedure"])
    compiler_policy = CompilerPolicy.from_dict(manifest["compiler_policy"])

    seen_events: set[str] = set()
    resources: set[str] = set()
    verifications: dict[str, dict[str, Any]] = {}
    claims: dict[str, ClaimView] = {}
    active: set[str] = set()
    supports = 0
    observation_count = 0
    run_started = False
    run_finished = False
    summary: dict[str, Any] = {}

    for expected, event in enumerate(events, start=1):
        if run_finished:
            raise ValueError("events cannot follow run_finished")
        if event.schema_version != SCHEMA_VERSION or event.run_id != run_id:
            raise ValueError(f"event {event.sequence} has incompatible identity or schema")
        if event.sequence != expected:
            raise ValueError(f"expected sequence {expected}, got {event.sequence}")
        if event.event_id in seen_events:
            raise ValueError(f"duplicate event_id: {event.event_id}")
        if event.type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {event.type}")
        seen_events.add(event.event_id)
        payload = event.payload

        if event.type == "run_started":
            _exact_payload(
                payload, {"procedure", "compiler_policy", "metadata"}, event.type
            )
            if run_started or event.sequence != 1:
                raise ValueError("run_started must be the unique first event")
            if payload["procedure"] != manifest["procedure"]:
                raise ValueError("run_started procedure differs from the manifest")
            if payload["compiler_policy"] != manifest["compiler_policy"]:
                raise ValueError("run_started compiler policy differs from the manifest")
            if payload["metadata"] != manifest.get("metadata", {}):
                raise ValueError("run_started metadata differs from the manifest")
            run_started = True
            continue
        if not run_started:
            raise ValueError("run_started must precede all other events")

        if event.type == "verification_prepared":
            _exact_payload(
                payload,
                {"verification_id", "plan", "plan_digest", "compiled", "binding"},
                event.type,
            )
            verification_id = _text(
                payload["verification_id"], "verification_prepared.verification_id"
            )
            if not verification_id or verification_id in verifications:
                raise ValueError(f"duplicate or empty verification: {verification_id!r}")
            plan = ConfirmationPlan.from_dict(payload["plan"])
            if _text(payload["plan_digest"], "verification_prepared.plan_digest") != (
                plan.digest()
            ):
                raise ValueError(f"confirmation plan digest mismatch for {verification_id}")
            compiled = CompiledVerification.from_dict(payload["compiled"])
            binding = ResourceBinding.from_dict(payload["binding"])
            if binding != ResourceBinding(
                run_id=run_id,
                verification_id=verification_id,
                provider_id=plan.provider_id,
                resource_id=plan.resource_id,
                plan_digest=plan.digest(),
                compilation_digest=compiled.compilation_digest,
            ):
                raise ValueError(f"resource binding mismatch for {verification_id}")
            source = dict(compiled.source_digests)
            if source["measurement_contract"] != plan.measurement_contract.digest():
                raise ValueError("compiled measurement-contract source digest mismatch")
            if source["protocol"] != plan.protocol.digest():
                raise ValueError("compiled protocol source digest mismatch")
            expected = compile_verification(
                CompileRequest(
                    claim=compiled.claim,
                    measurement_contract=plan.measurement_contract,
                    protocol=plan.protocol,
                ),
                policy=compiler_policy,
            ).artifact
            if expected is None or expected != compiled:
                raise ValueError(f"compiled verification mismatch for {verification_id}")
            if plan.resource_id in resources:
                raise ValueError(f"confirmation resource reused: {plan.resource_id}")
            claim_digest = compiled.claim.scientific_digest()
            existing_claim = claims.get(claim_digest)
            if existing_claim is not None and existing_claim.supported:
                raise ValueError(
                    f"verification prepared for supported claim {claim_digest}"
                )
            view = VerificationView(
                verification_id=verification_id,
                plan=dict(payload["plan"]),
                compiled=dict(payload["compiled"]),
                claim_digest=claim_digest,
                binding=dict(payload["binding"]),
                prepared_sequence=event.sequence,
            )
            verifications[verification_id] = {
                "plan": plan,
                "compiled": compiled,
                "binding": binding,
                "claim_digest": claim_digest,
                "process": instantiate_eprocess(compiled.eprocess),
                "state": VerificationState.PREPARED,
                "threshold": None,
                "baseline": None,
                "observations_by_position": {},
                "observation_ids": set(),
                "view": view,
            }
            resources.add(plan.resource_id)
        elif event.type == "verification_activated":
            _exact_payload(
                payload,
                {
                    "verification_id",
                    "claim_digest",
                    "claim_index",
                    "completed_supports",
                    "allocated_alpha",
                    "log_threshold",
                    "claim_log_e_baseline",
                    "resource_binding_digest",
                },
                event.type,
            )
            verification_id = _text(
                payload["verification_id"], "verification_activated.verification_id"
            )
            item = verifications.get(verification_id)
            if item is None or item["state"] is not VerificationState.PREPARED:
                raise ValueError(f"invalid activation for {verification_id}")
            claim_digest = _text(
                payload["claim_digest"], "verification_activated.claim_digest"
            )
            if claim_digest != item["claim_digest"]:
                raise ValueError(f"activation claim digest mismatch for {verification_id}")
            claim_index = _positive_int(
                payload["claim_index"], "verification_activated.claim_index"
            )
            completed_supports = _nonnegative_int(
                payload["completed_supports"],
                "verification_activated.completed_supports",
            )
            claim = claims.get(claim_digest)
            if claim is None:
                if claim_index != len(claims) + 1:
                    raise ValueError("claim indices must follow registration order")
                if completed_supports != supports:
                    raise ValueError(
                        "claim registration must count only completed supported "
                        f"claims for {verification_id}"
                    )
                expected_baseline = 0.0
            else:
                if claim.supported:
                    raise ValueError(
                        f"activation for supported claim {claim_digest}"
                    )
                if claim.active_verification_id is not None:
                    raise ValueError(
                        f"claim {claim_digest} already has an active verification"
                    )
                if claim_index != claim.claim_index:
                    raise ValueError(
                        f"replication claim index mismatch for {verification_id}"
                    )
                if completed_supports != claim.completed_supports:
                    raise ValueError(
                        "replication must reuse the frozen support count for "
                        f"{verification_id}"
                    )
                expected_baseline = claim.closed_log_e
            expected_alpha = procedure.allocation(claim_index, completed_supports)
            if not math.isfinite(expected_alpha) or not 0 < expected_alpha < 1:
                raise ValueError("procedure allocated an invalid local alpha")
            allocated_alpha = _finite_number(
                payload["allocated_alpha"], "verification_activated.allocated_alpha"
            )
            if not math.isclose(allocated_alpha, expected_alpha, rel_tol=1e-12):
                raise ValueError(f"incorrect alpha allocation for {verification_id}")
            expected_threshold = -math.log(expected_alpha)
            log_threshold = _finite_number(
                payload["log_threshold"], "verification_activated.log_threshold"
            )
            if not math.isclose(log_threshold, expected_threshold, rel_tol=1e-12):
                raise ValueError(f"incorrect evidence threshold for {verification_id}")
            recorded_baseline = _finite_number(
                payload["claim_log_e_baseline"],
                "verification_activated.claim_log_e_baseline",
            )
            if not math.isclose(
                recorded_baseline, expected_baseline, rel_tol=1e-10, abs_tol=1e-12
            ):
                raise ValueError(
                    f"claim evidence baseline mismatch for {verification_id}"
                )
            binding: ResourceBinding = item["binding"]
            binding_digest = _text(
                payload["resource_binding_digest"],
                "verification_activated.resource_binding_digest",
            )
            if binding_digest != binding.digest():
                raise ValueError(f"activation binding mismatch for {verification_id}")
            if claim is None:
                claim = ClaimView(
                    claim_digest=claim_digest,
                    claim_index=claim_index,
                    completed_supports=completed_supports,
                    allocated_alpha=expected_alpha,
                    log_threshold=expected_threshold,
                    registered_sequence=event.sequence,
                )
                claims[claim_digest] = claim
            claim.active_verification_id = verification_id
            claim.verification_ids.append(verification_id)
            item["state"] = VerificationState.ACTIVE
            item["threshold"] = expected_threshold
            item["baseline"] = expected_baseline
            view = item["view"]
            view.state = VerificationState.ACTIVE.value
            view.claim_index = claim_index
            view.completed_supports = completed_supports
            view.allocated_alpha = expected_alpha
            view.log_threshold = expected_threshold
            view.claim_log_e_baseline = expected_baseline
            view.activated_sequence = event.sequence
            active.add(verification_id)
        elif event.type == "observation_recorded":
            _exact_payload(
                payload,
                {
                    "verification_id",
                    "provider_id",
                    "resource_id",
                    "position",
                    "observation_id",
                    "value",
                    "log_e_value",
                    "terminal",
                },
                event.type,
            )
            verification_id = _text(
                payload["verification_id"], "observation_recorded.verification_id"
            )
            if verification_id not in active:
                raise ValueError(f"observation for inactive verification {verification_id}")
            item = verifications[verification_id]
            plan = item["plan"]
            provider_id = _text(payload["provider_id"], "observation_recorded.provider_id")
            resource_id = _text(payload["resource_id"], "observation_recorded.resource_id")
            if provider_id != plan.provider_id:
                raise ValueError("observation provider identity mismatch")
            if resource_id != plan.resource_id:
                raise ValueError("observation resource identity mismatch")
            observation_id = _text(
                payload["observation_id"], "observation_recorded.observation_id"
            )
            if not observation_id or observation_id in item["observation_ids"]:
                raise ValueError(f"duplicate or empty observation ID: {observation_id!r}")
            item["observation_ids"].add(observation_id)
            position = _positive_int(payload["position"], "observation_recorded.position")
            if position != len(item["observations_by_position"]) + 1:
                raise ValueError(f"invalid observation position for {verification_id}")
            item["observations_by_position"][position] = observation_id
            raw_value = payload["value"]
            compiled = item["compiled"]
            if compiled.verification.observation.kind == "bernoulli" and (
                isinstance(raw_value, bool)
                or not isinstance(raw_value, (int, float))
                or raw_value not in (0, 1)
            ):
                raise ValueError(f"non-Bernoulli observation for {verification_id}")
            value = _finite_number(raw_value, "observation_recorded.value")
            if not (compiled.eprocess.lower <= value <= compiled.eprocess.upper):
                raise ValueError(f"observation outside bounds for {verification_id}")
            process = item["process"]
            recomputed = process.update(value)
            recorded_log_e = _finite_number(
                payload["log_e_value"], "observation_recorded.log_e_value"
            )
            if not math.isclose(
                recomputed,
                recorded_log_e,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise ValueError(f"e-process replay mismatch for {verification_id}")
            observation_count += 1
            crossed = float(item["baseline"]) + recomputed >= float(item["threshold"])
            exhausted = process.observations >= compiled.verification.maximum_observations
            terminal = payload["terminal"]
            if crossed:
                expected_terminal = {
                    "state": VerificationState.SUPPORTED.value,
                    "reason": "evidence_threshold_crossed",
                }
            elif exhausted:
                expected_terminal = {
                    "state": VerificationState.INCONCLUSIVE.value,
                    "reason": "sample_cap_reached",
                }
            else:
                expected_terminal = None
            if terminal != expected_terminal:
                raise ValueError(f"incorrect observation terminal for {verification_id}")
            if terminal is not None:
                state = VerificationState(
                    _text(terminal["state"], "observation_recorded.terminal.state")
                )
                reason = _text(terminal["reason"], "observation_recorded.terminal.reason")
                item["state"] = state
                active.discard(verification_id)
                claim = claims[item["claim_digest"]]
                claim.active_verification_id = None
                claim.closed_log_e += recomputed
                if state is VerificationState.SUPPORTED:
                    claim.supported = True
                    supports += 1
            view = item["view"]
            view.log_e_value = recomputed
            view.observations.append({**payload, "sequence": event.sequence})
            if terminal is not None:
                view.state = state.value
                view.close_reason = reason
                view.closed_sequence = event.sequence
        elif event.type == "verification_closed":
            _exact_payload(
                payload,
                {"verification_id", "state", "reason", "log_e_value"},
                event.type,
            )
            verification_id = _text(
                payload["verification_id"], "verification_closed.verification_id"
            )
            item = verifications.get(verification_id)
            if item is None:
                raise ValueError(f"unknown closed verification {verification_id}")
            state = VerificationState(_text(payload["state"], "verification_closed.state"))
            reason = _text(payload["reason"], "verification_closed.reason")
            process = item["process"]
            recorded_log_e = _finite_number(
                payload["log_e_value"], "verification_closed.log_e_value"
            )
            if not math.isclose(
                recorded_log_e,
                process.log_e_value,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise ValueError(f"closed e-value mismatch for {verification_id}")
            if state is VerificationState.CANCELLED:
                if (
                    item["state"] is not VerificationState.PREPARED
                    or reason != "cancellation"
                ):
                    raise ValueError("only prepared verifications may be cancelled")
            else:
                if (
                    verification_id not in active
                    or state is not VerificationState.INCONCLUSIVE
                    or reason != "provider_exhausted"
                ):
                    raise ValueError(f"invalid closure for {verification_id}")
                crossed = float(item["baseline"]) + process.log_e_value >= float(
                    item["threshold"]
                )
                exhausted = process.observations >= (
                    item["compiled"].verification.maximum_observations
                )
                if crossed:
                    raise ValueError("inconclusive verification crossed its threshold")
                if exhausted:
                    raise ValueError("sample-cap closure belongs on its observation")
                active.discard(verification_id)
                claim = claims[item["claim_digest"]]
                claim.active_verification_id = None
                claim.closed_log_e += process.log_e_value
            item["state"] = state
            view = item["view"]
            view.state = state.value
            view.log_e_value = process.log_e_value
            view.close_reason = reason
            view.closed_sequence = event.sequence
        elif event.type == "run_finished":
            _exact_payload(payload, {"summary"}, event.type)
            unfinished = [
                verification_id
                for verification_id, item in verifications.items()
                if item["state"]
                in {
                    VerificationState.PREPARED,
                    VerificationState.ACTIVE,
                }
            ]
            if unfinished:
                raise ValueError(f"run finished with open verifications: {unfinished}")
            run_finished = True
            if not isinstance(payload["summary"], dict):
                raise ValueError("run_finished.summary must be a JSON object")
            summary = dict(payload["summary"])

    if not run_started:
        raise ValueError("run has no run_started event")
    result = {
        "run_id": run_id,
        "events": len(events),
        "verifications": len(verifications),
        "claims": len(claims),
        "observations": observation_count,
        "supports": supports,
        "finished": run_finished,
        "verified": True,
    }
    snapshot = RunSnapshot(
        run_dir=run_dir,
        manifest=manifest,
        events=events,
        verifications={key: item["view"] for key, item in verifications.items()},
        claims=claims,
        finished=run_finished,
        summary=summary,
    )
    return snapshot, result


def load_snapshot(run_dir: Path) -> RunSnapshot:
    """Strictly verify and reconstruct one schema-v5 run."""

    return _replay(run_dir)[0]


def verify_run(run_dir: Path) -> dict[str, Any]:
    """Strictly replay a run and return its audit summary."""

    return _replay(run_dir)[1]
