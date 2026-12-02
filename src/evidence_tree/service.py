"""The stateful, resource-gated EvidenceTree service.

An investigator may request and activate a verification, but cannot submit its
outcomes. EvidenceTree obtains every confirmatory observation from the
provider bound before activation and records the resulting statistical state in
an append-only ledger.

The multiplicity unit is the claim, not the verification.  A claim enters the
online-testing family once, at its first activation, freezing its index and
local alpha from the completed discoveries visible at that moment
(async-e-LOND; Xu and Ramdas, AISTATS 2024).  Later verifications of the same
unsupported claim on fresh one-shot resources extend the same claim-level
e-process multiplicatively.  Verifications of distinct claims may be active
concurrently; each claim runs at most one verification at a time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import Any

from evidence_tree.compiler import compile_verification
from evidence_tree.events import (
    SCHEMA_VERSION,
    EventWriter,
    RunLease,
    make_run_id,
    recover_incomplete_tail,
    utc_now,
    write_json_atomic,
)
from evidence_tree.ir import (
    Claim,
    CompiledVerification,
    CompilerDiagnostic,
    CompileRequest,
    CompilerPolicy,
    canonical_digest,
)
from evidence_tree.models import VerificationState, _copy_json
from evidence_tree.procedures import (
    ELOND,
    AlphaSpendingFWER,
    Procedure,
    procedure_from_dict,
)
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ConfirmationProvider,
    ResourceBinding,
)
from evidence_tree.replay import load_snapshot
from evidence_tree.stats import EProcess, instantiate_eprocess


@dataclass(frozen=True)
class VerificationRequestResult:
    verification_id: str | None
    diagnostics: tuple[CompilerDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return self.verification_id is not None and not any(
            item.severity == "error" for item in self.diagnostics
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verification_id": self.verification_id,
            "diagnostics": [item.to_dict() for item in self.diagnostics],
        }


@dataclass(frozen=True)
class VerificationStatus:
    verification_id: str
    state: VerificationState
    provider_id: str
    resource_id: str
    declared_access_mode: str
    claim_digest: str
    claim_index: int | None
    allocated_alpha: float | None
    log_threshold: float | None
    claim_log_e_baseline: float | None
    observations: int
    log_e_value: float
    close_reason: str | None

    @property
    def e_value(self) -> float:
        try:
            return math.exp(self.log_e_value)
        except OverflowError:
            return math.inf

    def to_dict(self) -> dict[str, Any]:
        return {
            "verification_id": self.verification_id,
            "state": self.state.value,
            "provider_id": self.provider_id,
            "resource_id": self.resource_id,
            "declared_access_mode": self.declared_access_mode,
            "claim_digest": self.claim_digest,
            "claim_index": self.claim_index,
            "allocated_alpha": self.allocated_alpha,
            "log_threshold": self.log_threshold,
            "claim_log_e_baseline": self.claim_log_e_baseline,
            "observations": self.observations,
            "log_e_value": self.log_e_value,
            "e_value": self.e_value,
            "close_reason": self.close_reason,
        }


@dataclass(frozen=True)
class ClaimStatus:
    """One claim-level entry of the online-testing family."""

    claim_digest: str
    claim_index: int
    completed_supports: int
    allocated_alpha: float
    log_threshold: float
    log_e_value: float
    supported: bool
    active_verification_id: str | None
    verification_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_digest": self.claim_digest,
            "claim_index": self.claim_index,
            "completed_supports": self.completed_supports,
            "allocated_alpha": self.allocated_alpha,
            "log_threshold": self.log_threshold,
            "log_e_value": self.log_e_value,
            "supported": self.supported,
            "active_verification_id": self.active_verification_id,
            "verification_ids": list(self.verification_ids),
        }


@dataclass
class _ClaimRecord:
    claim_digest: str
    claim_index: int
    completed_supports: int
    allocated_alpha: float
    log_threshold: float
    closed_log_e: float = 0.0
    supported: bool = False
    active_verification_id: str | None = None
    verification_ids: list[str] = field(default_factory=list)


@dataclass
class _Verification:
    verification_id: str
    plan: ConfirmationPlan
    compiled: CompiledVerification
    process: EProcess
    binding: ResourceBinding
    claim_digest: str
    state: VerificationState = VerificationState.PREPARED
    claim_index: int | None = None
    allocated_alpha: float | None = None
    log_threshold: float | None = None
    claim_log_e_baseline: float | None = None
    close_reason: str | None = None
    observations_by_position: dict[int, tuple[str, float]] | None = None

    def __post_init__(self) -> None:
        if self.observations_by_position is None:
            self.observations_by_position = {}


def _providers(
    providers: tuple[ConfirmationProvider, ...] | list[ConfirmationProvider],
) -> dict[str, ConfirmationProvider]:
    result: dict[str, ConfirmationProvider] = {}
    for provider in providers:
        provider_id = getattr(provider, "provider_id", None)
        resource_id = getattr(provider, "resource_id", None)
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise ValueError("provider_id must be a nonempty string")
        if not isinstance(resource_id, str) or not resource_id.strip():
            raise ValueError("resource_id must be a nonempty string")
        if any(
            not callable(getattr(provider, method, None))
            for method in ("prepare", "reserve", "stream")
        ):
            raise ValueError(f"provider {provider_id!r} has an incomplete interface")
        if resource_id in result:
            raise ValueError(f"duplicate confirmation resource: {resource_id}")
        result[resource_id] = provider
    return result


def _service_diagnostic(code: str, path: str, message: str) -> CompilerDiagnostic:
    return CompilerDiagnostic(
        severity="error", code=code, path=path, message=message, hints=()
    )


def _serialized(method: Any) -> Any:
    """Serialize one service object's state transitions and reads."""

    @wraps(method)
    def wrapper(self: EvidenceTree, *args: Any, **kwargs: Any) -> Any:
        with self._operation_lock:
            return method(self, *args, **kwargs)

    return wrapper


class EvidenceTree:
    """One authoritative verification ledger with trusted provider bindings."""

    def __init__(self) -> None:
        raise RuntimeError("use EvidenceTree.create() or EvidenceTree.resume()")

    @classmethod
    def create(
        cls,
        logdir: str | Path,
        *,
        providers: tuple[ConfirmationProvider, ...] | list[ConfirmationProvider],
        run_id: str | None = None,
        procedure: Procedure = AlphaSpendingFWER(),  # noqa: B008
        compiler_policy: CompilerPolicy = CompilerPolicy(),  # noqa: B008
        metadata: dict[str, Any] | None = None,
    ) -> EvidenceTree:
        if not isinstance(compiler_policy, CompilerPolicy):
            raise TypeError("compiler_policy must be CompilerPolicy")
        if not isinstance(procedure, (AlphaSpendingFWER, ELOND)):
            raise TypeError("procedure must be AlphaSpendingFWER or ELOND")
        self = cls.__new__(cls)
        self.run_id = make_run_id() if run_id is None else run_id
        if (
            not isinstance(self.run_id, str)
            or not self.run_id.strip()
            or Path(self.run_id).name != self.run_id
            or self.run_id in {".", ".."}
        ):
            raise ValueError("run_id must be one nonempty path component")
        self.logdir = Path(logdir).expanduser().resolve()
        self.run_dir = self.logdir / self.run_id
        if self.run_dir.exists():
            raise FileExistsError(f"run already exists: {self.run_dir}")
        self._providers = _providers(providers)
        self._procedure = procedure
        self._compiler_policy = compiler_policy
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a JSON object")
        self.metadata = _copy_json(metadata or {}, "run.metadata")
        self._verifications: dict[str, _Verification] = {}
        self._bound_resources: set[str] = set()
        self._claims: dict[str, _ClaimRecord] = {}
        self._supports = 0
        self.finished = False
        self._closed = False
        self._operation_lock = RLock()
        self.run_dir.mkdir(parents=True)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "package": "evidence-tree",
            "package_version": "0.5.0",
            "run_id": self.run_id,
            "created_utc": utc_now(),
            "procedure": self._procedure.to_dict(),
            "compiler_policy": self._compiler_policy.to_dict(),
            "metadata": self.metadata,
            "writer_contract": "single_logical_writer",
            "provider_contract": "one_shot_resource_v1",
        }
        write_json_atomic(self.run_dir / "manifest.json", manifest)
        self._writer = EventWriter(self.run_dir, self.run_id)
        self._writer.append(
            "run_started",
            {
                "procedure": self._procedure.to_dict(),
                "compiler_policy": self._compiler_policy.to_dict(),
                "metadata": self.metadata,
            },
        )
        return self

    @classmethod
    def resume(
        cls,
        run_dir: str | Path,
        *,
        providers: tuple[ConfirmationProvider, ...] | list[ConfirmationProvider],
    ) -> EvidenceTree:
        run_dir = Path(run_dir).expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"missing run directory: {run_dir}")
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing manifest: {manifest_path}")
        lease = RunLease(run_dir, create=False)
        try:
            recover_incomplete_tail(run_dir, lease=lease)
            snapshot = load_snapshot(run_dir)
            if snapshot.finished:
                raise ValueError("finished runs cannot be resumed")
            self = cls.__new__(cls)
            self.run_id = str(snapshot.manifest["run_id"])
            self.run_dir = run_dir
            self.logdir = run_dir.parent
            self._providers = _providers(providers)
            self._procedure = procedure_from_dict(dict(snapshot.manifest["procedure"]))
            self._compiler_policy = CompilerPolicy.from_dict(
                snapshot.manifest["compiler_policy"]
            )
            self.metadata = _copy_json(
                dict(snapshot.manifest.get("metadata", {})), "run.metadata"
            )
            self._verifications = {}
            self._bound_resources = set()
            for verification_id, view in snapshot.verifications.items():
                plan = ConfirmationPlan.from_dict(view.plan)
                compiled = CompiledVerification.from_dict(view.compiled)
                process = instantiate_eprocess(compiled.eprocess)
                observations_by_position: dict[int, tuple[str, float]] = {}
                for observation in view.observations:
                    value = float(observation["value"])
                    process.update(value)
                    observations_by_position[int(observation["position"])] = (
                        str(observation["observation_id"]),
                        value,
                    )
                binding = ResourceBinding.from_dict(view.binding)
                item = _Verification(
                    verification_id=verification_id,
                    plan=plan,
                    compiled=compiled,
                    process=process,
                    binding=binding,
                    claim_digest=compiled.claim.scientific_digest(),
                    state=VerificationState(view.state),
                    claim_index=view.claim_index,
                    allocated_alpha=view.allocated_alpha,
                    log_threshold=view.log_threshold,
                    claim_log_e_baseline=view.claim_log_e_baseline,
                    close_reason=view.close_reason,
                    observations_by_position=observations_by_position,
                )
                self._verifications[verification_id] = item
                self._bound_resources.add(plan.resource_id)
                if item.state in {
                    VerificationState.PREPARED,
                    VerificationState.ACTIVE,
                }:
                    self._provider_for(item)
            self._claims = {
                digest: _ClaimRecord(
                    claim_digest=digest,
                    claim_index=view.claim_index,
                    completed_supports=view.completed_supports,
                    allocated_alpha=view.allocated_alpha,
                    log_threshold=view.log_threshold,
                    closed_log_e=view.closed_log_e,
                    supported=view.supported,
                    active_verification_id=view.active_verification_id,
                    verification_ids=list(view.verification_ids),
                )
                for digest, view in snapshot.claims.items()
            }
            self._supports = sum(
                record.supported for record in self._claims.values()
            )
            self.finished = False
            self._closed = False
            self._operation_lock = RLock()
            self._writer = EventWriter(
                self.run_dir,
                self.run_id,
                len(snapshot.events) + 1,
                lease=lease,
            )
            return self
        except BaseException:
            lease.close()
            raise

    @_serialized
    def request_verification(
        self,
        claim: Claim,
        *,
        resource_id: str,
        verification_id: str | None = None,
    ) -> VerificationRequestResult:
        """Compile and prepare a claim against one bound provider resource."""

        self._ensure_open()
        if not isinstance(claim, Claim):
            raise TypeError("claim must be Claim")
        claim = Claim.from_dict(claim.to_dict())
        if not isinstance(resource_id, str) or not resource_id.strip():
            raise ValueError("resource_id must be a nonempty string")
        if verification_id is not None and (
            not isinstance(verification_id, str) or not verification_id.strip()
        ):
            raise ValueError("verification_id must be a nonempty string")
        resolved_id = verification_id or (
            "v-"
            + canonical_digest(
                {
                    "run_id": self.run_id,
                    "resource_id": resource_id,
                    "claim": claim.digest(),
                }
            )[:24]
        )
        claim_digest = claim.scientific_digest()
        family = self._claims.get(claim_digest)
        if family is not None and family.supported:
            return VerificationRequestResult(
                None,
                (
                    _service_diagnostic(
                        "claim_already_supported",
                        "$.claim",
                        (
                            "this claim is already a supported discovery; "
                            "register a distinct claim instead of re-testing it"
                        ),
                    ),
                ),
            )
        existing = self._verifications.get(resolved_id)
        if existing is not None and (
            existing.plan.resource_id == resource_id and existing.compiled.claim == claim
        ):
            return VerificationRequestResult(resolved_id, ())
        if existing is not None:
            raise ValueError(f"duplicate verification_id: {resolved_id}")
        provider = self._providers.get(resource_id)
        if provider is None:
            return VerificationRequestResult(
                None,
                (
                    _service_diagnostic(
                        "unknown_confirmation_resource",
                        "$.resource_id",
                        f"no trusted provider owns resource {resource_id!r}",
                    ),
                ),
            )
        if resource_id in self._bound_resources:
            return VerificationRequestResult(
                None,
                (
                    _service_diagnostic(
                        "confirmation_resource_already_bound",
                        "$.resource_id",
                        (
                            f"confirmation resource {resource_id!r} is one-shot "
                            "and already bound"
                        ),
                    ),
                ),
            )
        try:
            plan = self._prepare_plan(provider, claim)
        except (KeyError, TypeError, ValueError) as error:
            return VerificationRequestResult(
                None,
                (
                    _service_diagnostic(
                        "invalid_confirmation_plan", "$.resource_id", str(error)
                    ),
                ),
            )
        result = compile_verification(
            CompileRequest(
                claim=claim,
                measurement_contract=plan.measurement_contract,
                protocol=plan.protocol,
            ),
            policy=self._compiler_policy,
        )
        if not result.ok or result.artifact is None:
            return VerificationRequestResult(None, result.diagnostics)
        compiled = result.artifact
        process = instantiate_eprocess(compiled.eprocess)
        binding = ResourceBinding(
            run_id=self.run_id,
            verification_id=resolved_id,
            provider_id=plan.provider_id,
            resource_id=plan.resource_id,
            plan_digest=plan.digest(),
            compilation_digest=compiled.compilation_digest,
        )
        try:
            provider.reserve(binding)
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return VerificationRequestResult(
                None,
                (
                    _service_diagnostic(
                        "confirmation_resource_reservation_failed",
                        "$.resource_id",
                        str(error),
                    ),
                ),
            )
        payload = {
            "verification_id": resolved_id,
            "plan": plan.to_dict(),
            "plan_digest": plan.digest(),
            "compiled": compiled.to_dict(),
            "binding": binding.to_dict(),
        }
        def apply_prepared() -> None:
            self._verifications[resolved_id] = _Verification(
                resolved_id, plan, compiled, process, binding, claim_digest
            )
            self._bound_resources.add(resource_id)

        self._commit("verification_prepared", payload, apply_prepared)
        return VerificationRequestResult(resolved_id, result.diagnostics)

    @_serialized
    def resources(self) -> tuple[str, ...]:
        """Return the host-advertised confirmation resource IDs."""

        return tuple(sorted(self._providers))

    @_serialized
    def activate(self, verification_id: str) -> VerificationStatus:
        """Register or resume the claim's family entry; reveal no outcome.

        The first activation of a claim atomically assigns the next claim
        index and freezes its local alpha from the discoveries completed at
        this moment (async-e-LOND).  A later activation for the same
        unsupported claim reuses the frozen allocation and continues the
        claim-level e-process from its accumulated value.  Verifications of
        distinct claims may be active concurrently; each claim runs at most
        one verification at a time.
        """

        self._ensure_open()
        item = self._verification(verification_id)
        if item.state is not VerificationState.PREPARED:
            raise ValueError(f"verification {verification_id} is not prepared")
        family = self._claims.get(item.claim_digest)
        if family is not None and family.supported:
            raise ValueError(
                "this claim is already a supported discovery; cancel the "
                "prepared verification instead of re-testing it"
            )
        if family is not None and family.active_verification_id is not None:
            raise RuntimeError(
                f"verification {family.active_verification_id} is already "
                "active for this claim"
            )
        self._provider_for(item)
        if family is None:
            claim_index = len(self._claims) + 1
            completed_supports = self._supports
            allocated = self._procedure.allocation(claim_index, completed_supports)
            if not math.isfinite(allocated) or not 0 < allocated < 1:
                raise ValueError("procedure allocated an invalid local alpha")
            threshold = -math.log(allocated)
            baseline = 0.0
        else:
            claim_index = family.claim_index
            completed_supports = family.completed_supports
            allocated = family.allocated_alpha
            threshold = family.log_threshold
            baseline = family.closed_log_e
        def apply_activated() -> None:
            record = family
            if record is None:
                record = _ClaimRecord(
                    claim_digest=item.claim_digest,
                    claim_index=claim_index,
                    completed_supports=completed_supports,
                    allocated_alpha=allocated,
                    log_threshold=threshold,
                )
                self._claims[item.claim_digest] = record
            item.state = VerificationState.ACTIVE
            item.claim_index = claim_index
            item.allocated_alpha = allocated
            item.log_threshold = threshold
            item.claim_log_e_baseline = baseline
            record.active_verification_id = verification_id
            record.verification_ids.append(verification_id)

        self._commit(
            "verification_activated",
            {
                "verification_id": verification_id,
                "claim_digest": item.claim_digest,
                "claim_index": claim_index,
                "completed_supports": completed_supports,
                "allocated_alpha": allocated,
                "log_threshold": threshold,
                "claim_log_e_baseline": baseline,
                "resource_binding_digest": item.binding.digest(),
            },
            apply_activated,
        )
        return self.status(verification_id)

    @_serialized
    def collect(
        self, verification_id: str, *, max_observations: int | None = None
    ) -> VerificationStatus:
        """Drain the active provider stream; callers cannot inject observations.

        ``max_observations`` bounds how many new observations this call
        records, so a single-threaded client can interleave collection across
        concurrently active claims.  The verification stays active when the
        bound is reached before closure.
        """

        self._ensure_open()
        if max_observations is not None and (
            isinstance(max_observations, bool)
            or not isinstance(max_observations, int)
            or max_observations < 1
        ):
            raise ValueError("max_observations must be a positive integer")
        item = self._verification(verification_id)
        if item.state is not VerificationState.ACTIVE:
            raise ValueError(f"verification {verification_id} is not active")
        provider = self._provider_for(item)
        stream = provider.stream(item.binding)
        assert item.observations_by_position is not None
        recorded_before = len(item.observations_by_position)
        for raw in stream:
            if not isinstance(raw, ConfirmationObservation):
                raise TypeError("providers must yield ConfirmationObservation values")
            observation = ConfirmationObservation.from_dict(raw.to_dict())
            self._record_observation(item, observation)
            if item.state is not VerificationState.ACTIVE:
                break
            if (
                max_observations is not None
                and len(item.observations_by_position) - recorded_before
                >= max_observations
            ):
                break
        else:
            if item.state is VerificationState.ACTIVE:
                self._close(item, VerificationState.INCONCLUSIVE, "provider_exhausted")
        return self.status(verification_id)

    @_serialized
    def cancel(self, verification_id: str) -> VerificationStatus:
        """Cancel a prepared resource without consuming a claim-time index."""

        self._ensure_open()
        item = self._verification(verification_id)
        if item.state is not VerificationState.PREPARED:
            raise ValueError("only a prepared verification may be cancelled")
        self._close(item, VerificationState.CANCELLED, "cancellation")
        return self.status(verification_id)

    @_serialized
    def status(self, verification_id: str) -> VerificationStatus:
        if self._writer.failed:
            raise RuntimeError("event writer failed; recover and resume the run")
        item = self._verification(verification_id)
        return VerificationStatus(
            verification_id=item.verification_id,
            state=item.state,
            provider_id=item.plan.provider_id,
            resource_id=item.plan.resource_id,
            declared_access_mode=item.plan.declared_access_mode,
            claim_digest=item.claim_digest,
            claim_index=item.claim_index,
            allocated_alpha=item.allocated_alpha,
            log_threshold=item.log_threshold,
            claim_log_e_baseline=item.claim_log_e_baseline,
            observations=item.process.observations,
            log_e_value=item.process.log_e_value,
            close_reason=item.close_reason,
        )

    @_serialized
    def claims(self) -> tuple[ClaimStatus, ...]:
        """Return the registered online-testing family, ordered by claim index."""

        if self._writer.failed:
            raise RuntimeError("event writer failed; recover and resume the run")
        result = []
        for record in sorted(self._claims.values(), key=lambda item: item.claim_index):
            log_e = record.closed_log_e
            if record.active_verification_id is not None:
                active = self._verifications[record.active_verification_id]
                log_e += active.process.log_e_value
            result.append(
                ClaimStatus(
                    claim_digest=record.claim_digest,
                    claim_index=record.claim_index,
                    completed_supports=record.completed_supports,
                    allocated_alpha=record.allocated_alpha,
                    log_threshold=record.log_threshold,
                    log_e_value=log_e,
                    supported=record.supported,
                    active_verification_id=record.active_verification_id,
                    verification_ids=tuple(record.verification_ids),
                )
            )
        return tuple(result)

    @_serialized
    def verification_claim(self, verification_id: str) -> Claim:
        """Return a detached copy of the frozen claim bound to a verification."""

        if self._writer.failed:
            raise RuntimeError("event writer failed; recover and resume the run")
        item = self._verification(verification_id)
        return Claim.from_dict(item.compiled.claim.to_dict())

    @_serialized
    def finish(self, summary: dict[str, Any] | None = None) -> None:
        self._ensure_open()
        if summary is not None and not isinstance(summary, dict):
            raise TypeError("summary must be a JSON object")
        unfinished = [
            item.verification_id
            for item in self._verifications.values()
            if item.state in {VerificationState.PREPARED, VerificationState.ACTIVE}
        ]
        if unfinished:
            raise RuntimeError(f"close every prepared verification first: {unfinished}")

        def apply_finished() -> None:
            self.finished = True
            self._writer.close()
            self._closed = True

        self._commit(
            "run_finished",
            {"summary": _copy_json(summary or {}, "run.summary")},
            apply_finished,
        )

    @_serialized
    def close(self) -> None:
        """Release the host writer lease without finishing the run."""

        if not self._closed:
            self._writer.close()
            self._closed = True

    def _commit(self, event_type: str, payload: dict[str, Any], apply: Any) -> None:
        """Append the event, then apply the matching memory transition.

        The durable append is the commit point.  An exception the process
        survives between the append and the completed apply — for example an
        asynchronous interrupt — would leave memory behind the ledger, and a
        retried call would then append a contradictory second event that
        strict replay rejects forever.  Poisoning the writer instead forces
        recovery through ``EvidenceTree.resume``, after which replay rebuilds
        memory consistent with the ledger and the retry is idempotent.
        """

        sequence_before = self._writer.next_sequence
        try:
            self._writer.append(event_type, payload)
            apply()
        except BaseException:
            if self._writer.next_sequence != sequence_before:
                self._writer.poison()
            raise

    def _prepare_plan(
        self, provider: ConfirmationProvider, claim: Claim
    ) -> ConfirmationPlan:
        raw = provider.prepare(Claim.from_dict(claim.to_dict()))
        if not isinstance(raw, ConfirmationPlan):
            raise TypeError("provider.prepare must return ConfirmationPlan")
        plan = ConfirmationPlan.from_dict(raw.to_dict())
        if plan.provider_id != provider.provider_id:
            raise ValueError("confirmation plan provider_id does not match its provider")
        if plan.resource_id != provider.resource_id:
            raise ValueError("confirmation plan resource_id does not match its provider")
        return plan

    def _provider_for(self, item: _Verification) -> ConfirmationProvider:
        provider = self._providers.get(item.plan.resource_id)
        if provider is None:
            raise ValueError(
                f"provider for resource {item.plan.resource_id!r} is unavailable"
            )
        if (
            provider.provider_id != item.binding.provider_id
            or provider.resource_id != item.binding.resource_id
        ):
            raise ValueError("provider identity differs from the resource binding")
        provider.reserve(item.binding)
        return provider

    def _record_observation(
        self, item: _Verification, observation: ConfirmationObservation
    ) -> None:
        assert item.observations_by_position is not None
        previous = item.observations_by_position.get(observation.position)
        if previous is not None:
            if previous == (observation.observation_id, observation.value):
                return
            raise ValueError(f"conflicting observation at position {observation.position}")
        expected_position = len(item.observations_by_position) + 1
        if observation.position != expected_position:
            raise ValueError(
                f"expected observation position {expected_position}, "
                f"got {observation.position}"
            )
        if any(
            prior_id == observation.observation_id
            for prior_id, _ in item.observations_by_position.values()
        ):
            raise ValueError(f"duplicate observation_id: {observation.observation_id}")
        value = observation.value
        if item.compiled.verification.observation.kind == "bernoulli" and value not in (
            0.0,
            1.0,
        ):
            raise ValueError("Bernoulli observations must be exactly 0 or 1")
        if not item.compiled.eprocess.lower <= value <= item.compiled.eprocess.upper:
            raise ValueError(f"observation is outside {item.compiled.eprocess.bounds}")
        next_process = item.process.clone()
        log_e_value = next_process.update(value)
        assert item.log_threshold is not None
        assert item.claim_log_e_baseline is not None
        terminal: dict[str, str] | None = None
        if item.claim_log_e_baseline + log_e_value >= item.log_threshold:
            terminal = {
                "state": VerificationState.SUPPORTED.value,
                "reason": "evidence_threshold_crossed",
            }
        elif next_process.observations >= item.compiled.verification.maximum_observations:
            terminal = {
                "state": VerificationState.INCONCLUSIVE.value,
                "reason": "sample_cap_reached",
            }
        def apply_observation() -> None:
            item.process = next_process
            assert item.observations_by_position is not None
            item.observations_by_position[observation.position] = (
                observation.observation_id,
                value,
            )
            if terminal is not None:
                self._apply_terminal(
                    item,
                    VerificationState(terminal["state"]),
                    terminal["reason"],
                )

        self._commit(
            "observation_recorded",
            {
                "verification_id": item.verification_id,
                "provider_id": item.plan.provider_id,
                "resource_id": item.plan.resource_id,
                "position": observation.position,
                "observation_id": observation.observation_id,
                "value": value,
                "log_e_value": log_e_value,
                "terminal": terminal,
            },
            apply_observation,
        )

    def _close(self, item: _Verification, state: VerificationState, reason: str) -> None:
        self._commit(
            "verification_closed",
            {
                "verification_id": item.verification_id,
                "state": state.value,
                "reason": reason,
                "log_e_value": item.process.log_e_value,
            },
            lambda: self._apply_terminal(item, state, reason),
        )

    def _apply_terminal(
        self, item: _Verification, state: VerificationState, reason: str
    ) -> None:
        item.state = state
        item.close_reason = reason
        family = self._claims.get(item.claim_digest)
        if (
            family is not None
            and family.active_verification_id == item.verification_id
        ):
            family.active_verification_id = None
            family.closed_log_e += item.process.log_e_value
            if state is VerificationState.SUPPORTED:
                family.supported = True
                self._supports += 1

    def _verification(self, verification_id: str) -> _Verification:
        try:
            return self._verifications[verification_id]
        except KeyError as error:
            raise KeyError(f"unknown verification_id: {verification_id}") from error

    def _ensure_open(self) -> None:
        if self.finished:
            raise RuntimeError("run is finished")
        if self._closed:
            raise RuntimeError("service is closed; resume the run to continue")
        if self._writer.failed:
            raise RuntimeError("event writer failed; recover and resume the run")
