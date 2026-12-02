from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import pytest

import evidence_tree.events as events_module
from evidence_tree import (
    ELOND,
    AlphaSpendingFWER,
    Claim,
    EvidenceTree,
    OneSidedHypothesis,
)
from evidence_tree.events import read_events
from evidence_tree.ir import (
    CompilerPolicy,
    MeasurementContract,
    ObservationModel,
    VerificationProtocol,
    canonical_digest,
)
from evidence_tree.models import VerificationState
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)
from evidence_tree.replay import verify_run


class StubProvider:
    """Deterministic provider whose stream can be replayed after interruption."""

    def __init__(
        self,
        resource_id: str,
        values: tuple[float, ...] = (),
        *,
        endpoint: str = "score",
        maximum_observations: int = 10,
        declared_access_mode: str = "gated",
        plan_namespace: str | None = None,
        bounds: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        self.provider_id = f"provider:{resource_id}"
        self.resource_id = resource_id
        self.endpoint = endpoint
        self.bounds = bounds
        self.maximum_observations = maximum_observations
        self.declared_access_mode = declared_access_mode
        self.plan_namespace = plan_namespace or resource_id
        self.plan_revision = 0
        self.values = values
        self.fail_after: int | None = None
        self.calls: list[str] = []
        self.bindings: list[ResourceBinding] = []
        self.reservation: ResourceBinding | None = None

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        self.calls.append("prepare")
        contract_id = f"contract:{self.plan_namespace}"
        return ConfirmationPlan(
            provider_id=self.provider_id,
            provider_version="test-v1",
            resource_id=self.resource_id,
            declared_access_mode=self.declared_access_mode,  # type: ignore[arg-type]
            measurement_contract=MeasurementContract(
                contract_id=contract_id,
                endpoint=self.endpoint,
                experimental_unit="independent test unit",
                observation=ObservationModel(
                    kind="bounded_scalar", lower=self.bounds[0], upper=self.bounds[1]
                ),
                measurement="Return the prespecified scalar score.",
                support_justification="The provider enforces the declared range.",
                conditional_null_assumption=(
                    "The conditional mean obeys the submitted null at each look."
                ),
            ),
            protocol=VerificationProtocol(
                design_id=f"design:{self.plan_namespace}",
                method="prospective held-out evaluation",
                comparison="candidate versus frozen reference",
                measurement_contract_id=contract_id,
                experimental_allocation={"scheme": "fixed held-out order"},
                information_boundary="Outcomes remain sealed until activation.",
                maximum_observations=self.maximum_observations,
            ),
            metadata={"revision": self.plan_revision, "claim": claim.statement},
        )

    def reserve(self, binding: ResourceBinding) -> None:
        self.calls.append("reserve")
        if self.reservation is None:
            self.reservation = binding
        elif self.reservation != binding:
            raise RuntimeError("resource is already reserved")

    def stream(self, binding: ResourceBinding) -> tuple[ConfirmationObservation, ...]:
        self.calls.append("stream")
        self.bindings.append(binding)
        if binding != self.reservation:
            raise RuntimeError("unknown resource binding")
        observations: list[ConfirmationObservation] = []
        for index, value in enumerate(self.values):
            if self.fail_after is not None and index >= self.fail_after:
                raise RuntimeError("simulated provider interruption")
            observations.append(
                ConfirmationObservation(
                    position=index + 1,
                    observation_id=f"{self.resource_id}:{index + 1}",
                    value=value,
                )
            )
        return tuple(observations)


class InterruptibleProvider(StubProvider):
    """Generator variant that can fail after durably yielding a prefix."""

    def stream(self, binding: ResourceBinding):  # type: ignore[no-untyped-def]
        self.calls.append("stream")
        self.bindings.append(binding)
        if binding != self.reservation:
            raise RuntimeError("unknown resource binding")
        for index, value in enumerate(self.values):
            if self.fail_after is not None and index >= self.fail_after:
                raise RuntimeError("simulated provider interruption")
            yield ConfirmationObservation(
                position=index + 1,
                observation_id=f"{self.resource_id}:{index + 1}",
                value=value,
            )


class BlockingProvider(StubProvider):
    def __init__(self, resource_id: str, values: tuple[float, ...] = ()) -> None:
        super().__init__(resource_id, values)
        self.block = False
        self.prepare_entered = threading.Event()
        self.release_prepare = threading.Event()
        self.block_reserve = False
        self.reserve_entered = threading.Event()
        self.release_reserve = threading.Event()

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        plan = super().prepare(claim)
        if self.block:
            self.prepare_entered.set()
            if not self.release_prepare.wait(timeout=5):
                raise RuntimeError("timed out waiting to release provider preparation")
        return plan

    def reserve(self, binding: ResourceBinding) -> None:
        if self.block_reserve:
            self.reserve_entered.set()
            if not self.release_reserve.wait(timeout=5):
                raise RuntimeError("timed out waiting to release provider reservation")
        super().reserve(binding)


class SignallingProvider(StubProvider):
    def __init__(self, resource_id: str) -> None:
        super().__init__(resource_id)
        self.prepare_entered = threading.Event()
        self.reserve_entered = threading.Event()

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        self.prepare_entered.set()
        return super().prepare(claim)

    def reserve(self, binding: ResourceBinding) -> None:
        self.reserve_entered.set()
        super().reserve(binding)


def _claim(*, endpoint: str = "score", boundary: float = 0.5) -> Claim:
    return Claim(
        statement=f"The mean {endpoint} exceeds {boundary}.",
        population="held-out evaluation units",
        endpoint=endpoint,
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="greater", null_boundary=boundary),
    )


def _grid_policy() -> CompilerPolicy:
    return CompilerPolicy(betting_strategy="grid_mixture_v1")


def _event_types(tree: EvidenceTree) -> list[str]:
    return [event.type for event in read_events(tree.run_dir)]


def test_provider_is_prepared_before_its_resource_is_opened(tmp_path: Path) -> None:
    provider = StubProvider("sealed", (0.5,))
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="ordering")
    assert tree.resources() == ("sealed",)

    result = tree.request_verification(_claim(), resource_id="sealed")
    assert result.ok and result.verification_id is not None
    assert provider.calls == ["prepare", "reserve"]

    prepared = tree.status(result.verification_id)
    assert prepared.state is VerificationState.PREPARED
    assert prepared.claim_index is None
    assert prepared.allocated_alpha is None

    active = tree.activate(result.verification_id)
    assert active.state is VerificationState.ACTIVE
    assert provider.calls == ["prepare", "reserve", "reserve"]
    assert not provider.bindings

    closed = tree.collect(result.verification_id)
    assert closed.state is VerificationState.INCONCLUSIVE
    assert provider.calls == [
        "prepare",
        "reserve",
        "reserve",
        "reserve",
        "stream",
    ]
    assert provider.bindings[0].verification_id == result.verification_id
    assert provider.bindings[0].resource_id == "sealed"


def test_manual_registration_and_observation_are_not_public_api(tmp_path: Path) -> None:
    provider = StubProvider("owned", (0.5,))
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="public-api")

    for name in (
        "observe",
        "register_compiled",
        "register_claim",
        "register_equivalence",
        "record_verification_design",
    ):
        assert not hasattr(EvidenceTree, name)

    result = tree.request_verification(_claim(), resource_id="owned")
    assert result.verification_id is not None
    tree.activate(result.verification_id)
    with pytest.raises(TypeError):
        tree.collect(result.verification_id, 1.0)  # type: ignore[call-arg]
    tree.collect(result.verification_id)

    observation = next(
        event for event in read_events(tree.run_dir) if event.type == "observation_recorded"
    )
    assert observation.payload["provider_id"] == provider.provider_id
    assert observation.payload["resource_id"] == provider.resource_id


def test_run_metadata_and_summary_require_json_objects(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="metadata must be a JSON object"):
        EvidenceTree.create(tmp_path, providers=[], metadata=[])  # type: ignore[arg-type]

    tree = EvidenceTree.create(tmp_path, providers=[])
    with pytest.raises(TypeError, match="summary must be a JSON object"):
        tree.finish([])  # type: ignore[arg-type]
    tree.finish()


def test_compile_failure_writes_no_verification_event_and_does_not_bind_resource(
    tmp_path: Path,
) -> None:
    provider = StubProvider("fixable", endpoint="different-endpoint")
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="compile-failure")
    before = len(read_events(tree.run_dir))

    failed = tree.request_verification(_claim(), resource_id="fixable")
    assert not failed.ok
    assert failed.verification_id is None
    assert {item.code for item in failed.diagnostics} == {"endpoint_mismatch"}
    assert len(read_events(tree.run_dir)) == before
    assert _event_types(tree) == ["run_started"]

    provider.endpoint = "score"
    succeeded = tree.request_verification(_claim(), resource_id="fixable")
    assert succeeded.ok


def test_preparation_is_one_bundle_and_reservation_survives_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = StubProvider("atomic")
    other = StubProvider("other")
    tree = EvidenceTree.create(tmp_path, providers=[provider, other], run_id="atomic")
    original_append = tree._writer.append
    failed_once = False

    def fail_preparation(event_type: str, payload: dict[str, object]):
        nonlocal failed_once
        plan = payload.get("plan")
        if (
            event_type == "verification_prepared"
            and isinstance(plan, dict)
            and plan.get("resource_id") == "atomic"
            and not failed_once
        ):
            failed_once = True
            raise OSError("simulated durable-write failure")
        return original_append(event_type, payload)

    monkeypatch.setattr(tree._writer, "append", fail_preparation)
    with pytest.raises(OSError, match="durable-write failure"):
        tree.request_verification(_claim(), resource_id="atomic")
    assert _event_types(tree) == ["run_started"]
    assert tree._verifications == {}
    assert tree._bound_resources == set()
    assert provider.reservation is not None

    interleaved = tree.request_verification(_claim(), resource_id="other")
    assert interleaved.ok
    result = tree.request_verification(_claim(), resource_id="atomic")
    assert result.verification_id is not None
    assert result.verification_id == provider.reservation.verification_id
    events = read_events(tree.run_dir)
    assert [event.type for event in events] == [
        "run_started",
        "verification_prepared",
        "verification_prepared",
    ]
    payload = events[-1].payload
    assert set(payload) == {
        "verification_id",
        "plan",
        "plan_digest",
        "compiled",
        "binding",
    }
    assert payload["compiled"]["claim"] == _claim().to_dict()
    assert payload["plan_digest"] == ConfirmationPlan.from_dict(payload["plan"]).digest()


def test_service_serializes_concurrent_stateful_calls(tmp_path: Path) -> None:
    first = BlockingProvider("first-serialized")
    second = SignallingProvider("second-serialized")
    first.block = True
    tree = EvidenceTree.create(
        tmp_path,
        providers=[first, second],
        run_id="serialized-service",
    )
    results: dict[str, object] = {}

    first_thread = threading.Thread(
        target=lambda: results.__setitem__(
            first.resource_id,
            tree.request_verification(_claim(), resource_id=first.resource_id),
        )
    )
    second_thread = threading.Thread(
        target=lambda: results.__setitem__(
            second.resource_id,
            tree.request_verification(_claim(), resource_id=second.resource_id),
        )
    )
    first_thread.start()
    assert first.prepare_entered.wait(timeout=5)
    second_thread.start()
    try:
        assert not second.prepare_entered.wait(timeout=0.1)
    finally:
        first.release_prepare.set()
    first_thread.join(timeout=5)
    second_thread.join(timeout=5)

    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert second.prepare_entered.is_set()
    assert len(results) == 2
    assert all(getattr(result, "ok", False) for result in results.values())

    first_id = results[first.resource_id].verification_id  # type: ignore[union-attr]
    second_id = results[second.resource_id].verification_id  # type: ignore[union-attr]
    assert first_id is not None and second_id is not None
    first.block = False
    first.block_reserve = True
    first.reserve_entered.clear()
    first.release_reserve.clear()
    second.reserve_entered.clear()
    activation_results: list[object] = []
    activation_failures: list[BaseException] = []

    def activate(verification_id: str) -> None:
        try:
            activation_results.append(tree.activate(verification_id))
        except BaseException as error:
            activation_failures.append(error)

    first_thread = threading.Thread(target=activate, args=(first_id,))
    second_thread = threading.Thread(target=activate, args=(second_id,))
    first_thread.start()
    assert first.reserve_entered.wait(timeout=5)
    second_thread.start()
    try:
        assert not second.reserve_entered.wait(timeout=0.1)
    finally:
        first.release_reserve.set()
    first_thread.join(timeout=5)
    second_thread.join(timeout=5)

    assert len(activation_results) == 1
    assert len(activation_failures) == 1
    assert isinstance(activation_failures[0], RuntimeError)
    first.block_reserve = False
    tree.collect(first_id)
    tree.cancel(second_id)


def test_failed_append_requires_recovery_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = StubProvider("poisoned")
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="poisoned")

    def fail_fsync(file_descriptor: int) -> None:
        del file_descriptor
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(events_module.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failure"):
        tree.request_verification(_claim(), resource_id=provider.resource_id)
    assert tree._writer.failed

    calls_after_failure = list(provider.calls)
    with pytest.raises(RuntimeError, match="recover and resume"):
        tree.request_verification(_claim(), resource_id=provider.resource_id)
    with pytest.raises(RuntimeError, match="recover and resume"):
        tree.status("v0001")
    assert provider.calls == calls_after_failure

    monkeypatch.undo()
    resumed = EvidenceTree.resume(tree.run_dir, providers=[provider])
    assert provider.reservation is not None
    verification_id = provider.reservation.verification_id
    assert resumed.status(verification_id).state is VerificationState.PREPARED
    resumed.cancel(verification_id)
    resumed.finish()


def test_resume_holds_writer_lease_through_provider_validation(
    tmp_path: Path,
) -> None:
    blocking = BlockingProvider("resume-lease")
    tree = EvidenceTree.create(tmp_path, providers=[blocking], run_id="resume-lease")
    result = tree.request_verification(_claim(), resource_id=blocking.resource_id)
    assert result.ok
    tree.close()

    blocking.block_reserve = True
    resumed: list[EvidenceTree] = []
    failures: list[BaseException] = []

    def resume_blocked() -> None:
        try:
            resumed.append(EvidenceTree.resume(tree.run_dir, providers=[blocking]))
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=resume_blocked)
    thread.start()
    assert blocking.reserve_entered.wait(timeout=5)
    try:
        replacement = StubProvider("resume-lease")
        with pytest.raises(RuntimeError, match="run has an active writer"):
            EvidenceTree.resume(tree.run_dir, providers=[replacement])
    finally:
        blocking.release_reserve.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert failures == []
    assert len(resumed) == 1
    resumed[0].close()


@pytest.mark.parametrize("with_directory", (False, True))
def test_resume_of_non_run_path_is_filesystem_pure(
    tmp_path: Path, with_directory: bool
) -> None:
    run_dir = tmp_path / "not-a-run"
    if with_directory:
        run_dir.mkdir()
    before = tuple(sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")))

    with pytest.raises(FileNotFoundError):
        EvidenceTree.resume(run_dir, providers=[])

    after = tuple(sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")))
    assert after == before


def test_activation_alone_allocates_alpha_and_cancellation_consumes_no_index(
    tmp_path: Path,
) -> None:
    cancelled_provider = StubProvider("cancelled")
    live_provider = StubProvider("live")
    tree = EvidenceTree.create(
        tmp_path,
        providers=[cancelled_provider, live_provider],
        run_id="allocation",
    )
    cancelled = tree.request_verification(_claim(), resource_id="cancelled")
    live = tree.request_verification(_claim(), resource_id="live")
    assert cancelled.verification_id is not None
    assert live.verification_id is not None

    tree.cancel(cancelled.verification_id)
    before = tree.status(live.verification_id)
    assert before.claim_index is None
    assert before.allocated_alpha is None

    after = tree.activate(live.verification_id)
    assert after.claim_index == 1
    assert after.allocated_alpha == pytest.approx(0.05 * 6 / math.pi**2)
    assert after.log_threshold == pytest.approx(-math.log(after.allocated_alpha))
    assert live_provider.bindings == []


@pytest.mark.parametrize(
    ("resource_id", "values", "cap", "expected_state", "reason", "count"),
    (
        (
            "threshold",
            (1.0,) * 20,
            20,
            VerificationState.SUPPORTED,
            "evidence_threshold_crossed",
            3,
        ),
        (
            "cap",
            (0.5,) * 10,
            2,
            VerificationState.INCONCLUSIVE,
            "sample_cap_reached",
            2,
        ),
        (
            "exhausted",
            (0.5,),
            5,
            VerificationState.INCONCLUSIVE,
            "provider_exhausted",
            1,
        ),
    ),
)
def test_collection_closes_at_threshold_cap_or_provider_exhaustion(
    tmp_path: Path,
    resource_id: str,
    values: tuple[float, ...],
    cap: int,
    expected_state: VerificationState,
    reason: str,
    count: int,
) -> None:
    provider = StubProvider(resource_id, values, maximum_observations=cap)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[provider],
        run_id=f"close-{resource_id}",
        procedure=AlphaSpendingFWER(0.5),
        compiler_policy=_grid_policy(),
    )
    result = tree.request_verification(_claim(), resource_id=resource_id)
    assert result.verification_id is not None
    tree.activate(result.verification_id)

    status = tree.collect(result.verification_id)
    assert status.state is expected_state
    assert status.close_reason == reason
    assert status.observations == count
    if reason == "provider_exhausted":
        assert _event_types(tree)[-1] == "verification_closed"
    else:
        terminal = read_events(tree.run_dir)[-1]
        assert terminal.type == "observation_recorded"
        assert terminal.payload["terminal"] == {
            "state": expected_state.value,
            "reason": reason,
        }


def test_interrupted_collection_is_idempotent_when_retried_after_resume(
    tmp_path: Path,
) -> None:
    provider = InterruptibleProvider("retry", (0.5, 0.5, 0.5), maximum_observations=4)
    provider.fail_after = 2
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="retry")
    result = tree.request_verification(_claim(), resource_id="retry")
    assert result.verification_id is not None
    tree.activate(result.verification_id)

    with pytest.raises(RuntimeError, match="provider interruption"):
        tree.collect(result.verification_id)
    assert tree.status(result.verification_id).observations == 2
    tree.close()
    with pytest.raises(RuntimeError, match="resume"):
        tree.collect(result.verification_id)

    provider.fail_after = None
    resumed = EvidenceTree.resume(tree.run_dir, providers=[provider])
    status = resumed.collect(result.verification_id)
    assert status.state is VerificationState.INCONCLUSIVE
    assert status.close_reason == "provider_exhausted"
    assert status.observations == 3
    resumed.finish()

    observations = [
        event.payload["observation_id"]
        for event in read_events(tree.run_dir)
        if event.type == "observation_recorded"
    ]
    assert observations == ["retry:1", "retry:2", "retry:3"]
    assert verify_run(tree.run_dir)["observations"] == 3


def test_persisted_plan_is_authoritative_after_preparation(tmp_path: Path) -> None:
    provider = StubProvider("mutable")
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="plan-mismatch")
    result = tree.request_verification(_claim(), resource_id="mutable")
    assert result.verification_id is not None
    prepare_calls = provider.calls.count("prepare")

    provider.plan_revision = 1
    active = tree.activate(result.verification_id)

    assert active.claim_index == 1
    assert provider.calls.count("prepare") == prepare_calls
    prepared = next(
        event
        for event in read_events(tree.run_dir)
        if event.type == "verification_prepared"
    )
    assert prepared.payload["plan"]["metadata"]["revision"] == 0


def test_identical_compiled_programs_can_use_independent_resources(
    tmp_path: Path,
) -> None:
    first = StubProvider("replicate-a", plan_namespace="shared-design")
    second = StubProvider("replicate-b", plan_namespace="shared-design")
    tree = EvidenceTree.create(
        tmp_path,
        providers=[first, second],
        run_id="independent-replications",
    )

    first_result = tree.request_verification(_claim(), resource_id=first.resource_id)
    second_result = tree.request_verification(_claim(), resource_id=second.resource_id)

    assert first_result.ok and second_result.ok
    prepared = [
        event.payload
        for event in read_events(tree.run_dir)
        if event.type == "verification_prepared"
    ]
    assert len(prepared) == 2
    assert (
        prepared[0]["compiled"]["compilation_digest"]
        == prepared[1]["compiled"]["compilation_digest"]
    )
    assert (
        prepared[0]["compiled"]["verification"]["design_id"]
        == prepared[1]["compiled"]["verification"]["design_id"]
    )
    assert first_result.verification_id is not None
    assert second_result.verification_id is not None
    tree.cancel(first_result.verification_id)
    tree.cancel(second_result.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["verifications"] == 2


def test_repeated_request_is_idempotent(tmp_path: Path) -> None:
    provider = StubProvider("idempotent")
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="idempotent")

    first = tree.request_verification(_claim(), resource_id=provider.resource_id)
    events_before = len(read_events(tree.run_dir))
    second = tree.request_verification(_claim(), resource_id=provider.resource_id)

    assert first.verification_id == second.verification_id
    assert second.ok
    assert len(read_events(tree.run_dir)) == events_before
    assert provider.calls == ["prepare", "reserve"]
    assert second.verification_id is not None
    tree.cancel(second.verification_id)
    tree.finish()


def test_confirmation_resource_remains_one_shot_after_cancellation(
    tmp_path: Path,
) -> None:
    provider = StubProvider("once")
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="one-shot")
    first = tree.request_verification(_claim(), resource_id="once")
    assert first.verification_id is not None
    tree.cancel(first.verification_id)
    before = len(read_events(tree.run_dir))

    second = tree.request_verification(_claim(boundary=0.6), resource_id="once")
    assert not second.ok
    assert second.verification_id is None
    assert [item.code for item in second.diagnostics] == [
        "confirmation_resource_already_bound"
    ]
    assert len(read_events(tree.run_dir)) == before


def test_provider_reservation_prevents_reuse_across_runs(tmp_path: Path) -> None:
    provider = StubProvider("global-once")
    first_tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="first-family")
    first = first_tree.request_verification(_claim(), resource_id="global-once")
    assert first.ok and first.verification_id is not None
    first_tree.cancel(first.verification_id)
    first_tree.finish()

    second_tree = EvidenceTree.create(
        tmp_path, providers=[provider], run_id="second-family"
    )
    second = second_tree.request_verification(_claim(), resource_id="global-once")
    assert not second.ok
    assert [item.code for item in second.diagnostics] == [
        "confirmation_resource_reservation_failed"
    ]
    assert _event_types(second_tree) == ["run_started"]


@pytest.mark.parametrize("run_id", ("../escape", "/tmp/escape", ".", ""))
def test_run_id_must_be_one_safe_path_component(tmp_path: Path, run_id: str) -> None:
    with pytest.raises(ValueError, match="path component"):
        EvidenceTree.create(
            tmp_path,
            providers=[StubProvider(f"resource-{run_id!r}")],
            run_id=run_id,
        )


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    (
        ("unexpected", True, "manifest mismatch"),
        ("package_version", "forged", "manifest.package_version"),
        ("writer_contract", "forged", "manifest.writer_contract"),
        ("provider_contract", "forged", "manifest.provider_contract"),
        ("schema_version", True, "unsupported manifest schema_version"),
        ("created_utc", 1, "manifest.created_utc"),
        ("metadata", [], "manifest.metadata"),
    ),
)
def test_strict_replay_rejects_noncanonical_manifest(
    tmp_path: Path, field: str, replacement: object, match: str
) -> None:
    tree = EvidenceTree.create(tmp_path, providers=[], run_id="manifest-schema")
    tree.finish()
    manifest_path = tree.run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = replacement
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        verify_run(tree.run_dir)


@pytest.mark.parametrize(
    ("event_type", "field", "replacement", "match"),
    (
        (
            "verification_activated",
            "verification_id",
            1,
            "verification_activated.verification_id",
        ),
        (
            "verification_activated",
            "claim_index",
            "stringify",
            "verification_activated.claim_index",
        ),
        (
            "verification_activated",
            "claim_index",
            True,
            "verification_activated.claim_index",
        ),
        (
            "verification_activated",
            "claim_index",
            1.5,
            "verification_activated.claim_index",
        ),
        (
            "verification_activated",
            "allocated_alpha",
            "stringify",
            "verification_activated.allocated_alpha",
        ),
        (
            "verification_activated",
            "allocated_alpha",
            True,
            "verification_activated.allocated_alpha",
        ),
        (
            "observation_recorded",
            "observation_id",
            1,
            "observation_recorded.observation_id",
        ),
        (
            "verification_closed",
            "log_e_value",
            "stringify",
            "verification_closed.log_e_value",
        ),
        ("run_finished", "summary", [["accepted", True]], "run_finished.summary"),
    ),
)
def test_strict_replay_rejects_noncanonical_event_scalars(
    tmp_path: Path,
    event_type: str,
    field: str,
    replacement: object,
    match: str,
) -> None:
    provider = StubProvider("event-schema", (0.5,), maximum_observations=5)
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="event-schema")
    result = tree.request_verification(_claim(), resource_id=provider.resource_id)
    assert result.verification_id is not None
    tree.activate(result.verification_id)
    tree.collect(result.verification_id)
    tree.finish()

    event_path = next(tree.run_dir.glob("events-*.jsonl"))
    rewritten: list[str] = []
    for line in event_path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["type"] == event_type:
            value = event["payload"][field]
            event["payload"][field] = (
                str(value) if replacement == "stringify" else replacement
            )
        rewritten.append(json.dumps(event, sort_keys=True, separators=(",", ":")))
    event_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        verify_run(tree.run_dir)


def _rewrite_events(tree: EvidenceTree, mutate) -> None:  # type: ignore[no-untyped-def]
    event_path = next(tree.run_dir.glob("events-*.jsonl"))
    rewritten: list[str] = []
    for line in event_path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        mutate(event)
        rewritten.append(json.dumps(event, sort_keys=True, separators=(",", ":")))
    event_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")


def test_strict_replay_rejects_credit_for_pending_claims(tmp_path: Path) -> None:
    """Forging K to count a pending claim as a discovery must fail replay.

    Counting pending registrations inflates the local alpha and provably
    breaks the async-e-LOND FDR bound; only completed discoveries count.
    """

    pending = StubProvider("tamper-pending", (0.5,), maximum_observations=5)
    later = StubProvider("tamper-later", (), maximum_observations=5)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[pending, later],
        run_id="async-tamper",
        procedure=ELOND(0.5),
        compiler_policy=_grid_policy(),
    )
    first = tree.request_verification(_claim(boundary=0.1), resource_id="tamper-pending")
    tree.activate(first.verification_id)
    second = tree.request_verification(_claim(boundary=0.2), resource_id="tamper-later")
    tree.activate(second.verification_id)
    tree.collect(second.verification_id)
    tree.collect(first.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["verified"] is True

    procedure = ELOND(0.5)
    forged_alpha = procedure.allocation(2, 1)

    def forge(event: dict) -> None:  # type: ignore[type-arg]
        payload = event["payload"]
        if (
            event["type"] == "verification_activated"
            and payload["claim_index"] == 2
        ):
            payload["completed_supports"] = 1
            payload["allocated_alpha"] = forged_alpha
            payload["log_threshold"] = -math.log(forged_alpha)

    _rewrite_events(tree, forge)
    with pytest.raises(ValueError, match="completed supported"):
        verify_run(tree.run_dir)


def test_strict_replay_rejects_understated_replication_baseline(
    tmp_path: Path,
) -> None:
    """A replication cannot drop the unfavorable evidence already accumulated."""

    weak = StubProvider("baseline-a", (0.2, 0.2), maximum_observations=2)
    strong = StubProvider("baseline-b", (1.0,) * 20, maximum_observations=20)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[weak, strong],
        run_id="baseline-tamper",
        procedure=AlphaSpendingFWER(0.5),
        compiler_policy=_grid_policy(),
    )
    first = tree.request_verification(_claim(), resource_id="baseline-a")
    tree.activate(first.verification_id)
    first_status = tree.collect(first.verification_id)
    assert first_status.state is VerificationState.INCONCLUSIVE
    assert first_status.log_e_value < 0.0
    second = tree.request_verification(_claim(), resource_id="baseline-b")
    tree.activate(second.verification_id)
    tree.collect(second.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["verified"] is True

    def forge(event: dict) -> None:  # type: ignore[type-arg]
        payload = event["payload"]
        if (
            event["type"] == "verification_activated"
            and payload["claim_log_e_baseline"] != 0.0
        ):
            payload["claim_log_e_baseline"] = 0.0

    _rewrite_events(tree, forge)
    with pytest.raises(ValueError, match="baseline mismatch"):
        verify_run(tree.run_dir)


def test_strict_replay_rejects_a_replication_that_forks_the_family(
    tmp_path: Path,
) -> None:
    """A replication must reuse its claim's frozen index, not claim a new one."""

    first = StubProvider("fork-a", (0.5,), maximum_observations=5)
    second = StubProvider("fork-b", (0.5,), maximum_observations=5)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[first, second],
        run_id="fork-tamper",
        procedure=ELOND(0.5),
        compiler_policy=_grid_policy(),
    )
    first_result = tree.request_verification(_claim(), resource_id="fork-a")
    tree.activate(first_result.verification_id)
    tree.collect(first_result.verification_id)
    second_result = tree.request_verification(_claim(), resource_id="fork-b")
    tree.activate(second_result.verification_id)
    tree.collect(second_result.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["claims"] == 1

    procedure = ELOND(0.5)
    forged_alpha = procedure.allocation(2, 0)

    def forge(event: dict) -> None:  # type: ignore[type-arg]
        payload = event["payload"]
        if (
            event["type"] == "verification_activated"
            and payload["verification_id"] == second_result.verification_id
        ):
            payload["claim_index"] = 2
            payload["allocated_alpha"] = forged_alpha
            payload["log_threshold"] = -math.log(forged_alpha)
            payload["claim_log_e_baseline"] = 0.0

    _rewrite_events(tree, forge)
    with pytest.raises(ValueError, match="claim index mismatch"):
        verify_run(tree.run_dir)


def test_strict_replay_rejects_supported_terminal_below_claim_threshold(
    tmp_path: Path,
) -> None:
    provider = StubProvider("weak-terminal", (0.6, 0.6), maximum_observations=2)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[provider],
        run_id="weak-terminal",
        procedure=AlphaSpendingFWER(0.5),
        compiler_policy=_grid_policy(),
    )
    result = tree.request_verification(_claim(), resource_id="weak-terminal")
    tree.activate(result.verification_id)
    status = tree.collect(result.verification_id)
    assert status.state is VerificationState.INCONCLUSIVE
    tree.finish()

    def forge(event: dict) -> None:  # type: ignore[type-arg]
        payload = event["payload"]
        if event["type"] == "observation_recorded" and payload["position"] == 2:
            payload["terminal"] = {
                "state": VerificationState.SUPPORTED.value,
                "reason": "evidence_threshold_crossed",
            }

    _rewrite_events(tree, forge)
    with pytest.raises(ValueError, match="incorrect observation terminal"):
        verify_run(tree.run_dir)


def test_strict_replay_rejects_tampered_preparation_bundle(tmp_path: Path) -> None:
    provider = StubProvider("tamper")
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="tamper")
    result = tree.request_verification(_claim(), resource_id="tamper")
    assert result.verification_id is not None
    tree.cancel(result.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["verified"] is True

    event_path = next(tree.run_dir.glob("events-*.jsonl"))
    lines = event_path.read_text(encoding="utf-8").splitlines()
    rewritten: list[str] = []
    for line in lines:
        event = json.loads(line)
        if event["type"] == "verification_prepared":
            event["payload"]["plan"]["metadata"]["tampered"] = True
        rewritten.append(json.dumps(event, sort_keys=True, separators=(",", ":")))
    event_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="plan digest mismatch"):
        verify_run(tree.run_dir)


def test_strict_replay_recompiles_the_persisted_plan(tmp_path: Path) -> None:
    provider = StubProvider("lowering-tamper")
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="lowering-tamper")
    result = tree.request_verification(_claim(), resource_id=provider.resource_id)
    assert result.verification_id is not None
    tree.cancel(result.verification_id)
    tree.finish()

    event_path = next(tree.run_dir.glob("events-*.jsonl"))
    rewritten: list[str] = []
    for line in event_path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["type"] == "verification_prepared":
            compiled = event["payload"]["compiled"]
            compiled["verification"]["design_id"] = "forged-design"
            unsigned = {
                key: value for key, value in compiled.items() if key != "compilation_digest"
            }
            digest = canonical_digest(unsigned)
            compiled["compilation_digest"] = digest
            event["payload"]["binding"]["compilation_digest"] = digest
        rewritten.append(json.dumps(event, sort_keys=True, separators=(",", ":")))
    event_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="compiled verification mismatch"):
        verify_run(tree.run_dir)


def test_e_lond_uses_only_previously_closed_supports(tmp_path: Path) -> None:
    first_provider = StubProvider("first", (1.0,) * 20, maximum_observations=20)
    second_provider = StubProvider("second", (), maximum_observations=5)
    procedure = ELOND(alpha=0.5)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[first_provider, second_provider],
        run_id="e-lond",
        procedure=procedure,
        compiler_policy=_grid_policy(),
    )

    first = tree.request_verification(_claim(), resource_id="first")
    second = tree.request_verification(_claim(boundary=0.6), resource_id="second")
    assert first.verification_id is not None
    assert second.verification_id is not None
    first_active = tree.activate(first.verification_id)
    assert first_active.allocated_alpha == pytest.approx(procedure.allocation(1, 0))
    assert tree.collect(first.verification_id).state is VerificationState.SUPPORTED

    second_active = tree.activate(second.verification_id)
    assert second_active.allocated_alpha == pytest.approx(procedure.allocation(2, 1))
    assert second_active.allocated_alpha > procedure.allocation(2, 0)
    tree.collect(second.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["supports"] == 1


def test_async_registration_freezes_alpha_from_completed_supports_only(
    tmp_path: Path,
) -> None:
    """Concurrent registrations must not credit pending claims as discoveries."""

    providers = [
        StubProvider("async-a", (1.0,) * 20, maximum_observations=20),
        StubProvider("async-b", (0.5, 0.5), maximum_observations=2),
        StubProvider("async-c", (), maximum_observations=5),
    ]
    procedure = ELOND(alpha=0.5)
    tree = EvidenceTree.create(
        tmp_path,
        providers=providers,
        run_id="async-e-lond",
        procedure=procedure,
        compiler_policy=_grid_policy(),
    )
    first = tree.request_verification(_claim(boundary=0.1), resource_id="async-a")
    second = tree.request_verification(_claim(boundary=0.2), resource_id="async-b")
    third = tree.request_verification(_claim(boundary=0.3), resource_id="async-c")
    assert first.ok and second.ok and third.ok

    # Both register before any claim completes: K = 0 for each.
    first_active = tree.activate(first.verification_id)
    second_active = tree.activate(second.verification_id)
    assert first_active.allocated_alpha == pytest.approx(procedure.allocation(1, 0))
    assert second_active.allocated_alpha == pytest.approx(procedure.allocation(2, 0))

    # Interleaved collection: the pending first claim earns nobody credit.
    partial = tree.collect(second.verification_id, max_observations=1)
    assert partial.state is VerificationState.ACTIVE
    assert partial.observations == 1
    assert tree.collect(first.verification_id).state is VerificationState.SUPPORTED

    # The third claim registers after one completed discovery: K = 1.
    third_active = tree.activate(third.verification_id)
    assert third_active.allocated_alpha == pytest.approx(procedure.allocation(3, 1))

    assert (
        tree.collect(second.verification_id).state is VerificationState.INCONCLUSIVE
    )
    assert tree.collect(third.verification_id).state is VerificationState.INCONCLUSIVE
    tree.finish()
    report = verify_run(tree.run_dir)
    assert report["supports"] == 1
    assert report["claims"] == 3


def test_replication_extends_the_claim_e_process_until_support(
    tmp_path: Path,
) -> None:
    """Two resources that individually fall short combine into one discovery."""

    first = StubProvider("shard-a", (1.0, 1.0), maximum_observations=2)
    second = StubProvider("shard-b", (1.0,) * 20, maximum_observations=20)
    procedure = AlphaSpendingFWER(0.05)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[first, second],
        run_id="replication",
        procedure=procedure,
        compiler_policy=_grid_policy(),
    )
    first_result = tree.request_verification(_claim(), resource_id="shard-a")
    assert first_result.verification_id is not None
    tree.activate(first_result.verification_id)
    first_status = tree.collect(first_result.verification_id)
    assert first_status.state is VerificationState.INCONCLUSIVE
    assert first_status.log_e_value > 0.0

    second_result = tree.request_verification(_claim(), resource_id="shard-b")
    assert second_result.verification_id is not None
    second_active = tree.activate(second_result.verification_id)
    assert second_active.claim_index == first_status.claim_index
    assert second_active.allocated_alpha == first_status.allocated_alpha
    assert second_active.claim_log_e_baseline == pytest.approx(
        first_status.log_e_value
    )

    final = tree.collect(second_result.verification_id)
    assert final.state is VerificationState.SUPPORTED
    # The replication needed fewer of its own observations than a fresh claim.
    assert final.claim_log_e_baseline + final.log_e_value >= final.log_threshold
    assert final.log_e_value < final.log_threshold

    family = tree.claims()
    assert len(family) == 1
    assert family[0].supported
    assert family[0].verification_ids == (
        first_result.verification_id,
        second_result.verification_id,
    )
    tree.finish()
    report = verify_run(tree.run_dir)
    assert report["supports"] == 1
    assert report["claims"] == 1
    assert report["verifications"] == 2


def test_supported_claims_cannot_be_retested(tmp_path: Path) -> None:
    winner = StubProvider("winner", (1.0,) * 20, maximum_observations=20)
    retry = StubProvider("retry-resource", (1.0,) * 5, maximum_observations=5)
    early = StubProvider("early", (1.0,) * 5, maximum_observations=5)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[winner, retry, early],
        run_id="no-retesting",
        procedure=AlphaSpendingFWER(0.5),
        compiler_policy=_grid_policy(),
    )
    # A verification prepared before support must be refused at activation.
    prepared_early = tree.request_verification(_claim(), resource_id="early")
    assert prepared_early.ok

    result = tree.request_verification(_claim(), resource_id="winner")
    assert result.verification_id is not None
    tree.activate(result.verification_id)
    assert tree.collect(result.verification_id).state is VerificationState.SUPPORTED

    blocked = tree.request_verification(_claim(), resource_id="retry-resource")
    assert not blocked.ok
    assert [item.code for item in blocked.diagnostics] == ["claim_already_supported"]

    with pytest.raises(ValueError, match="already a supported discovery"):
        tree.activate(prepared_early.verification_id)
    tree.cancel(prepared_early.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["supports"] == 1


def test_signed_zero_boundaries_do_not_split_a_claim(tmp_path: Path) -> None:
    """-0.0 and 0.0 must be one hypothesis, not two multiplicity units."""

    def zero_claim(boundary: float) -> Claim:
        return Claim(
            statement="The mean score exceeds zero.",
            population="held-out evaluation units",
            endpoint="score",
            estimand="mean",
            hypothesis=OneSidedHypothesis(direction="greater", null_boundary=boundary),
        )

    positive = zero_claim(0.0)
    negative = zero_claim(-0.0)
    assert positive.scientific_digest() == negative.scientific_digest()
    assert positive.to_dict()["hypothesis"] == negative.to_dict()["hypothesis"]

    winner = StubProvider(
        "zero-a", (1.0,) * 20, maximum_observations=20, bounds=(-1.0, 1.0)
    )
    twin = StubProvider(
        "zero-b", (1.0,) * 5, maximum_observations=5, bounds=(-1.0, 1.0)
    )
    tree = EvidenceTree.create(
        tmp_path,
        providers=[winner, twin],
        run_id="signed-zero",
        procedure=AlphaSpendingFWER(0.5),
        compiler_policy=_grid_policy(),
    )
    result = tree.request_verification(positive, resource_id="zero-a")
    assert result.verification_id is not None
    tree.activate(result.verification_id)
    assert tree.collect(result.verification_id).state is VerificationState.SUPPORTED

    blocked = tree.request_verification(negative, resource_id="zero-b")
    assert not blocked.ok
    assert [item.code for item in blocked.diagnostics] == ["claim_already_supported"]


def test_supported_claim_blocks_even_the_idempotent_re_request(tmp_path: Path) -> None:
    provider = StubProvider("idempotent-support", (1.0,) * 20, maximum_observations=20)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[provider],
        run_id="idempotent-support",
        procedure=AlphaSpendingFWER(0.5),
        compiler_policy=_grid_policy(),
    )
    result = tree.request_verification(_claim(), resource_id=provider.resource_id)
    assert result.verification_id is not None
    tree.activate(result.verification_id)
    assert tree.collect(result.verification_id).state is VerificationState.SUPPORTED

    repeated = tree.request_verification(_claim(), resource_id=provider.resource_id)
    assert not repeated.ok
    assert repeated.verification_id is None
    assert [item.code for item in repeated.diagnostics] == ["claim_already_supported"]


def test_interrupt_after_durable_append_forces_recovery_not_divergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupt the process survives must not let a retry poison the ledger."""

    provider = StubProvider("interrupted", (0.5,), maximum_observations=5)
    tree = EvidenceTree.create(tmp_path, providers=[provider], run_id="interrupted")
    result = tree.request_verification(_claim(), resource_id=provider.resource_id)
    assert result.verification_id is not None

    original_append = tree._writer.append
    interrupted_once = False

    def interrupt_after_append(event_type: str, payload: dict[str, object]):
        nonlocal interrupted_once
        event = original_append(event_type, payload)
        if event_type == "verification_activated" and not interrupted_once:
            interrupted_once = True
            raise KeyboardInterrupt
        return event

    monkeypatch.setattr(tree._writer, "append", interrupt_after_append)
    with pytest.raises(KeyboardInterrupt):
        tree.activate(result.verification_id)

    # The ledger holds the activation but memory never applied it: every
    # subsequent call must demand recovery instead of appending a
    # contradictory second activation.
    with pytest.raises(RuntimeError, match="recover and resume"):
        tree.activate(result.verification_id)
    with pytest.raises(RuntimeError, match="recover and resume"):
        tree.status(result.verification_id)
    events = read_events(tree.run_dir)
    assert [event.type for event in events].count("verification_activated") == 1

    tree.close()
    resumed = EvidenceTree.resume(tree.run_dir, providers=[provider])
    status = resumed.status(result.verification_id)
    assert status.state is VerificationState.ACTIVE
    final = resumed.collect(result.verification_id)
    assert final.state is VerificationState.INCONCLUSIVE
    resumed.finish()
    assert verify_run(tree.run_dir)["verified"] is True


def test_one_active_verification_per_claim(tmp_path: Path) -> None:
    first = StubProvider("per-claim-a", (0.5,), maximum_observations=5)
    second = StubProvider("per-claim-b", (0.5,), maximum_observations=5)
    tree = EvidenceTree.create(
        tmp_path,
        providers=[first, second],
        run_id="per-claim",
        compiler_policy=_grid_policy(),
    )
    first_result = tree.request_verification(_claim(), resource_id="per-claim-a")
    second_result = tree.request_verification(_claim(), resource_id="per-claim-b")
    assert first_result.ok and second_result.ok
    tree.activate(first_result.verification_id)
    with pytest.raises(RuntimeError, match="already .*active for this claim"):
        tree.activate(second_result.verification_id)
    tree.collect(first_result.verification_id)
    activated = tree.activate(second_result.verification_id)
    assert activated.state is VerificationState.ACTIVE
    tree.collect(second_result.verification_id)
    tree.finish()
    assert verify_run(tree.run_dir)["claims"] == 1


def test_resume_restores_concurrent_actives_and_claim_family(tmp_path: Path) -> None:
    slow = InterruptibleProvider("resume-slow", (0.5, 0.5, 0.5), maximum_observations=3)
    other = StubProvider("resume-other", (1.0,) * 20, maximum_observations=20)
    slow.fail_after = 1
    tree = EvidenceTree.create(
        tmp_path,
        providers=[slow, other],
        run_id="resume-async",
        procedure=ELOND(0.5),
        compiler_policy=_grid_policy(),
    )
    slow_result = tree.request_verification(
        _claim(boundary=0.4), resource_id="resume-slow"
    )
    other_result = tree.request_verification(
        _claim(boundary=0.3), resource_id="resume-other"
    )
    assert slow_result.ok and other_result.ok
    tree.activate(slow_result.verification_id)
    tree.activate(other_result.verification_id)
    with pytest.raises(RuntimeError, match="provider interruption"):
        tree.collect(slow_result.verification_id)
    tree.close()

    slow.fail_after = None
    resumed = EvidenceTree.resume(tree.run_dir, providers=[slow, other])
    family = {status.claim_digest: status for status in resumed.claims()}
    assert len(family) == 2
    slow_status = resumed.status(slow_result.verification_id)
    assert slow_status.state is VerificationState.ACTIVE
    assert slow_status.observations == 1
    assert resumed.collect(other_result.verification_id).state is (
        VerificationState.SUPPORTED
    )
    final = resumed.collect(slow_result.verification_id)
    assert final.state is VerificationState.INCONCLUSIVE
    resumed.finish()
    report = verify_run(tree.run_dir)
    assert report["claims"] == 2
    assert report["supports"] == 1
