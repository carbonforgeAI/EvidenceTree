from __future__ import annotations

import csv
import hashlib
import json
import threading
from pathlib import Path

import pytest

from benchmarks.llmservingsim_discovery.infra.pins import load_pins
from carbonforge_minilab_host.servingsim import provider_v2
from carbonforge_minilab_host.servingsim.claims_v2 import ServingEvidenceTreeFacade
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ArtifactLevel,
    ExecutionPlan,
    ExperimentOutput,
    FileContentAddressedCache,
    PolicyRunOutput,
    ResolvedWorkload,
)
from carbonforge_minilab_host.servingsim.provider_v2 import (
    PROVIDER_CONFIG_VERSION,
    REFERENCE_ROW_VERSION,
    CatalogWorkloadResolver,
    ConfirmationResourceSpec,
    FactorialRound,
    PinnedSimulatorExecutor,
    SealedConfirmationProvider,
    WorkloadSpec,
    build_continuous_lab,
    load_provider_config,
    require_scratch_root,
)
from carbonforge_minilab_host.servingsim.schema import (
    ASTRASIM_CONTAINER_DIGEST,
    LLMSERVINGSIM_COMMIT,
    LLMSERVINGSIM_TAG,
    PublicRunMeasurements,
    ServingPolicyId,
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
)
from evidence_tree import ELOND, EvidenceTree


def _measurements(energy: float, latency: float = 100.0) -> PublicRunMeasurements:
    return PublicRunMeasurements(
        total_energy_j=energy * 64,
        simulated_makespan_s=8.0,
        attempted_requests=64,
        completed_requests=64,
        energy_per_completed_request_j=energy,
        p95_latency_ms=latency,
        p95_ttft_ms=20.0,
        p95_tpot_ms=2.0,
        throughput_requests_per_s=8.0,
    )


def _output(
    policy: ServingPolicyId, energy: float, latency: float = 100.0
) -> PolicyRunOutput:
    return PolicyRunOutput(
        policy,
        _measurements(energy, latency),
        {
            "llmservingsim_tag": LLMSERVINGSIM_TAG,
            "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
            "container_digest": ASTRASIM_CONTAINER_DIGEST,
            "policy_id": policy.value,
            "profile_sha256": {"model": "a" * 64},
        },
    )


def _reference_rows(path: Path) -> None:
    profiles = load_pins()["simulator_inputs"]["provenance_profile_sha256"]
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for context in canonical_factor_grid():
            for policy in ServingPolicyId:
                row = {
                    "schema_version": REFERENCE_ROW_VERSION,
                    "context": context.to_dict(),
                    "policy_id": policy.value,
                    "realization": 0,
                    "measurements": _measurements(100.0).to_dict(),
                    "historical_provenance": {
                        "source_lineage": "v13",
                        "source_run_id": "v13-run",
                        "source_receipt_sha256": "b" * 64,
                        "source_bank_sha256": "c" * 64,
                        "llmservingsim_commit": LLMSERVINGSIM_COMMIT,
                        "container_digest": ASTRASIM_CONTAINER_DIGEST,
                        "profile_sha256": profiles,
                    },
                    "historical_only": True,
                    "confirmation_evidence": False,
                    "generated_by_v2_provider": False,
                }
                output.write(canonical_json(row) + "\n")


def _provider_config(root: Path) -> Path:
    workspace = root / "agent-workspace"
    image = root / "runtime" / "llmservingsim.sif"
    source = root / "runtime" / "source"
    python_deps = root / "runtime" / "python"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"sif")
    source.mkdir()
    python_deps.mkdir()
    reference = root / "reference" / "v13.jsonl"
    reference.parent.mkdir()
    _reference_rows(reference)

    catalog: list[dict[str, object]] = []
    generator_index = 1000

    def add(label: str, context: WorkloadFactors) -> str:
        nonlocal generator_index
        key = f"{label}-{generator_index}"
        catalog.append(
            {
                "workload_key": key,
                "generator_index": generator_index,
                "realization": generator_index,
                "context": context.to_dict(),
            }
        )
        generator_index += 1
        return key

    controlled = [
        {
            "context": context.to_dict(),
            "workload_keys": [add("ctrl", context) for _ in range(8)],
        }
        for context in canonical_factor_grid()
    ]
    exploratory_target = [
        add("target", canonical_factor_grid()[index % 8]) for index in range(8)
    ]
    resources: list[dict[str, object]] = []
    for resource_index in range(4):
        target_schedule = [
            add(f"sealed-target-{resource_index}", context)
            for _ in range(2)
            for context in canonical_factor_grid()
        ]
        rounds = [
            [
                {
                    "context": context.to_dict(),
                    "workload_key": add(
                        f"sealed-factorial-{resource_index}-{round_index}", context
                    ),
                }
                for context in canonical_factor_grid()
            ]
            for round_index in range(8)
        ]
        resources.append(
            {
                "resource_id": f"sealed-{resource_index + 1}",
                "target_schedule": target_schedule,
                "factorial_rounds": rounds,
                "factor_pair_draws": {
                    "prefix_reuse": [0, 1, 2, 3, 0, 1, 2, 3],
                    "arrival_pattern": [0, 1, 2, 3, 0, 1, 2, 3],
                    "request_mix": [0, 1, 2, 3, 0, 1, 2, 3],
                },
            }
        )
    raw = {
        "schema_version": PROVIDER_CONFIG_VERSION,
        "episode_id": "episode-01",
        "run_root": str(root),
        "workspace_root": str(workspace),
        "simulator": {
            "engine": "singularity",
            "image": str(image),
            "source": str(source),
            "python_deps": str(python_deps),
        },
        "workload_catalog": catalog,
        "exploratory": {
            "controlled_schedule": controlled,
            "target_schedule": exploratory_target,
        },
        "confirmation_resources": resources,
        "reference_jsonl": str(reference),
        "quotas": {"experiments": 8, "policy_runs": 16, "claims": 4},
        "evidence": {"procedure": "e_lond", "alpha": 0.05},
        "design_binding": {
            "target_mixture_commitment": "a" * 64,
            "confirmation_schedule_commitment": "b" * 64,
            "oracle_schedule_commitment": "c" * 64,
            "lab_commitment": "d" * 64,
        },
    }
    path = root / "private" / "provider.json"
    path.parent.mkdir()
    path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    return path


def test_strict_config_commits_schedules_reference_and_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    config = load_provider_config(_provider_config(tmp_path))
    assert config.run_root == tmp_path.resolve()
    assert len(config.reference_rows) == 32
    assert set(config.controlled_schedule) == set(canonical_factor_grid())
    assert len(config.confirmation_resources[0].target_schedule) == 16
    assert len(config.confirmation_resources[0].factorial_rounds) == 8
    assert config.workspace_root.is_relative_to(config.run_root)
    with pytest.raises(ValueError, match="HOME"):
        require_scratch_root(str(Path.home() / "forbidden-provider-state"))


def test_resolver_uses_provider_schedule_and_discloses_only_target_context() -> None:
    context = canonical_factor_grid()[3]
    catalog = {
        "controlled-a": WorkloadSpec("controlled-a", 1, 1, context),
        "target-a": WorkloadSpec("target-a", 2, 2, context),
    }
    resolver = CatalogWorkloadResolver(
        catalog,
        {context: ("controlled-a",)},
        ("target-a",),
    )
    from carbonforge_minilab_host.servingsim.instrument_v2 import (
        ExperimentMode,
        ExperimentRequest,
    )

    controlled = ExperimentRequest(
        "controlled",
        ExperimentMode.CONTROLLED,
        (
            ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE,
            ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE,
        ),
        context,
        ArtifactLevel.SUMMARY,
        (),
        "A controlled matched comparison.",
    )
    target = ExperimentRequest(
        "target",
        ExperimentMode.TARGET,
        controlled.policy_ids,
        None,
        ArtifactLevel.SUMMARY,
        (),
        "A target-distribution matched comparison.",
    )
    assert resolver(controlled, 0) == ResolvedWorkload("controlled-a", context, None)
    assert resolver(target, 1) == ResolvedWorkload("target-a", context, "target-0001")
    with pytest.raises(ValueError, match="exhausted"):
        resolver(controlled, 0)


def test_pinned_executor_converts_runner_output_and_request_rows(tmp_path: Path) -> None:
    context = canonical_factor_grid()[0]
    catalog = {"workload-a": WorkloadSpec("workload-a", 17, 3, context)}
    assets = tmp_path / "assets"
    source = assets / "source"
    python_deps = assets / "python"
    source.mkdir(parents=True)
    python_deps.mkdir()
    image = assets / "sim.sif"
    image.write_bytes(b"sif")

    def write_workload(path: Path, _cell: object) -> dict[str, object]:
        path.write_text("{}\n", encoding="utf-8")
        return {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "request_count": 1,
        }

    def run_policy(**kwargs: object) -> dict[str, object]:
        work = kwargs["work"]
        policy = kwargs["policy"]
        assert isinstance(work, Path)
        assert isinstance(policy, dict)
        policy_dir = work / str(policy["id"])
        policy_dir.mkdir()
        with (policy_dir / "requests.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "instance id",
                    "request id",
                    "input",
                    "output",
                    "latency",
                    "TTFT",
                    "TPOT",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "instance id": 0,
                    "request id": 7,
                    "input": 100,
                    "output": 20,
                    "latency": 100_000_000,
                    "TTFT": 20_000_000,
                    "TPOT": 2_000_000,
                }
            )
        return {
            "schema_version": "evidencetree.llmservingsim-policy-result.v1",
            "policy": policy,
            "simulator": {
                "tag": LLMSERVINGSIM_TAG,
                "commit": LLMSERVINGSIM_COMMIT,
                "container_manifest_digest": ASTRASIM_CONTAINER_DIGEST,
            },
            "workload_sha256": kwargs["workload_sha256"],
            "command": [],
            "metrics": {
                "completed_requests": 1,
                "total_energy_j": 10.0,
                "energy_per_request_j": 10.0,
                "simulated_makespan_s": 2.0,
                "throughput_requests_per_s": 0.5,
                "p95_latency_ms": 100.0,
                "p95_ttft_ms": 20.0,
                "p95_tpot_ms": 2.0,
            },
            "artifacts": {},
        }

    executor = PinnedSimulatorExecutor(
        run_root=tmp_path,
        engine="singularity",
        image=image,
        source=source,
        python_deps=python_deps,
        catalog=catalog,
        run_policy_fn=run_policy,
        write_workload_fn=write_workload,
        verify_runtime=False,
    )
    policies = (
        ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE,
        ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE,
    )
    plan = ExecutionPlan(
        "a" * 64,
        executor.simulator_fingerprint,
        ResolvedWorkload("workload-a", context, None),
        policies,
        ArtifactLevel.PER_REQUEST,
    )
    output = executor.execute(plan, threading.Event()).validated_for(plan)
    assert tuple(item.policy_id for item in output.policy_runs) == policies
    assert output.policy_runs[0].per_request[0] == {
        "request_id": "request-0-7",
        "completed": True,
        "input_tokens": 100,
        "output_tokens": 20,
        "latency_ms": 100.0,
        "ttft_ms": 20.0,
        "tpot_ms": 2.0,
    }


class _ScientificExecutor:
    simulator_fingerprint = "test-pinned-simulator"

    def __init__(self, catalog: dict[str, WorkloadSpec]):
        self.catalog = catalog
        self.calls = 0

    def execute(
        self, plan: ExecutionPlan, _cancel: threading.Event
    ) -> ExperimentOutput:
        self.calls += 1
        context = self.catalog[plan.workload.private_workload_key].context
        runs: list[PolicyRunOutput] = []
        for policy in plan.policy_ids:
            cache_on = "cache_on" in policy.value
            if cache_on and context.prefix_reuse.value == "high":
                energy, latency = 90.0, 102.0
            else:
                energy, latency = 100.0, 100.0
            runs.append(_output(policy, energy, latency))
        return ExperimentOutput(tuple(runs))


def _sealed_fixture(tmp_path: Path) -> tuple[
    ConfirmationResourceSpec,
    dict[str, WorkloadSpec],
    _ScientificExecutor,
]:
    catalog: dict[str, WorkloadSpec] = {}
    target: list[str] = []
    for repeat in range(2):
        for index, context in enumerate(canonical_factor_grid()):
            key = f"target-{repeat}-{index}"
            catalog[key] = WorkloadSpec(key, 100 + repeat * 8 + index, repeat, context)
            target.append(key)
    rounds: list[FactorialRound] = []
    for repeat in range(8):
        mapping: dict[WorkloadFactors, str] = {}
        for index, context in enumerate(canonical_factor_grid()):
            key = f"factorial-{repeat}-{index}"
            catalog[key] = WorkloadSpec(key, 1000 + repeat * 8 + index, repeat, context)
            mapping[context] = key
        rounds.append(FactorialRound(mapping))
    spec = ConfirmationResourceSpec(
        "sealed-test",
        tuple(target),
        tuple(rounds),
        {
            "prefix_reuse": (0, 1, 2, 3, 0, 1, 2, 3),
            "arrival_pattern": (0, 1, 2, 3, 0, 1, 2, 3),
            "request_mix": (0, 1, 2, 3, 0, 1, 2, 3),
        },
    )
    return spec, catalog, _ScientificExecutor(catalog)


def test_sealed_provider_streams_scalar_interactions_and_resumes(
    tmp_path: Path,
) -> None:
    spec, catalog, executor = _sealed_fixture(tmp_path)
    provider = SealedConfirmationProvider(
        spec=spec,
        catalog=catalog,
        executor=executor,  # type: ignore[arg-type]
        cache=FileContentAddressedCache(tmp_path / "sealed-cache"),
        state_root=tmp_path / "sealed-state",
    )
    tree = EvidenceTree.create(
        tmp_path / "runs",
        providers=[provider],
        run_id="sealed-resume",
        procedure=ELOND(0.5),
    )
    facade = ServingEvidenceTreeFacade(tree, max_claims=1)
    claim = {
        "claim_type": "factor_interaction",
        "factor": "prefix_reuse",
        "favored_level": "high",
        "reference_level": "none",
        "candidate_policy_id": "cache_on_batch_conservative",
        "baseline_policy_id": "cache_off_batch_conservative",
    }
    registered = facade.register_serving_claim(claim, ["experiment-0001"])
    assert registered["ok"] is True
    first = facade.advance_claim(registered["claim_id"], max_observations=1)
    assert first["observations"] == 1
    tree.close()

    replacement = SealedConfirmationProvider(
        spec=spec,
        catalog=catalog,
        executor=executor,  # type: ignore[arg-type]
        cache=FileContentAddressedCache(tmp_path / "sealed-cache"),
        state_root=tmp_path / "sealed-state",
    )
    resumed = EvidenceTree.resume(
        tmp_path / "runs" / "sealed-resume", providers=[replacement]
    )
    resumed_facade = ServingEvidenceTreeFacade(resumed, max_claims=1)
    second = resumed_facade.advance_claim(registered["claim_id"], max_observations=1)
    assert second["observations"] == 2
    sealed = (tmp_path / "sealed-state/observations/sealed-test.jsonl").read_text()
    assert "prefix_reuse" not in sealed
    assert "cache_on" not in sealed
    assert '"value":1.0' in sealed
    resumed.close()


def test_factory_assembles_one_bridge_with_all_state_under_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    config_path = _provider_config(tmp_path)
    parsed = load_provider_config(config_path)

    class FactoryExecutor(_ScientificExecutor):
        def __init__(self, **_kwargs: object):
            super().__init__(dict(parsed.catalog))

    monkeypatch.setattr(
        "carbonforge_minilab_host.servingsim.provider_v2.PinnedSimulatorExecutor",
        FactoryExecutor,
    )
    facades = build_continuous_lab(config_path)
    status = facades.instrument.get_lab_status()
    assert status["ok"] is True
    assert status["episode_id"] == "episode-01"
    assert facades.evidence.list_claims()["remaining_claim_slots"] == 4
    assert facades.lab_commitment == "d" * 64
    rejected = facades.evidence.register_serving_claim(
        {
            "claim_type": "factor_interaction",
            "factor": "prefix_reuse",
            "favored_level": "high",
            "reference_level": "none",
            "candidate_policy_id": "cache_on_batch_conservative",
            "baseline_policy_id": "cache_off_batch_conservative",
        },
        ["experiment-9999"],
    )
    assert rejected["ok"] is False
    assert "unknown experiment" in rejected["error"]["message"]
    assert (tmp_path / "provider-state/evidence-tree/episode-01").is_dir()
    assert facades.close is not None
    facades.close()


def _sealed_fakes():
    def write_workload(path: Path, _cell: object) -> dict[str, object]:
        path.write_text("{}\n", encoding="utf-8")
        return {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "request_count": 1,
        }

    def run_policy(**kwargs: object) -> dict[str, object]:
        work = kwargs["work"]
        policy = kwargs["policy"]
        assert isinstance(work, Path)
        assert isinstance(policy, dict)
        policy_dir = work / str(policy["id"])
        policy_dir.mkdir()
        with (policy_dir / "requests.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "instance id",
                    "request id",
                    "input",
                    "output",
                    "latency",
                    "TTFT",
                    "TPOT",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "instance id": 0,
                    "request id": 7,
                    "input": 100,
                    "output": 20,
                    "latency": 100_000_000,
                    "TTFT": 20_000_000,
                    "TPOT": 2_000_000,
                }
            )
        return {
            "schema_version": "evidencetree.llmservingsim-policy-result.v1",
            "policy": policy,
            "simulator": {
                "tag": LLMSERVINGSIM_TAG,
                "commit": LLMSERVINGSIM_COMMIT,
                "container_manifest_digest": ASTRASIM_CONTAINER_DIGEST,
            },
            "workload_sha256": kwargs["workload_sha256"],
            "command": [],
            "metrics": {
                "completed_requests": 1,
                "total_energy_j": 10.0,
                "energy_per_request_j": 10.0,
                "simulated_makespan_s": 2.0,
                "throughput_requests_per_s": 0.5,
                "p95_latency_ms": 100.0,
                "p95_ttft_ms": 20.0,
                "p95_tpot_ms": 2.0,
            },
            "artifacts": {},
        }

    return write_workload, run_policy


def _sealed_spec(tmp_path: Path) -> dict[str, object]:
    context = canonical_factor_grid()[0]
    workload = WorkloadSpec("workload-a", 17, 3, context)
    # A second catalog entry recreates the production condition: the executor
    # fingerprint embeds the FULL catalog hash, so the child must rebuild the
    # parent catalog exactly, not a one-entry slice of it.
    sibling = WorkloadSpec("workload-b", 18, 4, canonical_factor_grid()[1])
    assets = tmp_path / "assets"
    (assets / "source").mkdir(parents=True)
    (assets / "python").mkdir()
    (assets / "sim.sif").write_bytes(b"sif")
    write_workload, run_policy = _sealed_fakes()
    probe = PinnedSimulatorExecutor(
        run_root=tmp_path,
        engine="singularity",
        image=assets / "sim.sif",
        source=assets / "source",
        python_deps=assets / "python",
        catalog={workload.workload_key: workload, sibling.workload_key: sibling},
        run_policy_fn=run_policy,
        write_workload_fn=write_workload,
        verify_runtime=False,
    )
    policies = (
        ServingPolicyId.CACHE_OFF_BATCH_CONSERVATIVE,
        ServingPolicyId.CACHE_ON_BATCH_CONSERVATIVE,
    )
    plan = provider_v2._plan(probe.simulator_fingerprint, workload, policies)
    return {
        "run_root": str(tmp_path),
        "engine": "singularity",
        "image": str(assets / "sim.sif"),
        "source": str(assets / "source"),
        "python_deps": str(assets / "python"),
        "simulator_fingerprint": probe.simulator_fingerprint,
        "catalog": {
            workload.workload_key: {
                "workload_key": workload.workload_key,
                "generator_index": workload.generator_index,
                "realization": workload.realization,
                "context": context.to_dict(),
            },
            sibling.workload_key: {
                "workload_key": sibling.workload_key,
                "generator_index": sibling.generator_index,
                "realization": sibling.realization,
                "context": sibling.context.to_dict(),
            },
        },
        "workload_key": workload.workload_key,
        "policy_ids": [item.value for item in policies],
        "expected_plan_sha256": plan.plan_sha256,
        "verify_runtime": False,
    }


def test_sealed_execution_spec_round_trips_validated_output(tmp_path: Path) -> None:
    spec = _sealed_spec(tmp_path)
    write_workload, run_policy = _sealed_fakes()
    payload = provider_v2.run_sealed_execution_spec(
        spec, run_policy_fn=run_policy, write_workload_fn=write_workload
    )
    workload = WorkloadSpec.from_dict(spec["catalog"][str(spec["workload_key"])])
    plan = provider_v2._plan(
        str(spec["simulator_fingerprint"]),
        workload,
        tuple(ServingPolicyId(item) for item in spec["policy_ids"]),
    )
    output = ExperimentOutput.from_cache_bytes(payload).validated_for(plan)
    assert {item.policy_id for item in output.policy_runs} == set(plan.policy_ids)


def test_sealed_execution_spec_rejects_a_plan_digest_mismatch(tmp_path: Path) -> None:
    spec = _sealed_spec(tmp_path)
    spec["expected_plan_sha256"] = "b" * 64
    write_workload, run_policy = _sealed_fakes()
    with pytest.raises(ValueError, match="different execution plan"):
        provider_v2.run_sealed_execution_spec(
            spec, run_policy_fn=run_policy, write_workload_fn=write_workload
        )


def _bounded_provider(tmp_path: Path):
    spec = _sealed_spec(tmp_path)
    workload = WorkloadSpec.from_dict(spec["catalog"][str(spec["workload_key"])])
    write_workload, run_policy = _sealed_fakes()
    executor = PinnedSimulatorExecutor(
        run_root=tmp_path,
        engine="singularity",
        image=Path(str(spec["image"])),
        source=Path(str(spec["source"])),
        python_deps=Path(str(spec["python_deps"])),
        catalog={workload.workload_key: workload},
        run_policy_fn=run_policy,
        write_workload_fn=write_workload,
        verify_runtime=False,
    )
    provider = object.__new__(provider_v2.SealedConfirmationProvider)
    provider.executor = executor
    plan = provider_v2._plan(
        executor.simulator_fingerprint,
        workload,
        tuple(ServingPolicyId(item) for item in spec["policy_ids"]),
    )
    return provider, plan, workload


def test_bounded_sealed_execute_kills_and_reports_a_hung_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, plan, workload = _bounded_provider(tmp_path)
    provider.sealed_child_command = ["/bin/sh", "-c", "sleep 30", "sh"]
    monkeypatch.setattr(provider_v2, "SEALED_EXECUTION_TIMEOUT_SECONDS", 1)
    with pytest.raises(RuntimeError, match="may be retried"):
        provider._bounded_sealed_execute(plan, workload)


def test_bounded_sealed_execute_surfaces_a_failed_child(
    tmp_path: Path,
) -> None:
    provider, plan, workload = _bounded_provider(tmp_path)
    provider.sealed_child_command = [
        "/bin/sh",
        "-c",
        "echo sealed-child-boom >&2; exit 3",
        "sh",
    ]
    with pytest.raises(RuntimeError, match="exit 3"):
        provider._bounded_sealed_execute(plan, workload)


def test_bounded_sealed_execute_returns_child_payload(tmp_path: Path) -> None:
    provider, plan, workload = _bounded_provider(tmp_path)
    spec = _sealed_spec(tmp_path / "spec-src")
    write_workload, run_policy = _sealed_fakes()
    payload = provider_v2.run_sealed_execution_spec(
        {**spec, "run_root": str(tmp_path / "child-root")},
        run_policy_fn=run_policy,
        write_workload_fn=write_workload,
    )
    payload_path = tmp_path / "payload.bin"
    payload_path.write_bytes(payload)
    provider.sealed_child_command = [
        "/bin/sh",
        "-c",
        f'cp "{payload_path}" "$4"',
        "sh",
    ]
    output = provider._bounded_sealed_execute(plan, workload).validated_for(plan)
    assert {item.policy_id for item in output.policy_runs} == set(plan.policy_ids)
