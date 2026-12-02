"""Tests for the live-training HPO example."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from evidence_tree.compiler import compile_verification
from evidence_tree.ir import CompileRequest, CompilerPolicy
from evidence_tree.replay import verify_run
from examples.hpo_mlp import demo, mlp, oracle, provider, space

DATA_PRESENT = (mlp.DATA_DIR / "iris.data").exists()
needs_data = pytest.mark.skipif(not DATA_PRESENT, reason="run examples/hpo_mlp/fetch.py")


def test_space_codec_roundtrip_and_neighbors() -> None:
    assert space.SPACE_SIZE == 6 * 7 * 4 * 5
    for code in range(space.SPACE_SIZE):
        assert space.encode(space.decode(code)) == code
        nbrs = space.neighbors(code)
        assert 4 <= len(nbrs) <= 8
        assert code not in nbrs
        for other in nbrs:
            assert code in space.neighbors(other)
            differing = sum(
                a != b for a, b in zip(space.decode(code), space.decode(other), strict=True)
            )
            assert differing == 1


@needs_data
def test_accuracy_is_deterministic_bounded_and_seed_sensitive() -> None:
    dataset = mlp.load("iris")
    best = space.encode((2, 5, 2, 2))  # width 4, lr 1.0, 100 epochs, wd 1e-3
    first = mlp.accuracy(dataset, best, 12345)
    assert first == mlp.accuracy(dataset, best, 12345)
    assert 0.0 <= first <= 1.0
    assert first > 0.85
    values = {mlp.accuracy(dataset, best, seed) for seed in range(20)}
    assert len(values) > 1


@needs_data
def test_diverging_configuration_still_returns_a_bounded_accuracy() -> None:
    dataset = mlp.load("iris")
    wild = space.encode((5, 6, 3, 0))  # width 32, lr 3.0, 300 epochs, no decay
    value = mlp.accuracy(dataset, wild, 7)
    assert 0.0 <= value <= 1.0


@needs_data
def test_provider_stream_is_idempotent_and_within_bounds() -> None:
    slot = provider.LiveTrainingProvider("iris", 3, 0)
    incumbent, candidate = space.encode((0, 0, 0, 0)), space.encode((1, 0, 0, 0))
    claim = demo.make_claim("iris", incumbent, candidate, 5, 0.05)
    plan = slot.prepare(claim)
    assert plan.protocol.maximum_observations == 5
    compiled = compile_verification(
        CompileRequest(claim, plan.measurement_contract, plan.protocol),
        policy=CompilerPolicy(),
    )
    assert compiled.ok, compiled.to_dict()
    assert compiled.artifact is not None
    assert (
        compiled.artifact.eprocess.to_dict()
        == demo.eprocess_ir("adaptive_betting_v1").to_dict()
    )
    binding = provider.ResourceBinding(
        run_id="run",
        verification_id="v",
        provider_id=slot.provider_id,
        resource_id=slot.resource_id,
        plan_digest="0" * 64,
        compilation_digest="1" * 64,
    )
    slot.reserve(binding)
    first = [obs.to_dict() for obs in slot.stream(binding)]
    second = [obs.to_dict() for obs in slot.stream(binding)]
    assert first == second
    assert [obs["position"] for obs in first] == [1, 2, 3, 4, 5]
    assert all(provider.BOUNDS[0] <= obs["value"] <= provider.BOUNDS[1] for obs in first)
    with pytest.raises(RuntimeError):
        slot.reserve(
            provider.ResourceBinding(
                run_id="run",
                verification_id="w",
                provider_id=slot.provider_id,
                resource_id=slot.resource_id,
                plan_digest="0" * 64,
                compilation_digest="1" * 64,
            )
        )


def test_streams_use_disjoint_seeds() -> None:
    seeds = {
        provider.observation_seed(ns, 1, "iris", stream, i)
        for ns in (provider.TAPE_NAMESPACE, provider.ORACLE_NAMESPACE)
        for stream in ("start", "pilot-0", "confirm-00", "oracle")
        for i in range(50)
    }
    assert len(seeds) == 2 * 4 * 50


def test_naive_peek_stops_on_a_strong_signal_only() -> None:
    quiet = demo.NaivePeekProcess()
    assert all(quiet.update(0.0) == 0.0 for _ in range(50))
    loud = demo.NaivePeekProcess()
    values = [0.1, 0.12, 0.09, 0.11, 0.1, 0.13, 0.08, 0.1, 0.11]
    assert math.isinf(max(loud.update(v) for v in values))
    pooled = demo.NaivePeekProcess(tuple(values))
    assert pooled.observations == len(values)


@needs_data
def test_short_traced_episode_replays_and_matches_memory_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shrink(monkeypatch)
    traced = demo.run_episode("iris", "adaptive_fwer", 5, logdir=tmp_path)
    memory = demo.run_episode("iris", "adaptive_fwer", 5)
    assert traced.claims, "the episode should claim at least once"
    assert traced.run_dir is not None
    audit = verify_run(Path(traced.run_dir))
    assert audit["verified"] is True
    assert [(c.observations, c.supported) for c in traced.claims] == [
        (c.observations, c.supported) for c in memory.claims
    ]
    for a, b in zip(traced.claims, memory.claims, strict=True):
        assert math.isclose(a.log_e_value, b.log_e_value, rel_tol=1e-9, abs_tol=1e-9)


SMALL = {
    "CAP": 6,
    "TRAINING_BUDGET": 400,
    "MAX_CLAIMS": 4,
    "MIN_CLAIM_CAP": 4,
    "PILOT_DRAWS": 2,
    "TOP_K": 2,
    "SHA_N": 8,
    "SHA_R0": 1,
    "SHA_RUNGS": 3,
    "SHA_BRACKET_COST": 8 * 1 * 3,
}


def _shrink(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in SMALL.items():
        monkeypatch.setattr(demo, name, value)


@needs_data
@pytest.mark.parametrize("arm", ["pilot_only", "sha", "naive_pooled"])
def test_uncertified_and_naive_arms_respect_the_training_budget(
    arm: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shrink(monkeypatch)
    episode = demo.run_episode("iris", arm, 2)
    assert 0 < episode.trainings <= demo.TRAINING_BUDGET
    assert episode.claims
    if arm == "sha":
        assert episode.reported_accuracy is not None
        assert episode.sha_brackets >= 1
        assert all(c.observations == 0 and c.supported for c in episode.claims)
    if arm == "pilot_only":
        assert all(c.observations == 0 and c.supported for c in episode.claims)
        assert episode.confirmation_samples == 0


@needs_data
def test_sha_certified_traced_episode_replays_and_matches_memory_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shrink(monkeypatch)
    traced = demo.run_episode("iris", "sha_certified", 4, logdir=tmp_path)
    memory = demo.run_episode("iris", "sha_certified", 4)
    assert traced.claims and traced.run_dir is not None
    assert verify_run(Path(traced.run_dir))["verified"] is True
    assert [(c.candidate, c.observations, c.supported) for c in traced.claims] == [
        (c.candidate, c.observations, c.supported) for c in memory.claims
    ]
    assert traced.trainings == memory.trainings <= demo.TRAINING_BUDGET


@needs_data
def test_interrupted_traced_run_is_redone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shrink(monkeypatch)
    first = demo.run_episode("iris", "adaptive_fwer", 6, logdir=tmp_path)
    second = demo.run_episode("iris", "adaptive_fwer", 6, logdir=tmp_path)
    assert first.run_dir == second.run_dir
    assert verify_run(Path(second.run_dir))["verified"] is True


def test_oracle_pair_estimates_the_clipped_estimand() -> None:
    accuracy = np.zeros((space.SPACE_SIZE, 4))
    accuracy[0] = [0.5, 0.5, 0.5, 0.5]
    accuracy[1] = [0.9, 0.55, 0.5, 0.5]  # one clipped difference of 0.4 -> bound
    truth = oracle.Oracle("iris", np.arange(4, dtype=np.uint64), accuracy)
    pair = truth.pair(0, 1)
    assert math.isclose(pair["gap"], (provider.BOUNDS[1] + 0.05) / 4)
    assert math.isclose(pair["unclipped_gap"], (0.4 + 0.05) / 4)
    assert pair["clip_rate"] == 0.25
