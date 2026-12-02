"""Audited hyperparameter search with live training.

Two explorers share one confirmation path and one training-run budget.

* **Best-first local search** pilots one-step edits of the incumbent with a
  few paired draws and proposes the best as improvement claims.
* **Successive halving (SHA)** samples configurations, halves the pool on
  fresh seeds rung after rung, and proposes its winners as claims.

Each improvement claim ("the candidate's expected clipped paired
validation-accuracy advantage over the incumbent exceeds DELTA") is either
confirmed prospectively by EvidenceTree on a live-training stream owned by
``provider.LiveTrainingProvider`` (certified arms), tested with a naive
repeated z-test (naive arms), or accepted on the exploration evidence alone
(uncertified ablations). Every observation is a fresh pair of training runs;
no accuracy is tabulated. Ground truth is scored afterwards from ``oracle.py``
on a disjoint seed namespace and never enters the policy.

The verifiable arms can run through the service (``--logdir``) and pass a
strict replay audit; the fast memory lane reproduces the same arithmetic for
the sweep and is cross-checked against the traced ledger.

Usage:
    python demo.py --dataset iris --arm adaptive_fwer --seed 1
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import mlp, provider, space
except ImportError:  # direct script execution
    import mlp
    import provider
    import space

from evidence_tree import ELOND, AlphaSpendingFWER, Claim, EvidenceTree, OneSidedHypothesis
from evidence_tree.ir import CompilerPolicy, EProcessIR
from evidence_tree.models import VerificationState
from evidence_tree.replay import verify_run
from evidence_tree.stats import AFFINE_NORMALIZATION_V1, instantiate_eprocess

ALPHA = 0.05
DELTA = 0.01  # superiority margin, accuracy points / 100
BOUNDS = provider.BOUNDS
TRAINING_BUDGET = 4800  # training runs per episode, every arm
CAP = 256  # confirmation observations per claim
PILOT_DRAWS = 8  # paired pilot observations per neighbor
TOP_K = 3  # claims per local-search expansion
MAX_CLAIMS = 32  # provider slots per episode
MIN_CLAIM_CAP = 32  # stop claiming when the affordable cap drops below
NAIVE_WARMUP = 8
SHA_N = 64  # configurations sampled per SHA bracket
SHA_R0 = 2  # seeds per configuration at rung 0
SHA_ETA = 2
SHA_RUNGS = int(math.log(SHA_N, SHA_ETA))  # 6 halvings: 64 -> 1
SHA_BRACKET_COST = SHA_N * SHA_R0 * SHA_RUNGS  # 768 trainings
SHA_EXPLORE_SHARE = 0.5  # exploration share of the budget for sha_certified


@dataclass(frozen=True)
class Arm:
    name: str
    explorer: str  # "local" or "sha"
    decision: str  # "certified", "naive", "naive_pooled", "uncertified"
    backend: str = "adaptive_betting_v1"
    procedure_name: str = "fwer"

    @property
    def verifiable(self) -> bool:
        return self.decision == "certified"

    def procedure(self) -> Any:
        if self.procedure_name == "fwer":
            return AlphaSpendingFWER(ALPHA)
        if self.procedure_name == "e_lond":
            return ELOND(ALPHA)
        return _PerClaim(ALPHA)


@dataclass(frozen=True)
class _PerClaim:
    alpha: float

    def allocation(self, index: int, prior_supports: int = 0) -> float:
        del index, prior_supports
        return self.alpha


ARMS = {
    arm.name: arm
    for arm in (
        Arm("adaptive_fwer", "local", "certified", "adaptive_betting_v1", "fwer"),
        Arm("grid_fwer", "local", "certified", "grid_mixture_v1", "fwer"),
        Arm("adaptive_elond", "local", "certified", "adaptive_betting_v1", "e_lond"),
        Arm("naive_peek", "local", "naive", procedure_name="per_claim"),
        Arm("naive_pooled", "local", "naive_pooled", procedure_name="per_claim"),
        Arm("pilot_only", "local", "uncertified", procedure_name="per_claim"),
        Arm("sha", "sha", "uncertified", procedure_name="per_claim"),
        Arm("sha_certified", "sha", "certified", "adaptive_betting_v1", "fwer"),
    )
}


class NaivePeekProcess:
    """A fixed-sample one-sided z-test recomputed after every observation.

    The optional-stopping analyst: stop the first time the running z statistic
    clears the nominal one-sided critical value. Seeding with the pilot
    observations that selected the claim adds selection bias on top of
    optional stopping. Intentionally not an e-process; ``update`` returns +inf
    on crossing.
    """

    Z_CRITICAL = 1.6449

    def __init__(self, pilot: tuple[float, ...] = ()) -> None:
        self.observations = 0
        self._sum = 0.0
        self._sum_squares = 0.0
        self.log_e_value = 0.0
        for value in pilot:
            self._push(value)

    def _push(self, value: float) -> None:
        self.observations += 1
        self._sum += value
        self._sum_squares += value * value

    def update(self, value: float) -> float:
        self._push(value)
        n = self.observations
        if n < NAIVE_WARMUP:
            return self.log_e_value
        mean = self._sum / n
        variance = max(1e-12, (self._sum_squares - n * mean * mean) / (n - 1))
        z = (mean - DELTA) / math.sqrt(variance / n)
        if z >= self.Z_CRITICAL:
            self.log_e_value = math.inf
        return self.log_e_value


def eprocess_ir(backend: str) -> EProcessIR:
    """The leaf IR the compiler emits for one improvement claim."""

    return EProcessIR(
        kind="bounded_mean",
        backend=backend,
        backend_version=1,
        normalization=AFFINE_NORMALIZATION_V1,
        lower=BOUNDS[0],
        upper=BOUNDS[1],
        configuration=CompilerPolicy(betting_strategy=backend).backend_configuration(),  # type: ignore[arg-type]
        direction="greater",
        null_boundary=DELTA,
    )


def make_claim(
    dataset: str, incumbent: int, candidate: int, cap: int, pilot_mean: float
) -> Claim:
    return Claim(
        statement=(
            f"Configuration {candidate} ({space.config(candidate).describe()}) has an "
            f"expected clipped paired validation-accuracy advantage of more than "
            f"{DELTA:g} over configuration {incumbent} "
            f"({space.config(incumbent).describe()})."
        ),
        population=(
            f"{dataset}: fresh stratified 2:1 train/validation splits with fresh "
            "initializations"
        ),
        endpoint=provider.ENDPOINT,
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="greater", null_boundary=DELTA),
        metadata={
            "incumbent": incumbent,
            "candidate": candidate,
            "cap": cap,
            "pilot_mean": pilot_mean,
        },
    )


@dataclass
class ClaimRecord:
    incumbent: int
    candidate: int
    slot: int
    pilot_mean: float
    cap: int
    claim_index: int | None = None
    observations: int = 0
    supported: bool = False
    log_e_value: float = 0.0
    verification_id: str | None = None


@dataclass
class EpisodeResult:
    dataset: str
    arm: str
    seed: int
    start: int = 0
    claims: list[ClaimRecord] = field(default_factory=list)
    path: list[int] = field(default_factory=list)
    trainings: int = 0
    confirmation_samples: int = 0
    pilot_samples: int = 0
    piloted: int = 0
    sha_brackets: int = 0
    reported_accuracy: float | None = None  # observed mean the explorer would report
    run_id: str | None = None
    run_dir: str | None = None
    seconds: float = 0.0

    @property
    def incumbent(self) -> int:
        return self.path[-1]

    @property
    def discoveries(self) -> int:
        return sum(record.supported for record in self.claims)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "arm": self.arm,
            "seed": self.seed,
            "start": self.start,
            "path": self.path,
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "trainings": self.trainings,
            "confirmation_samples": self.confirmation_samples,
            "pilot_samples": self.pilot_samples,
            "piloted": self.piloted,
            "sha_brackets": self.sha_brackets,
            "reported_accuracy": self.reported_accuracy,
            "discoveries": self.discoveries,
            "seconds": self.seconds,
            "claims": [vars(record) for record in self.claims],
        }


def _seed(episode_seed: int, dataset: str, stream: str, index: int) -> int:
    return provider.observation_seed(
        provider.TAPE_NAMESPACE, episode_seed, dataset, stream, index
    )


def _pilot(
    dataset: mlp.Dataset, seed: int, incumbent: int, candidate: int, edge_index: int
) -> tuple[float, ...]:
    return tuple(
        provider.observe(
            dataset,
            incumbent,
            candidate,
            _seed(seed, dataset.name, f"pilot-{edge_index}", i),
        )
        for i in range(PILOT_DRAWS)
    )


def _confirm_stream(
    dataset: mlp.Dataset, seed: int, slot: int, incumbent: int, candidate: int, cap: int
):
    for position in range(1, cap + 1):
        yield provider.observe(
            dataset,
            incumbent,
            candidate,
            _seed(seed, dataset.name, f"confirm-{slot:02d}", position),
        )


class _Episode:
    """Shared state of one episode: budget, ledger, and the confirmation path."""

    def __init__(
        self, dataset_name: str, arm: Arm, seed: int, logdir: str | Path | None
    ) -> None:
        self.dataset = mlp.load(dataset_name)
        self.arm = arm
        self.seed = seed
        self.result = EpisodeResult(dataset_name, arm.name, seed)
        start = _seed(seed, dataset_name, "start", 0) % space.SPACE_SIZE
        self.result.start = start
        self.result.path.append(start)
        self.procedure = arm.procedure()
        self.supports = 0
        self.slots = [
            provider.LiveTrainingProvider(dataset_name, seed, s) for s in range(MAX_CLAIMS)
        ]
        self.tree: EvidenceTree | None = None
        if logdir is not None:
            if not arm.verifiable:
                raise ValueError(f"{arm.name} cannot write a verifiable ledger")
            run_id = f"{dataset_name}-{arm.name}-seed{seed}"
            stale = Path(logdir).expanduser().resolve() / run_id
            if stale.exists():  # an interrupted traced run; rerun it from scratch
                shutil.rmtree(stale)
            self.tree = EvidenceTree.create(
                logdir,
                providers=self.slots,
                run_id=run_id,
                procedure=self.procedure,
                compiler_policy=CompilerPolicy(betting_strategy=arm.backend),  # type: ignore[arg-type]
                metadata={
                    "kind": "hpo_mlp_episode",
                    "dataset": dataset_name,
                    "arm": arm.name,
                    "seed": seed,
                    "delta": DELTA,
                    "training_budget": TRAINING_BUDGET,
                    "tape_namespace": provider.TAPE_NAMESPACE,
                },
            )
            self.result.run_id = self.tree.run_id
            self.result.run_dir = str(self.tree.run_dir)

    @property
    def remaining(self) -> int:
        return TRAINING_BUDGET - self.result.trainings

    def affordable_cap(self) -> int:
        return min(CAP, self.remaining // 2)

    def can_claim(self) -> bool:
        return (
            len(self.result.claims) < MAX_CLAIMS and self.affordable_cap() >= MIN_CLAIM_CAP
        )

    def pilot(self, incumbent: int, candidate: int, edge_index: int) -> tuple[float, ...]:
        values = _pilot(self.dataset, self.seed, incumbent, candidate, edge_index)
        self.result.trainings += 2 * PILOT_DRAWS
        self.result.pilot_samples += PILOT_DRAWS
        self.result.piloted += 1
        return values

    def claim(
        self, incumbent: int, candidate: int, pilot_mean: float, pilot: tuple[float, ...]
    ) -> ClaimRecord:
        """Propose an improvement claim and decide it under the arm's rule."""

        result = self.result
        slot = len(result.claims)
        cap = self.affordable_cap() if self.arm.decision != "uncertified" else 0
        record = ClaimRecord(incumbent, candidate, slot, pilot_mean, cap)
        result.claims.append(record)
        record.claim_index = slot + 1

        if self.arm.decision == "uncertified":
            record.supported = True
        elif self.tree is not None:
            claim = make_claim(self.dataset.name, incumbent, candidate, cap, pilot_mean)
            prepared = self.tree.request_verification(
                claim, resource_id=self.slots[slot].resource_id
            )
            if not prepared.ok or prepared.verification_id is None:
                raise RuntimeError(json.dumps(prepared.to_dict(), indent=2))
            record.verification_id = prepared.verification_id
            self.tree.activate(prepared.verification_id)
            status = self.tree.collect(prepared.verification_id)
            record.observations = status.observations
            record.log_e_value = status.log_e_value
            record.supported = status.state is VerificationState.SUPPORTED
            if record.claim_index != status.claim_index:
                raise RuntimeError("claim index drifted from the memory lane")
        else:
            alpha_i = self.procedure.allocation(record.claim_index, self.supports)
            threshold = -math.log(alpha_i)
            if self.arm.decision == "naive":
                process: Any = NaivePeekProcess()
            elif self.arm.decision == "naive_pooled":
                process = NaivePeekProcess(pilot)
            else:
                process = instantiate_eprocess(eprocess_ir(self.arm.backend))
            log_e = 0.0
            for value in _confirm_stream(
                self.dataset, self.seed, slot, incumbent, candidate, cap
            ):
                record.observations += 1
                log_e = process.update(value)
                if log_e >= threshold:
                    record.supported = True
                    break
            record.log_e_value = log_e if math.isfinite(log_e) else 1e308

        result.trainings += 2 * record.observations
        result.confirmation_samples += record.observations
        if record.supported:
            self.supports += 1
            result.path.append(candidate)
        return record

    def finish(self) -> EpisodeResult:
        if self.tree is not None:
            self.tree.finish(
                summary={
                    "dataset": self.dataset.name,
                    "arm": self.arm.name,
                    "seed": self.seed,
                    "discoveries": self.result.discoveries,
                    "claims": len(self.result.claims),
                    "trainings": self.result.trainings,
                    "final_incumbent": self.result.incumbent,
                }
            )
        return self.result


def _local_search(episode: _Episode) -> None:
    """Best-first search over one-step edits; claims the top pilot candidates.

    When the frontier empties with budget left, the incumbent is re-expanded
    with fresh pilot seeds so every arm spends the same training budget; a
    pair that was already claimed is never claimed again.
    """

    result = episode.result
    claimed: set[tuple[int, int]] = set()
    edge_index = 0
    while True:
        piloted = {result.incumbent}
        frontier: list[tuple[float, int]] = [(0.0, result.incumbent)]
        pilots_this_round = 0
        while frontier:
            frontier.sort(key=lambda item: (-item[0], item[1]))
            _, incumbent = frontier.pop(0)
            candidates: list[tuple[float, int, tuple[float, ...]]] = []
            for candidate in space.neighbors(incumbent):
                if (
                    candidate in piloted
                    or candidate in result.path
                    or (incumbent, candidate) in claimed
                ):
                    continue
                if episode.remaining < 2 * PILOT_DRAWS:
                    return
                piloted.add(candidate)
                pilot = episode.pilot(incumbent, candidate, edge_index)
                edge_index += 1
                pilots_this_round += 1
                candidates.append((statistics.fmean(pilot), candidate, pilot))
            candidates.sort(key=lambda item: (-item[0], item[1]))
            for pilot_mean, candidate, pilot in candidates[:TOP_K]:
                if pilot_mean <= DELTA:
                    continue
                if not episode.can_claim():
                    return
                claimed.add((incumbent, candidate))
                record = episode.claim(incumbent, candidate, pilot_mean, pilot)
                if record.supported:
                    frontier.append((pilot_mean, candidate))
        if pilots_this_round == 0:
            return


def sha_explore(episode: _Episode, budget: int) -> list[tuple[float, int, int]]:
    """Successive halving brackets until ``budget`` trainings are spent.

    Returns bracket winners first, then the other final-rung survivors, each
    as ``(observed cumulative mean, code, evaluations)`` ordered by observed
    mean. Seeds are shared across configurations within a rung, so every
    comparison is paired; every seed is fresh.
    """

    dataset = episode.dataset
    seed = episode.seed
    winners: list[tuple[float, int, int]] = []
    finalists: list[tuple[float, int, int]] = []
    spent = 0
    bracket = 0
    while spent + SHA_BRACKET_COST <= budget:
        rng = np.random.default_rng(_seed(seed, dataset.name, f"sha-sample-{bracket}", 0))
        survivors = [int(c) for c in rng.choice(space.SPACE_SIZE, SHA_N, replace=False)]
        sums = dict.fromkeys(survivors, 0.0)
        counts = dict.fromkeys(survivors, 0)
        for rung in range(SHA_RUNGS):
            draws = SHA_R0 * SHA_ETA**rung
            seeds = [
                _seed(seed, dataset.name, f"sha-eval-{bracket}-{rung}", i)
                for i in range(draws)
            ]
            for code in survivors:
                for eval_seed in seeds:
                    sums[code] += mlp.accuracy(dataset, code, eval_seed)
                    counts[code] += 1
            spent += len(survivors) * draws
            survivors.sort(key=lambda c: (-sums[c] / counts[c], c))
            if rung == SHA_RUNGS - 1:
                finalists.extend((sums[c] / counts[c], c, counts[c]) for c in survivors[1:])
            survivors = survivors[: max(1, len(survivors) // SHA_ETA)]
        winner = survivors[0]
        winners.append((sums[winner] / counts[winner], winner, counts[winner]))
        bracket += 1
    episode.result.trainings += spent
    episode.result.sha_brackets = bracket

    def order(item: tuple[float, int, int]) -> tuple[float, int]:
        return (-item[0], item[1])

    return sorted(winners, key=order) + sorted(finalists, key=order)


def _sha_search(episode: _Episode) -> None:
    result = episode.result
    if episode.arm.decision == "uncertified":
        ranking = sha_explore(episode, TRAINING_BUDGET)
        mean, winner, _ = ranking[0]
        result.reported_accuracy = mean
        # The report "winner improves on the start" is accepted on exploration evidence.
        episode.claim(result.start, winner, mean, ())
        return
    ranking = sha_explore(episode, int(TRAINING_BUDGET * SHA_EXPLORE_SHARE))
    seen: set[int] = set()
    for mean, candidate, _ in ranking:
        incumbent = result.incumbent
        if candidate == incumbent or candidate in seen:
            continue
        seen.add(candidate)
        if not episode.can_claim():
            return
        episode.claim(incumbent, candidate, mean, ())


def run_episode(
    dataset_name: str, arm_name: str, seed: int, *, logdir: str | Path | None = None
) -> EpisodeResult:
    started = time.perf_counter()
    arm = ARMS[arm_name]
    episode = _Episode(dataset_name, arm, seed, logdir)
    if arm.explorer == "local":
        _local_search(episode)
    else:
        _sha_search(episode)
    result = episode.finish()
    if result.trainings > TRAINING_BUDGET:
        raise RuntimeError(f"training budget exceeded: {result.trainings}")
    result.seconds = time.perf_counter() - started
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=mlp.DATASETS, default="iris")
    parser.add_argument("--arm", choices=sorted(ARMS), default="adaptive_fwer")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--logdir", type=Path, default=Path(__file__).parent / "runs")
    parser.add_argument("--memory", action="store_true", help="fast lane, no ledger")
    return parser


if __name__ == "__main__":
    args = make_parser().parse_args()
    episode = run_episode(
        args.dataset, args.arm, args.seed, logdir=None if args.memory else args.logdir
    )
    print(json.dumps(episode.to_dict(), indent=2))
    if episode.run_dir is not None:
        audit = verify_run(Path(episode.run_dir))
        print(json.dumps({"replay_audit": audit}, indent=2, default=str))
