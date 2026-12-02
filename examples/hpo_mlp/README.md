# Audited hyperparameter search with live training

Can an agentic hyperparameter search **certify** each improvement it reports
when every measurement is a real, noisy training run? This experiment runs
EvidenceTree over an 840-point grid (width × learning rate × epochs × weight
decay) of a one-hidden-layer tanh MLP on a small UCI classification task,
Iris. Nothing is tabulated: every pilot or
confirmation observation trains the incumbent and the candidate configuration
on a fresh stratified 2:1 train/validation split with fresh initializations
and reports the clipped validation-accuracy difference. The randomness is
whatever full-batch gradient descent on a tiny network actually produces —
near-Gaussian ties between good configurations, bimodal converge-or-collapse
outcomes at high learning rates, and heavy lower tails for undertrained ones.

Two explorers share one confirmation path and one budget of training runs
per episode. A **best-first local search** pilots one-step edits of the
incumbent with eight paired draws and proposes the best as improvement claims.
**Successive halving** samples 64 configurations per bracket, halves the pool
on fresh shared seeds rung after rung, and proposes its winners. Each
improvement claim — "the candidate's expected clipped paired
validation-accuracy advantage over the incumbent exceeds 1 point" — is decided
under the arm's rule on identical seed streams:

| arm | explorer | decision rule | verifiable ledger |
|---|---|---|---|
| `adaptive_fwer` | local search | EvidenceTree, `adaptive_betting_v1`, alpha-spending FWER | yes |
| `grid_fwer` | local search | EvidenceTree, `grid_mixture_v1`, alpha-spending FWER | yes |
| `adaptive_elond` | local search | EvidenceTree, `adaptive_betting_v1`, async-e-LOND | yes |
| `naive_peek` | local search | one-sided z-test recomputed at every look, 0.05 per claim | no |
| `naive_pooled` | local search | same, seeded with the pilot draws that selected the claim | no |
| `pilot_only` | local search | accept on the pilot mean alone (ablation: no confirmation) | no |
| `sha` | successive halving | report the best bracket winner and its observed mean (ablation) | no |
| `sha_certified` | successive halving (half the budget) | EvidenceTree certifies each promotion of a ranked winner | yes |

Ground truth never enters the policy. `oracle.py` evaluates every
configuration under a shared set of seeds from a namespace disjoint from all
pilot and confirmation streams and scores each claim on exactly the estimand
its provider declared: the mean over seeds of the *clipped* paired difference.
(With heavy-tailed training noise, clipping changes the estimand, so the
difference of marginal means would be the wrong truth.)

## Results

Iris, 150 seeds per arm (frozen report `paper/data/hpo-mlp/hpo_report_iris.json`,
proposal `hpo-mlp-v1` in `research_log.jsonl`; all six predeclared checks passed,
12/12 traced ledgers replayed and matched their in-process episodes):

| arm | false-support runs | false / supported | power | median obs. per support | final true acc. |
|---|---|---|---|---|---|
| `adaptive_fwer` | 0.0% | 0 / 692 | 0.79 | 50 | 89.9% |
| `grid_fwer` | 0.0% | 0 / 720 | 0.81 | 38 | 90.5% |
| `adaptive_elond` | 0.0% | 0 / 738 | 0.82 | 41 | 90.1% |
| `naive_peek` | 27.3% | 52 / 1,221 | 0.96 | 8 | 93.3% |
| `naive_pooled` | 58.0% | 157 / 1,469 | 0.97 | 1 | 93.4% |
| `pilot_only` | 98.7% | 1,093 / 2,851 | 1.00 | 0 | 92.9% |
| `sha` | winner's-curse optimism +0.17 pt | | | 0 | 96.5% |
| `sha_certified` | 0.0% | 0 / 126 | 0.71 | 12 | 96.3% |

A pilot used seeds 1 to 10, which the confirmatory range includes; scored on
seeds 11 to 150 alone, every check still passes
(`paper/data/hpo-mlp/hpo_report_iris_seeds11-150.json`). The predeclaration
also named a second dataset, Breast Cancer Wisconsin; it was not run, and its
code is not in this repository. Appendix E of the paper gives the full
account.

## Honesty notes

- **Endpoint.** One observation is `clip(acc(candidate, s) - acc(incumbent, s),
  ±0.10)` where the seed `s` fixes the split and both initializations. Clipping
  only truncates gaps beyond 10 points and biases toward the null; a 25-seed
  pilot at ±0.25 showed the wider bound costs about 1.8x the observations per
  supported claim at equal power.
- **Naive baselines.** `naive_peek` recomputes a one-sided 0.05 z-test after
  every observation from the eighth on and stops at the first crossing;
  `naive_pooled` additionally starts from the eight pilot observations that
  ranked the candidate. Neither can write a verifiable ledger.
- **Ground truth is an estimate.** The oracle uses 500 seeds per
  configuration; the report counts claims whose oracle gap lies within two
  standard errors of the margin as boundary cases.
- **Determinism.** Seeds are SHA-256 hashes of (namespace, episode seed,
  dataset, stream, position), so results do not depend on worker count.
  Floating-point rounding differs between CPUs: on a CPU with AVX-512, some
  episodes diverge unless the AVX2 code paths are selected, as
  `paper/README.md` explains.

## Reproduce

```bash
uv run python examples/hpo_mlp/fetch.py
uv run python examples/hpo_mlp/sweep.py --seeds 25 --logdir examples/hpo_mlp/runs/small
uv run python examples/hpo_mlp/oracle.py --dataset iris --seeds 500
uv run python examples/hpo_mlp/report.py --logdir examples/hpo_mlp/runs/small
uv run pytest -q tests/test_hpo_mlp.py
```

A single traced episode with a strict replay audit:

```bash
uv run python examples/hpo_mlp/demo.py --dataset iris --arm adaptive_fwer --seed 1
```
