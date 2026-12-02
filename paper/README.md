# EvidenceTree workshop paper

Camera-ready paper for the NeurIPS 2026 workshop "E-Values: From Statistics to
ML", with the frozen records behind every number and the commands that
regenerate each figure and table. Run every command from the repository root,
on Linux or macOS.

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs the locked environment;
  CPython 3.10 or later), GNU Make, and Git.
- A TeX distribution with `latexmk`, `pdflatex`, and BibTeX. On Linux, also the
  Liberation fonts.
- Optional: Poppler for `make -C paper inspect`.

On Ubuntu 24.04 these packages suffice (checked on a new virtual machine):

```bash
sudo apt-get install make git latexmk texlive-latex-recommended \
  texlive-latex-extra texlive-fonts-recommended cm-super fonts-liberation \
  texlive-plain-generic poppler-utils
```

## Build and verify

```bash
uv sync --frozen --extra dev --extra paper --extra mcp
make -C paper          # figures, tables, and paper/build/main.pdf (16 pages, about 10 s)
make -C paper verify   # regenerate every table input, run the paper tests, fail on any difference
```

The renderers check the SHA-256 digest of each frozen record and refuse to
render if a digest differs or a predeclared check failed. The build redraws
`pipeline.pdf` and `architecture.pdf` in `paper/figures/generated/`. Git then
reports them as modified, because they embed their creation date; run
`git checkout -- paper/figures/generated` to restore them.

## What regenerates each result

| In the paper | Frozen record | Regenerate from the record | Rerun the experiment |
| --- | --- | --- | --- |
| Figure 1 | `paper/data/uci-concrete/` | `make -C paper uci-trace figures` | not rerun (one LLM session) |
| Figure 2 | none; the script draws a diagram | `make -C paper figures` | not applicable |
| Tables 1 and 3 | `paper/data/restart_policy_audit.json` | written by hand; `make -C paper verify` fails if a cell differs from the record | `make -C paper synthetic-audit` |
| Tables 2 and 4, and the HPO numbers in the text | `paper/data/hpo-mlp/` | `make -C paper hpo-results` | `make -C paper hpo-sweep` |
| Figures 3 and 4 | the sweep output, which is not in Git | `make -C paper hpo-figures`, once the sweep output exists | `make -C paper hpo-sweep` |
| Table 5 and the CausalGame numbers in the text | `paper/data/causalgame/complete-18pair-v1/` | `make -C paper causalgame-audit` | not rerun (LLM campaign) |
| Table 6 and the LLMServingSim numbers in the text | `paper/data/llmservingsim/two-turn-*.json` | `make -C paper llmservingsim-two-turn-results` | not rerun (LLM campaign on Slurm) |

The LLM campaigns are not rerun because model sampling is unseeded: a new
campaign would be a replication. Their frozen records suffice to recompute
every number that the paper prints.

## Rerun the experiments

### All-null search (Tables 1 and 3)

```bash
make -C paper synthetic-audit AUDIT_WORKERS=8
```

This reruns all 5,000 seeds, overwrites `paper/data/restart_policy_audit.json`,
and runs the tests that compare each printed cell with it. The result does not
depend on the machine, the number of workers, or the Python version, because
each observation is a hash of its coordinates. The run fails unless it
reproduces the reference values in
`paper/data/benchmark-20260810T200351Z-11059901.json`.

Run time: 388 seconds on an eight-core Apple M3 (the committed record, CPython
3.13.7), and 51 seconds with 60 workers on a 64-core x86 machine, where every
result value matched.

### Hyperparameter search (Tables 2 and 4, Figures 3 and 4)

```bash
make -C paper hpo-sweep HPO_WORKERS=6
```

This downloads Iris from the UCI repository and checks its digest. It runs 150
seeds over eight arms and an oracle of 500 seeds per configuration, redraws
Figures 3 and 4, and fails if any printed value differs from
`paper/tables/hpo_metrics.tex`. The sweep output goes to
`examples/hpo_mlp/runs/`, which is not in Git.

Run time: 6.9 hours with six workers on an x86-64 machine (the committed record,
CPython 3.12.13), and
30 minutes with 60 workers on a 64-core AMD EPYC machine, which reproduced
every value of the frozen reports. No accelerator is needed.

On a CPU with AVX-512, NumPy and OpenBLAS round differently. In a rerun on such
a machine (26 minutes with 60 workers), 99 of the 1,200 episodes diverged and
20 of the 85 printed values changed, by at most 0.7 percentage points or 2% of
a count. The certified arms still made no false support, and the target
stopped at the assertion of the figure script. The following variables select
the AVX2 code paths (the feature names are those of the locked NumPy 2.5):

```bash
NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENBLAS_CORETYPE=Haswell \
  make -C paper hpo-sweep HPO_WORKERS=6
```

With them, a full sweep on a 64-core Xeon with AVX-512 reproduced every value of
the frozen reports, and each of its 1,200 episodes equals the same episode of a
sweep on a CPU without AVX-512.

### LLM campaigns (Figure 1, Tables 5 and 6)

A new campaign needs access to a model API. The LLMServingSim scripts also
need a Slurm cluster, and they are the record of the scored campaign: they
cannot rerun it as committed, because they bind an evaluator source tree that
exists only on the cluster where it ran
(`slurm/llmservingsim_mcp_pilot/README.md` gives the steps and the limits).

| Campaign | Code | Upstream |
| --- | --- | --- |
| UCI Concrete trace | `demos/uci-concrete/` | terms in `paper/data/uci-concrete/SOURCE_AND_TERMS.md` |
| CausalGame | `benchmarks/causalgame/` | commit `34223510a0e7466ad399ff19714425f8708b7fbe`, MIT licence |
| LLMServingSim | `benchmarks/llmservingsim_mcp_pilot/`, `slurm/llmservingsim_mcp_pilot/` | v1.1.0, pinned in `benchmarks/llmservingsim_discovery/infra/pins.json` |

Two notes on the records:

- The CausalGame bundle omits the model transcripts.
  `paper/data/causalgame/upstream-reexecution-18pair-v1.json` records that the
  36 frozen submissions were re-executed against the pinned simulator and
  matched. The following commands repeat that re-execution in a few seconds
  and write the same report, byte for byte:

  ```bash
  git clone https://github.com/viewsetting/CausalGame ../CausalGame
  git -C ../CausalGame checkout 34223510a0e7466ad399ff19714425f8708b7fbe
  uv run python benchmarks/causalgame/verify_complete_campaign_bundle.py \
    paper/data/causalgame/complete-18pair-v1 \
    --upstream-checkout ../CausalGame --upstream-report reexecution.json
  ```
- The LLMServingSim records are redacted. In eight of the twelve files, the
  user name in absolute paths is replaced (26 strings): cluster paths
  `/network/scratch/p/<user>/...` become `/network/scratch/u/user/...`, and one
  laptop home directory becomes `/home/user`. The 22 digests computed over the
  changed bytes were recomputed with the campaign's own code, and the pins in
  `paper/Makefile` and in
  `slurm/llmservingsim_mcp_pilot/two_turn_fallback_precommit.template.json`
  were updated. No outcome, score, count, timestamp or source-file digest
  changed. Two kinds of digest keep their recorded values, because they
  describe bytes that are not in this repository: the entries of the
  precommit's source-tree manifest, which list the staged tree as it was on
  the cluster, and the per-episode digests in the campaign audit and the
  score, which cover episode bundles that stayed on the cluster.
- The campaign label of the scored records ends in a launch counter
  (`...-two-turn-fallback-v19`). Earlier launches served to develop the harness and the prompts. None passed
  the audit, so none was evaluated, as the paper states. Their records are not
  in this repository, except the receipt of one incomplete launch
  (`paper/data/llmservingsim/interleaved-primary-incomplete-receipt.json`),
  which the precommit of the reported launch binds by SHA-256.

## Other commands

- `uv run pytest -q` runs the regression suite. It calls no model.
- `uv run evidence-tree verify RUN_DIR` replays a schema-v5 ledger strictly.
  With `paper/data/uci-concrete` as `RUN_DIR`, it replays the ledger behind
  Figure 1 (127 events, 122 observations); `make -C paper verify` runs this
  replay first. Each of the two family ledgers under
  `paper/data/causalgame/complete-18pair-v1/evidencetree/` replays in the same
  way.
- The bundled UCI ledger is redacted. The absolute path of the checkout in
  which the session ran is replaced by `/home/user/evidence-tree` in its four
  places (three in the ledger, one in the manifest). The digests computed over
  that path (for each of the two verifications, the claim source digest, the
  compilation digest and the resource-binding digest) were recomputed with the
  package's own code. No observation, e-value, threshold, status, identifier or
  timestamp changed, and strict replay passes. The frozen LLMServingSim
  precommit lists the SHA-256 of the unredacted ledger and manifest.
- `make -C paper inspect` rasterizes every page. `make -C paper clean` removes
  the build products and keeps the figure PDFs.
