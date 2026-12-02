# UCI Concrete + EvidenceTree demo

This is a project-scoped Codex/EvidenceTree experiment using the UCI Concrete
Compressive Strength dataset. Its MCP configuration, candidate, held-out
resource, and statistical family are separate from every other project.

The dataset has 1,030 rows, eight quantitative inputs, and compressive strength
in MPa as its target. `scripts/setup_data.py` verifies the official archive's
SHA-256 digest and deterministically assigns 721 rows to discovery and 309 rows
to a four-resource confirmation bank. Each `uci-concrete/heldout-v*` shard is
one-shot. The seed `3671612692` is the first 32 bits of the archive digest.

## Prepare once

```bash
cd /path/to/evidence-tree/demos/uci-concrete
uv sync
uv run python scripts/setup_data.py
```

The checked-in MCP configuration is a template rather than a machine-specific
path. Copy it once, replace `__PROJECT_ROOT__` with the absolute path printed
by `pwd`, and keep the resulting local file untracked:

```bash
cp .codex/config.toml.example .codex/config.toml
```

Codex runs `scripts/plan_candidate.py --name engineered-v1` during its
discovery phase. You can also run that command by hand. The planner compares
safe, declarative candidate specifications with
out-of-fold predictions before fitting the selected model on all of
`data/discovery.csv`. It freezes the model at
`models/candidates/engineered-v1.json` and its validation budget at
`analysis/prospectuses/engineered-v1.json`. The prospectus is eligible only if
its conservative discovery estimate clears the proposed null and simulation of
the exact EvidenceTree process reaches the configured readiness probability.

The held-out provider compares paired absolute errors, clips the improvement to
`[-100, 100]` MPa, and divides by 100. Candidate and prospectus hashes, the
scientific claim, and the ordered resource budget are checked before a shard is
opened.

## Open it in Codex

CLI:

```bash
codex
```

Only this demo's `.codex/hooks.json` is active. The surrounding EvidenceTree
library repository deliberately has no active hook, so normal library work and
nested scientific projects cannot inherit a second, conflicting policy.

Desktop app:

```bash
codex app .
```

Trust the project and review its hooks when prompted. Then ask:

```text
Follow AGENTS.md. Continue autonomously within the concrete-v1 EvidenceTree
family. Treat confirmation resources as scarce. Before any EvidenceTree
mutation, use discovery-only out-of-fold analysis to create an eligible frozen
candidate and prospectus. Spend only its preallocated resources, start each
collection with max_observations=25, and verify the ledger before interpreting
results. If no plan passes the readiness gate, stop with resources unused.
Never read private/ and do not call finish_run.
```

The family persists at `runs/evidencetree/concrete-v1`. Reopening Codex or
restarting MCP resumes it. The four larger confirmation shards reduce the
power loss from restarting the e-process at each fresh resource. A prospectus
typically reserves two shards, leaving the remainder available for another
validation-ready claim. Changing a candidate or prospectus after preparation
makes the provider refuse it.

Generated work is organized as follows:

```text
analysis/                 exploratory code, notes, and prospectuses
models/candidates/        frozen model artifacts
artifacts/                plots and reports
data/                     discovery split and split manifest
private/confirmation/     provider-owned held-out shards
runs/evidencetree/        append-only family ledgers
```

The first three locations are where investigator-created work belongs. The
last three are setup/provider/service owned. `list_resources` and `get_state`
report total, bound, and available resources so their opportunity cost remains
visible. To study a genuinely new scientific family, select a new explicit run
directory in `.codex/config.toml`; do not reset a family merely because its
result was inconclusive.

For another disposable pass through this demo, first exit its Codex session so
the MCP writer releases the ledger, then run:

```bash
uv run python scripts/reset_demo.py
```

This removes `concrete-v1`, frozen candidates, and prospectuses while preserving
other exploratory code and reports. Add `--all-generated` to remove `analysis/`
and `artifacts/` too. Confirmation shards remain intact, so the next `codex`
launch can prospect and start a fresh family immediately.

## Boundaries

This is an **attested local demo**, not a secure data enclave. The provider
commits the confirmation file's digest before preparation but does not parse
its rows or compute outcomes until `stream` runs after activation. It binds
hashes of both the candidate and confirmation split into the ledger. However,
Codex runs as the same operating-system user, so the instruction not to inspect
`private/` is not a capability boundary. A production deployment must move the
confirmation provider and credentials to a service the investigator cannot
access directly.

Dataset source: UCI Machine Learning Repository, Concrete Compressive Strength
(dataset 165), donated by I-Cheng Yeh. The downloaded archive retains UCI's
included copyright and attribution notice in `private/Concrete_Readme.txt`.
