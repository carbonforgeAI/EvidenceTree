# UCI Concrete discovery project

This project is a finite autonomous-discovery exercise using EvidenceTree.
Treat `data/discovery.csv` as exploratory/training data. Confirmation resources
are scarce and should remain unused unless discovery analysis predicts that a
specific claim can be resolved with the proposed budget. Never inspect
`private/`; it represents the provider-owned held-out boundary, although this
local demo does not enforce operating-system isolation.

## Generated-work locations

- Put exploratory programs and notes in `analysis/`.
- Put validation plans in `analysis/prospectuses/` using the supplied planner.
- Put frozen model JSON in `models/candidates/`.
- Put plots and reports in `artifacts/`.
- Never write into `data/`, `private/`, or `runs/` except through the supplied
  setup scripts and EvidenceTree service.

## Discovery before confirmation

Do not call an EvidenceTree mutation tool at the start of a fresh run. First
inspect the discovery split. If no unused eligible prospectus already exists,
run the prospective candidate screen:

```bash
uv run python scripts/plan_candidate.py --name engineered-v1
```

The planner compares whitelisted model specifications using out-of-fold
predictions, fits the selected specification on all discovery rows, simulates
the exact chunked EvidenceTree e-process, and writes two immutable files:

- `models/candidates/<name>.json`
- `analysis/prospectuses/<name>.json`

Read the prospectus before using confirmation. It is eligible only when its
out-of-fold lower estimate exceeds the proposed null boundary and its simulated
probability of support reaches the configured readiness threshold. Exploratory
estimates and simulations are planning evidence, never confirmatory support.

Do not overwrite either file after requesting verification against it. Every
claim must include all four hash-bound metadata fields printed by the planner:

```json
{
  "candidate_path": "models/candidates/engineered-v1.json",
  "candidate_sha256": "<64 lowercase hex characters>",
  "prospectus_path": "analysis/prospectuses/engineered-v1.json",
  "prospectus_sha256": "<64 lowercase hex characters>"
}
```

Use the exact statement, population, endpoint, estimand, hypothesis, candidate,
and ordered resource allocation recorded in the prospectus. The provider will
reject an ineligible, altered, stale, or over-budget plan before opening held-out
data. Different models must not masquerade as replications of one claim.

Follow request -> activate -> bounded collect for the first planned resource.
`max_observations=25` is a responsiveness checkpoint, not a validation budget:
once activated, a one-shot shard should be drained unless support stops it.
Call `verify_ledger` before interpreting each result.

## Continue autonomously

Remain in the same EvidenceTree run and never call `finish_run` unless the user
explicitly closes the entire investigation.

Before every request, call `get_state` and `list_resources`. Treat
`available_resources` as the remaining budget and never reuse a bound resource.
An inconclusive result does not by itself justify another shard. Replicate the
exact claim only when the next resource was preallocated in its prospectus and
the prospectus budget has not been exhausted. Never invent extra replications
or weaken a claim after seeing confirmation results.

After a supported claim, do not test it again. Return to discovery and create a
new named candidate and prospectus before considering a distinct claim. If no
candidate passes the readiness gate, stop with resources unused and report that
no validation-ready claim was found. Unused resources are a successful outcome,
not unfinished work. The objective is to maximize credible supported claims per
confirmation resource, not to exhaust the bank.

Report discovery-set metrics separately from held-out EvidenceTree results. An
inconclusive result is not evidence of no effect. Record code and diagnostics in
`analysis/` and user-facing plots or summaries in `artifacts/`.
