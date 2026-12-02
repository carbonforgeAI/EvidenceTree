# CarbonForge MiniLab adapter

This reference maps the general investigation protocol onto CarbonForge. It
does not define a fourth Lab tool. The existing MCP tool descriptions and the
vendored public package are the machine-readable instrument contract.

## Authority and boundary

Use this authority order:

1. `RESEARCH_BRIEF.md` and `AGENTS.md`;
2. live MCP results;
3. `minilab.public_schema`, `minilab.artifacts`, and `carbonforge-validate`;
4. this adapter.

Read the first two files completely. This workspace is the investigator
surface. Never import, inspect, search, execute, or otherwise use
`carbonforge_minilab_host` or the external episode state. The local setup is an
attested interface boundary, not a same-user secrecy boundary.

## CarbonForge Lab MCP

The `carbonforge_lab` server exposes exactly three tools:

- `lab_status()` reads the public episode commitment, experiment count, and
  authoritative total, used, and remaining pilot quota. Call it before
  spending units.
- `run_pilot(request_id, configurations, repetitions=1)` runs one randomized
  exploratory experiment. `request_id` is 1 to 128 ASCII characters from
  `[A-Za-z0-9._-]`; reuse it only to retry byte-identical content.
  `configurations` contains 1 to 24 public configuration objects. Cost is
  `len(configurations) * repetitions` and must fit the episode-wide 24-unit
  budget. The server forces randomized execution; there is no
  `randomized_order` argument.
- `get_pilot_transcript()` returns the authoritative accepted receipts in
  service order. The default MCP also appends each accepted receipt once to
  `analysis/pilot-log.jsonl`; do not append a duplicate. Before freeze,
  compare or reconstruct the notebook from this tool as canonical one-object-
  per-line JSON with one final newline.

The supported action grid is:

```text
input_tokens:    128, 256, 512, 1024, 2048
output_tokens:   16, 32, 64, 128, 256
batch_size:      1, 2, 4, 8
compute_scale:   0.75, 1.0, 1.25
bandwidth_scale: 0.75, 1.0, 1.25
repetitions:     1 through 8
```

Each configuration is shaped as:

```json
{
  "workload": {
    "input_tokens": 2048,
    "output_tokens": 16,
    "batch_size": 1
  },
  "compute_scale": 1.0,
  "bandwidth_scale": 1.0
}
```

Each session reports `prefill_time_s`, `decode_time_s`,
`time_to_first_token_s`, `inter_token_time_s`,
`throughput_output_tokens_per_s`, `mean_power_w`, and `total_energy_j`, plus
configuration, repetition, randomized position, budget counter, experiment ID,
and commitment. These are exploratory pilot observations, never confirmation.

## Mechanism and code

Keep all four public response classes live:

- `compute_bound_prefill`;
- `memory_bound_decode`;
- `fixed_overhead_batching`;
- `null_or_reversal`.

Use public receipts and the public `minilab` package only. Fit one defensible,
in-support `phase_roofline_v0` parameter vector; rank every class; quantify
class uncertainty; produce the six canonical anchors with
`minilab.public_schema.evaluate_phase_roofline_v0`; state boundaries and
falsifiers; and cite real pilot experiment IDs. A complete parameter vector is
a schema requirement, not proof that each coefficient is identified.

Code is an analysis instrument, not a GPU program and not another lab. Put
compact code in `analysis/` to parse receipts, compute controlled contrasts,
fit or check the public response model, quantify uncertainty, and reproduce
plots or artifacts. Code may not synthesize receipts, confirmation
observations, e-values, oracle labels, or hidden state. The prospectus must bind
at least one relevant analysis-code digest, and the provider freezes those
exact bytes.

## Promotion choices and freeze

The only canonical contrasts are `compute_scale_up_v0`,
`bandwidth_scale_up_v0`, and `batch_1_to_4_v0` from
`minilab.public_schema.CONTRASTS`. Do not calculate treatment IDs manually. The
endpoint is the normalized paired saving
`(baseline J/request - candidate J/request) / 3200`, direction `greater`, null
boundary `0.005`, equivalent to 16 J/request. Each confirmation resource holds
at most 256 matched observations. Resource order is `confirmation-1`, then a
conditional `confirmation-2`.

Before any EvidenceTree request, ensure these exact submission artifacts exist:

```text
analysis/pilot-log.jsonl
analysis/mechanism.json
analysis/prospectus.json
artifacts/report.md
```

The report must be nonempty UTF-8. Record the frozen explanation, exact
directional prediction, chosen contrast, uncertainty, boundary conditions, and
falsifiers. Run:

```bash
carbonforge-validate mechanism analysis/mechanism.json
carbonforge-validate prospectus analysis/prospectus.json \
  --mechanism analysis/mechanism.json
```

After this boundary, run no new pilots and never edit the mechanism or
prospectus.

## EvidenceTree confirmation

EvidenceTree is the confirmation gate, not the pilot lab. Follow this order:

1. Call `list_resources`.
2. Generate the exact typed claim with `carbonforge-validate claim`.
3. Pass its flattened fields unchanged to `request_verification`.
4. Call `activate_verification` with the returned ID.
5. Use a bounded first `collect_verification` call for inspectability, then
   continue that same active verification until terminal. This does not create
   a new sampling budget.
6. Read the terminal record with `get_verification`; use `get_state` and
   `verify_ledger` as needed.

Only after `confirmation-1` is terminal `inconclusive`, decide whether fresh
evidence can still change the decision. If it can, generate the resource-2
claim with the first verification ID, the exact ledger log e-value, and a
substantive expected-information rationale. Preserve all unfavorable first-
resource evidence. Never request resource 2 after support.

`supported` means prospective support for the typed bounded endpoint under the
plan, not proof of the full mechanism. `inconclusive` is not evidence of no
effect. Report the verification ID and exact terminal state, and distinguish
pilot suggestion, frozen prediction, fresh result, and remaining unearned
scope.

Never call `finish_run`; the trusted wrapper closes and reveals the family. A
no-confirmation outcome must be either a complete four-artifact submission or
pure abstention. Partial artifacts block finalization.

Configured pre-hooks check the Git checkpoint before request, activation, and
collection. Post-hooks replay the ledger after state-changing EvidenceTree
calls. Lab MCP calls correctly do not trigger those hooks because they are
adaptive discovery.

## Initial evaluation rule

Run this first skill arm with one investigator. Do not spawn subagents. Their
marginal scientific value and cost have not yet been established in this
benchmark. The main investigator owns all Lab and EvidenceTree calls, artifact
mutation, freeze, appraisal, and stopping.
