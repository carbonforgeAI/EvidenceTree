# Event schema v5

A run directory contains `manifest.json` and one or more append-only
`events-<timestamp>-<segment>.jsonl` files. Resuming an unfinished run creates a
new segment. Sequence numbers order events across segments. Schema-v5 readers
reject earlier schemas instead of translating them.

One OS advisory lock permits a single writer. Every append is flushed and
synced before the state transition returns. Resume repairs only a crash-truncated
final JSONL fragment under that lock, then runs strict replay before opening a
new segment.

Schema v5 makes the claim, not the verification, the multiplicity unit.
A claim enters the online-testing family once, at its first activation, and
its local alpha is frozen from the discoveries completed at that moment
(async-e-LOND; Xu and Ramdas, AISTATS 2024). Verifications of distinct claims
may be active concurrently; each claim runs at most one verification at a time,
and replications of an unsupported claim extend the same claim-level e-process.

## Envelope

Every JSONL line has exactly these fields:

```json
{
  "schema_version": 5,
  "run_id": "20260818T120000Z-abcd1234",
  "event_id": "uuid",
  "sequence": 1,
  "timestamp_utc": "2026-08-18T12:00:00Z",
  "type": "run_started",
  "payload": {}
}
```

The six event types form the complete lifecycle:

```text
run_started
verification_prepared
verification_activated
observation_recorded*
verification_closed
run_finished
```

`verification_prepared` may instead be followed by
`verification_closed(state="cancelled")`. Multiple verifications can be
prepared, and verifications of distinct claims can be active concurrently.

## Manifest and run start

The manifest records schema and package versions, run ID, creation time,
procedure, compiler policy, metadata, single-writer contract, and the one-shot
provider contract. `run_started` repeats the procedure, compiler policy, and
metadata so strict replay checks them against the manifest.

## Preparation

`verification_prepared` is one atomic record:

```json
{
  "verification_id": "v-0123456789abcdef01234567",
  "plan": {
    "provider_id": "benchmark-service",
    "provider_version": "1",
    "resource_id": "gpu/held-out-shard-7",
    "declared_access_mode": "gated",
    "measurement_contract": {},
    "protocol": {}
  },
  "plan_digest": "<sha256>",
  "binding": {
    "run_id": "20260818T120000Z-abcd1234",
    "verification_id": "v-0123456789abcdef01234567",
    "provider_id": "benchmark-service",
    "resource_id": "gpu/held-out-shard-7",
    "plan_digest": "<sha256>",
    "compilation_digest": "<sha256>"
  },
  "compiled": {
    "claim": {},
    "verification": {},
    "eprocess": {},
    "compiler_version": "2",
    "source_digests": {},
    "compilation_digest": "<sha256>"
  }
}
```

The nested forms are complete canonical objects, abbreviated above. The event
binds one protected resource to one claim, records the provider-owned plan, and
stores every numerical backend choice required for replay. It contains no
online-testing index, alpha, threshold, or observation.

Compiler failure produces diagnostics in the API response and no preparation
event. Resource IDs are unique within a run. Design IDs and compiled programs
may repeat when distinct protected resources provide independent replications
of one claim. A claim's family identity is the digest of its scientific
content (statement, population, endpoint, estimand, hypothesis), excluding
free-form metadata, so host annotations such as Git checkpoints do not split a
claim into several multiplicity units. Preparing a new verification for an
already supported claim is invalid.

## Activation

`verification_activated` contains:

```json
{
  "verification_id": "v-0123456789abcdef01234567",
  "claim_digest": "<sha256 of the scientific claim content>",
  "claim_index": 1,
  "completed_supports": 0,
  "allocated_alpha": 0.030396355092701333,
  "log_threshold": 3.493,
  "claim_log_e_baseline": 0.0,
  "resource_binding_digest": "<sha256>"
}
```

The first activation of a claim registers it: `claim_index` is the next
family index, `completed_supports` counts only the claims already supported at
this event (never pending registrations), and both are frozen forever together
with the allocation they determine. `claim_log_e_baseline` is zero.

A later activation for the same unsupported claim is a replication: it must
repeat the frozen `claim_index`, `completed_supports`, `allocated_alpha`, and
`log_threshold`, and its `claim_log_e_baseline` must equal the sum of the
final log e-values of the claim's closed verifications. Activating a
supported claim, or a claim that already has an active verification, is
invalid.

## Observations and closure

An `observation_recorded` payload contains the verification, provider, and
resource IDs, a contiguous provider-authored position, observation ID and
scalar value, the updated log e-value, and an optional terminal result. The
persisted stream contains no duplicate positions or IDs. Live retry may repeat
an already-persisted position only with the same ID and value; the service then
writes no second event.

Threshold and sample-cap closure are stored atomically in the terminal
observation. The threshold test is claim-level: a verification closes as
supported when `claim_log_e_baseline` plus its own log e-value reaches the
claim's `log_threshold`. `verification_closed` covers terminal transitions
without a new observation. Allowed combinations are:

| State | Reason |
|---|---|
| Terminal observation: `supported` | `evidence_threshold_crossed` |
| Terminal observation: `inconclusive` | `sample_cap_reached` |
| `verification_closed`: `inconclusive` | `provider_exhausted` |
| `verification_closed`: `cancelled` | `cancellation` |

A threshold or sample-cap observation closes the verification in the same
event, so a crash cannot leave a terminal observation waiting for another
write. Every closure folds the verification's final log e-value into the
claim's accumulated evidence, favorable or not; a replication cannot shed an
unfavorable prior result. Cancellation is valid only before activation.
`run_finished` contains a JSON summary and is valid only after every prepared
verification is terminal.

## Strict replay

`evidence-tree verify RUN_DIR` checks:

- exact envelopes, payload fields, schemas, IDs, and sequence order;
- manifest/run-start consistency;
- plan, source, and compilation digests, plus deterministic recompilation from
  the persisted plan and compiler policy;
- resource uniqueness within the run;
- claim family identity from recompiled claim content, registration order of
  claim indices, and one active verification per claim;
- FWER or async-e-LOND allocation from completed supported claims only, with
  frozen reuse across replications;
- the claim-evidence baseline of every replication against the recomputed
  accumulated log e-value;
- activation-to-resource binding;
- observation identity, Bernoulli typing or numeric support, and sample cap;
- every e-process update from the stored `EProcessIR`; and
- immediate and correctly labeled claim-level terminal events.

Strict replay establishes internal trace consistency. It does not authenticate
the provider, prove that an external `ResourceBinding` reservation was
persisted, prove data secrecy, or verify a physical experiment. Cross-run
one-shot behavior belongs to the provider's persistent reservation store.
