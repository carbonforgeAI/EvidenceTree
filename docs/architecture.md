# Architecture: the EvidenceTree service boundary

EvidenceTree owns one transition in a scientific workflow: a selected claim
crosses from adaptive exploration into prospective confirmation. It does not
own the exploration policy.

An investigator can be a human, Codex, AIDE, a model-discovery controller, or
another agent harness. Its internal operations may include drafting code,
debugging, designing experiments, fitting models, branching hypotheses, and
synthesizing explanations. Those operations have meaning inside that harness.
EvidenceTree does not rename them or pretend to execute them.

The only EvidenceTree operation with scientific content is a verification
request. The service accepts a typed claim, joins it to a host-owned
confirmation resource, and either prepares an executable test or refuses the
request before confirmation begins.

## Ownership

Four parties have distinct responsibilities.

| Party | Owns |
|---|---|
| Investigator | Exploration, scientific question, `Claim`, choice of advertised resource |
| Confirmation provider | Protected resource, `MeasurementContract`, `VerificationProtocol`, execution, observations |
| EvidenceTree | Compiler policy, lifecycle, online-testing index, alpha, e-process, event ledger |
| Deployer | Process and credential isolation between investigator and provider |

The split matters more than the agent's prompt. The investigator may behave
arbitrarily and may even be adversarial. It still cannot choose a claim after
reading confirmation outcomes if it has no capability that can read those
outcomes before EvidenceTree activates the bound resource.

Run creation is a host operation, not an investigator tool. One run defines
one multiple-testing family and owns its complete alpha/e-LOND history. Starting
a new run resets that history, so choosing family boundaries remains a trusted
host responsibility. EvidenceTree does not coordinate families across runs.
A provider prevents cross-run resource reuse only when its `reserve` operation
persistently compare-and-sets each `ResourceBinding`.

## One verification

The component sequence is:

```text
Investigator          EvidenceTree                Provider
     |                     |                         |
     | Claim + resource ID |                         |
     |-------------------->| prepare(claim)          |
     |                     |------------------------>|
     |                     | contract + protocol     |
     |                     |<------------------------|
     |                     | compile; reserve(binding)
     |                     |------------------------>|
     |                     |<----------- reserved ---|
     |                     | persist preparation     |
     |<-- ID/diagnostics --|                         |
     |                     |                         |
     | activate(ID)        |                         |
     |-------------------->| assign i and alpha_i    |
     |<-- active status ---|                         |
     |                     |                         |
     | collect(ID)         | resource binding        |
     |-------------------->|------------------------>|
     |                     |      X_1, X_2, ...      |
     |                     |<------------------------|
     |<-- status ----------| update and close        |
```

The provider's `prepare` method describes the resource without opening its
outcomes. EvidenceTree copies and validates that plan and compiles it under the
host's policy. The provider then atomically reserves the one-shot resource for
the resulting `ResourceBinding`; a production provider persists this
compare-and-set across runs. EvidenceTree appends the complete preparation as
one `verification_prepared` event. Compiler failure reserves nothing and writes
no verification event. EvidenceTree derives a stable verification ID from the
run, claim, and resource unless the caller supplies one. If event persistence
fails after reservation, the failed writer must be recovered with
`EvidenceTree.resume` before the request is retried. A deterministic
`provider.prepare` then recreates the same plan and `ResourceBinding`; the
provider accepts it and refuses a different binding. This is a retry protocol,
not an atomic transaction across the event log and provider database.

Activation is a durable boundary. The multiplicity unit is the claim,
identified by the digest of its scientific content. A claim's first activation
registers it in the online-testing family, freezing the next claim index and
the local alpha computed from the discoveries completed at that moment. This
is the async-e-LOND rule (Xu and Ramdas, AISTATS 2024): pending registrations
earn no credit, so concurrent activity across claims preserves the family's
anytime FDR guarantee under arbitrary dependence. Activating a later
verification of the same unsupported claim is a replication: it reuses the
frozen index and alpha and resumes the claim's accumulated evidence. A
supported claim cannot be re-tested, and each claim runs at most one
verification at a time. No observation is read during activation.

Collection sends the binding to the provider over the authenticated service
channel. The provider opens or executes the bound resource and yields
positioned, identified scalar outcomes.
EvidenceTree accepts values only for active verifications, checks their
support and IDs, updates the persisted e-process, and closes immediately when
the claim's accumulated evidence reaches its threshold or the verification
reaches its sample cap. Exhausting the stream without support closes the
verification as inconclusive; its final e-process value — favorable or not —
folds into the claim's accumulated evidence, so a replication cannot shed an
unfavorable earlier result. A bounded `collect` call records at most a fixed
number of new observations, letting one client interleave collection across
concurrently active claims.

## Why activation and collection are separate

Activation consumes an online-testing position even if execution later fails.
Keeping it separate from collection makes that fact explicit and durable. A
provider error leaves the verification active. The host can repair the provider
and retry `collect`, or restart the service with `EvidenceTree.resume`.

Providers must therefore be idempotent for the same resource binding.
Previously emitted positions, observation IDs, and values must remain fixed.
On retry, EvidenceTree ignores an exact duplicate and rejects a gap, renamed
position, or conflicting duplicate.

Cancellation is allowed only from `PREPARED`. It consumes no index or alpha,
but the service keeps the protected resource bound within the run. A persistent
provider reservation must prevent reuse in another run. Reusing the resource
for a different claim would allow repeated claim selection against the same
confirmation data.

## Tool deployment

The Python class is the reference state machine. It is not by itself a security
boundary. In a local process, code with access to the provider object can read
its private fields or call its methods directly.

A resource-gated deployment places EvidenceTree and its providers outside the
investigator's trust domain. The agent receives narrow tools or RPC endpoints:

```text
list_resources
get_state
request_verification
activate_verification
collect_verification
get_verification
cancel_verification
finish_run
verify_ledger
```

The service process holds provider credentials. The agent process has access to
pilot data, scientific packages, code execution, and its discovery harness, but
not to confirmation storage or laboratory credentials. A network service, a
separate OS account, or a remote data custodian can supply the capability
boundary. `ConfirmationPlan.declared_access_mode` records whether the host
calls the deployment `attested` or `gated`; EvidenceTree cannot prove that
claim from inside Python.

The stdio MCP adapter in `evidence_tree.mcp_server` implements exactly this
surface. A trusted factory constructs or resumes the service and its providers;
the MCP client cannot create a new testing family or obtain a provider object.
The adapter returns structured success/error objects so a model can repair an
invalid transition without parsing a traceback.

Project-local Codex hooks form an outer protocol layer. `PreToolUse` checks the
configured Git policy before confirmation boundaries, while `PostToolUse`
strictly replays the ledger after mutations. These are usability guardrails,
not the trust boundary: clients without hooks still encounter the same MCP Git
policy and authoritative EvidenceTree state machine.

With Git enabled, the adapter records the current HEAD inside the frozen claim
metadata. `require-clean` additionally refuses request, activation, or
collection if the worktree is dirty or HEAD moved after preparation. The
adapter never stages or commits on the investigator's behalf. Git identifies
the versioned research workspace; the event ledger records the scientific
transition order.

One carve-out keeps `require-clean` enforceable mid-run: changes under the
service's own run directory never count against cleanliness, because the
ledger is written by EvidenceTree itself and is authoritative in its own
right. The checkpoint still reports those paths separately as
`ignored_paths`, so the provenance record stays faithful. Any other scratch
output must be committed or gitignored; the pre-hook accepts repeated
`--ignore PATH` arguments for deployments whose ledger lives at a known
workspace path.

## Integration with AIDE and other investigators

AIDE-style operators are substantive search operations: draft a program,
execute it, score it, debug it, and improve it. A model-discovery system may
instead propose mechanisms, fit them, choose an experiment by value of
information, execute it, and revise a posterior model pool. Those systems own
their action semantics and state transitions.

EvidenceTree composes with either system through one call:

```text
arbitrary adaptive discovery
        |
        | selected Claim + confirmation resource
        v
EvidenceTree.request_verification(...)
```

No generic `INVESTIGATE`, `BRANCH`, `SYNTHESIZE`, or `STOP` enum remains in the
core. An external harness may record those labels in its own trace and place
its artifact IDs in `Claim.metadata`. EvidenceTree treats that metadata as
provenance, not as executable control flow.

Confirmation results return to the harness as `VerificationStatus`. The harness
may use a supported or inconclusive result to choose its next search action.
Only the declared claim has an e-value guarantee. A synthesized explanation or
posterior model does not inherit that guarantee.

## What the boundary does not establish

The service can establish that its own event order, compiler output,
multiplicity allocation, and e-process updates are internally consistent. It
cannot establish that:

- the provider actually withheld the resource from every other route;
- a laboratory or benchmark executed the declared intervention faithfully;
- the endpoint measures the intended scientific construct;
- the declared numeric support is scientifically correct; or
- the conditional-null assumption holds for the data-generating process.

Those are deployment and scientific obligations. Strict replay detects an
inconsistent EvidenceTree trace. It is not a proof about the physical world.
