# Statistical contract

An EvidenceTree result combines three distinct assurances:

1. the compiler found a supported executable test for the submitted claim and
   provider declaration;
2. the service and strict replay followed that test's lifecycle and arithmetic;
3. the real provider and data-generating process satisfied the declaration.

EvidenceTree establishes the first two. The provider, deployer, and scientific
domain remain responsible for the third.

## Compiler input

The investigator supplies a `Claim` with a population, endpoint, mean or
probability estimand, and a one-sided or equivalence hypothesis. The bound
provider supplies:

- a `MeasurementContract` containing the experimental unit, observation model,
  measurement description, support justification, and conditional-null
  assumption; and
- a `VerificationProtocol` containing the comparison, allocation, information
  boundary, and positive sample cap.

The host supplies `CompilerPolicy`, including the betting backend. The agent
cannot name a backend in its claim.

The compiler checks exact schema versions and fields, the protocol-to-contract
ID, exact endpoint agreement, estimand and observation compatibility, finite
numeric support, hypothesis boundaries, and backend construction. Bernoulli
probability claims lower definition-preservingly to bounded means on `[0, 1]`.
Bounded scalar mean claims compile directly. Recognized but unsupported models,
including `count_with_exposure` and `time_to_event`, return diagnostics instead
of being clipped, thresholded, or reinterpreted.

A successful `CompiledVerification` contains the frozen `Claim`,
`VerificationIR`, complete `EProcessIR`, compiler version, source digests, and
compilation digest. Compilation neither assigns alpha nor opens a resource.

## Machine-interpreted and opaque declarations

JSON structure and machine interpretation are different properties. The
compiler interprets only the fields needed to construct a supported test. Other
fields remain typed, immutable declarations without executable semantics.

| Information | Owner | Software use |
|---|---|---|
| Estimand, hypothesis kind, direction, boundary | Investigator | Validation and backend construction |
| Observation kind, bounds, sample cap | Provider | Compilation and runtime enforcement |
| Endpoint string | Investigator and provider | Exact equality check, without semantic parsing |
| Contract ID string | Provider | Exact protocol-to-contract equality check |
| Statement, population, claim metadata | Investigator | Frozen record for human/model review and provenance |
| Experimental unit, method, comparison, measurement description | Provider | Frozen declaration for provider execution and human/model review |
| Allocation object and provider metadata | Provider | JSON validation and frozen provenance; contents are not interpreted |
| Support justification, conditional-null explanation, information boundary | Provider | Frozen scientific assumptions; not semantically proved |

Calling the records IRs does not mean every sentence is machine interpreted.
They are versioned intermediate representations because their
machine-interpreted subset is complete enough to lower deterministically into
runtime state. The opaque declarations stay attached so the provider can
execute them and a scientist can judge whether the executable test matches the
intended experiment.

## Within one claim

For a greater-than claim with boundary `c`, the directional contract is

```text
H0: E[X_n | full prior search and X_1, ..., X_(n-1)] <= c.
```

Less-than claims mirror the observation and boundary. The compiler normalizes
the declared finite support to `[0, 1]` and emits a predictable nonnegative
betting process. Under the conditional-null contract, its expectation is at
most one. Crossing `1 / alpha_i` therefore supports the claim even when the
sample count was chosen from the within-claim history.

The default `adaptive_betting_v1` backend uses a past-only plug-in stake with
all truncation and shrinkage constants persisted in `EProcessIR`.
`grid_mixture_v1` uses persisted fixed fractions and convex weights. Strict
replay instantiates the stored program rather than current code defaults.

For equivalence to an interval `(lower, upper)`, the null is the union of the
two outside regions. EvidenceTree runs one greater-than child process at the
lower boundary and one less-than child at the upper boundary. The
verification's e-process is their minimum; the claim-level evidence is defined
in the next section.

Anytime validity applies to repeated looks after the claim and provider plan
are frozen. It does not license outcome-dependent claim construction, changing
the endpoint after activation, or reusing exploratory observations.

## Replications of one claim

The multiplicity unit is the claim, identified by the digest of its
scientific content. One claim may be tested through several verifications,
each bound to a distinct one-shot resource. The claim-level evidence is the
product of its verifications' e-processes: a replication starts from the
accumulated log e-value of the claim's closed verifications and the claim is
supported when the running product crosses `1 / alpha_i`.

The product is a valid e-process for the claim under sequential composition:
the earlier verifications' terminal values are fixed when a replication
activates, and the replication's provider owes the same conditional-null
contract given everything already observed — including the earlier outcomes.
Deciding to replicate after seeing an unfavorable result is optional
continuation, which e-processes license; discarding that unfavorable result is
not, so a replication's baseline must equal the claim's full accumulated
evidence, and strict replay checks it. A supported claim cannot be re-tested:
its decision is spent, and re-testing a discovery would change the unit whose
false discovery rate the family controls. Each claim runs at most one
verification at a time, which keeps its e-process one sequentially composed
stream.

## Across claims

Verifications of distinct claims may be active concurrently. A claim enters
the family once, at its first activation, in registration order. Registration
atomically assigns the next claim index `i` and freezes the local level.

With `gamma_i = 6 / (pi^2 i^2)`:

```text
Alpha spending: alpha_i = alpha * gamma_i
async-e-LOND:   alpha_i = alpha * gamma_i * (K_i + 1)
```

`K_i` counts the claims already supported when claim `i` registers — never
claims that are registered but still pending. Counting pending registrations
as discoveries provably breaks the false-discovery-rate bound; counting only
completed discoveries is the async-e-LOND rule of Xu and Ramdas (AISTATS
2024, Section 5). In its stated asynchronous model, the result gives
pointwise FDR control for the launched and completed discovery sets under
arbitrary dependence among the claims' e-values. EvidenceTree does not claim
control of the expected supremum of the false discovery proportion over time.
Its provider contracts must continue to preserve claim-level e-value validity
under the actual adaptive launch, scheduling, and completion history. A
stopped claim-level e-value does not become the initial wealth of a different
claim. Only the completed support indicator changes the allocation history,
and a recorded support can never leave the family's accounting set.

One run is one error-control family. The host, not the adaptive investigator,
decides when a new run is scientifically justified. Starting a new run resets
the procedure. EvidenceTree does not prevent an investigator from obtaining a
fresh allocation through a new run, so the trusted host must keep every related
claim in the same family.

Under valid claim-level e-values, alpha spending controls the probability of
any false support. Async-e-LOND controls the online false discovery rate under
arbitrary dependence. Arbitrary-dependence robustness does not repair an
invalid post-selection e-value; each provider still owes the conditional-null
contract given the full adaptive search history.

## Stateful resource boundary

Successful preparation binds one provider resource to one compiled claim.
Activation alone consumes an index and fixes `alpha_i`. Collection can begin
only after the activation event is durable, and only the bound provider can
supply values through the service interface.

The persisted plan is authoritative after preparation. Before activation and
collection, the runtime asks the provider to confirm the same resource binding
again. It checks observation type, finite support, position and ID consistency,
sample cap, threshold crossing, and terminal state.
An exhausted stream closes as inconclusive. A pre-activation cancellation uses
no index, and the service does not release that resource within the run. A
provider must persist its `ResourceBinding` to prevent reuse across runs.

The provider must return the same observation value for an ID when collection
is retried after interruption. Exact duplicates are idempotent; conflicting
duplicates fail. A provider exception leaves the verification active so the
host can repair it and resume without pretending the activated test never
happened.

## External obligations

Neither compilation nor replay establishes that:

- the investigator truly lacked another route to the confirmation resource;
- the declared allocation, intervention, and measurement were executed;
- the endpoint has the stated scientific meaning;
- the support bounds are true rather than merely enforced numerically;
- missingness or selection preserves the conditional-null inequality; or
- a `declared_access_mode="gated"` provider is actually isolated by credentials.

A digest binds bytes and detects inconsistent changes. It is not a signature,
data-lineage proof, or scientific argument. `SUPPORTED` means that the declared
null crossed its evidence threshold under this contract. `INCONCLUSIVE` is not
evidence that the null is true.

Primary statistical references:

- Ian Waudby-Smith and Aaditya Ramdas, *Estimating means of bounded random
  variables by betting*, JRSS B 86(1), 2024.
- Ziyu Xu and Aaditya Ramdas, *Online multiple testing with e-values*, 2024.
