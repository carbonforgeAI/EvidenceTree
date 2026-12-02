# Investigation protocol

This protocol operationalizes a pluralist, iterative investigation. It is not
a universal scientific method. Adapt it to the domain while preserving the
exploration-confirmation boundary and the observation-to-claim lineage.

## Minimal state contract

Use the task's existing notebook, report, or state system. Update at scientific
checkpoints, not after every tool call.

```yaml
always:
  question: consequential uncertainty being resolved
  decision: downstream choice the investigation can change
  phase: orient | explore | design | frozen | confirm | appraise | terminal
  live_models_or_unknowns: compact identifiers and scopes
  observation_refs: immutable evidence seen so far
  claim_status: exploratory | frozen | supported_under_plan | narrowed | prediction_conflicted_under_assumptions | inconclusive
at_scientific_checkpoint:
  observation_quality: passed_declared_checks | uncertain | failed
  observation: result recorded without retrospective interpretation
  interpretation_update: what changed and why
  anomalies: preserved unresolved mismatches
at_design_or_freeze:
  model_boundaries: intended domains of application
  auxiliaries: measurement, intervention, and background assumptions
  estimand_and_intervention: exact confirmatory target
  outcome_map: model-indexed predictions and result-to-update mapping
  cost_and_resource: time, data, hardware, or confirmation resource
  analysis_and_stopping: frozen inferential policy
at_terminal:
  stop_reason: why more work cannot change the scoped decision
```

Do not overwrite an earlier prediction when a model changes. Add a versioned
amendment linked to the observation that motivated it.

## Orient and validate the instrument

1. State the target system, population or operating region, observables, and
   intervention surface.
2. Name the decision that the investigation can affect. If there is no decision
   yet, name the discovery or measurement objective.
3. Identify which source is authoritative for observations and which files are
   editable copies.
4. Check units, support, calibration, missingness, execution semantics, and
   resource accounting before giving observations a scientific interpretation.
5. Separate access control from scientific validity. An inaccessible datum may
   still be poorly measured; an accessible simulator may still be a valid
   instrument for a scoped claim.

## Build scoped alternatives

Keep a tractable set rather than an arbitrary fixed number. For each candidate,
record:

- target and purpose;
- mechanism or mathematical representation;
- operating region and boundary conditions;
- relevant auxiliaries and idealizations;
- predicted observable patterns under candidate interventions;
- plausible failure modes and what would count against it.

Include a null or negligible-effect model when meaningful, a reversal when the
domain permits it, and `current_models_inadequate`. The list is never certified
as exhaustive. Rank models only to guide experiments; do not collapse to one
story before an observation discriminates among them.

## Choose a consequential experiment

For each affordable candidate design, make a qualitative outcome table:

```text
design | model A pattern | model B pattern | null/reversal pattern
       | quality check | decision changed by each outcome | cost
```

Reject unsafe or infeasible designs. If the target is causal, reject designs
that do not identify the intervention contrast under named assumptions. Then
choose the design with the best expected decision value when probabilities and
utilities are defensible. Otherwise use a declared proxy such as separation of
the leading models, expected information, calibration, or model criticism.
Never invent numerical priors or utilities to create false precision.

A broad sweep is justified only when mapping the response surface is itself the
live objective. Otherwise prefer a controlled contrast that makes the candidate
models predict materially different outcomes.

## Record before updating

After execution:

1. record the raw observation reference, configuration, units, and quality
   status;
2. compare the observation with each prospective pattern;
3. update model ranking, boundaries, and uncertainty;
4. disclose analysis choices that materially affect the update;
5. identify the next uncertainty, or stop.

A tool error, malformed receipt, failed control, or invalid measurement is not
evidence for or against the scientific model. It is evidence about the
instrument or execution path until repaired or localized.

## Diagnose a consequential anomaly

Preserve the original mismatch. Ask which of these overlapping branches could
explain it:

1. data corruption or execution failure;
2. measurement or calibration failure;
3. failed intervention or control;
4. violated boundary condition;
5. faulty auxiliary model or analysis;
6. inadequate target model;
7. unmodeled phenomenon.

Choose the least costly diagnostic whose outcomes separate the consequential
branches. A repair fitted to the anomaly is exploratory until tested by another
suitably error-sensitive observation.

## Freeze a confirmation capsule

Freeze only when the measurement is adequate, the claim is scoped, a relevant
rival or null is explicit, and a feasible test could reveal a material error.
Where applicable, bind:

- exact statement, population, intervention, comparator, endpoint, transform,
  estimand, direction, and smallest material difference;
- model-indexed outcome patterns and a result-to-decision map;
- measurement, assignment, intervention-fidelity, quality, exclusion, and
  support rules;
- analysis, uncertainty interpretation, stopping rule, maximum resource use,
  and multiplicity or selection policy;
- model boundaries, auxiliaries, falsifiers, known adverse evidence, and
  unresolved anomalies;
- immutable raw-data, code, environment, and artifact identifiers.

Early exploration needs only a lightweight purpose and, when defensible, rough
outcome patterns. Do not turn every exploratory action into a preregistration
form. The strict typed capsule belongs at claim promotion.

## Confirm and appraise

Use only evidence authorized by the frozen capsule. Repeated looks require a
fixed-sample or sequential policy valid for those looks under its assumptions.
Multiple claims, selected endpoints, and adaptive analyses require their own
declared accounting. Freshness does not repair invalid measurement, weak power
against the relevant error, or an outcome-induced claim.

Interpret terminal states narrowly:

- `supported_under_plan`: the typed claim crossed its declared evidential rule
  under the plan and assumptions;
- `prediction_conflicted_under_assumptions`: the observation was informative
  against the frozen prediction, conditional on quality and auxiliaries;
- `narrowed`: evidence licenses a smaller operating region or weaker statement;
- `inconclusive`: the resource did not justify support or contradiction;
- abstention: no mature claim warranted promotion.

Never translate an inconclusive result into evidence of no effect. Never
translate support for one endpoint into proof of an unrestricted mechanism.

## Name reproducibility claims precisely

- Exact code on identical inputs is a repeatability check.
- A separately written implementation on identical data and a frozen
  specification tests computational reproducibility or implementation
  separation.
- A reserved holdout used for a prospectively frozen claim supplies
  confirmation evidence.
- Newly generated data that would be diagnostic under either outcome supplies
  empirical replication.

Record `agent_unseen`, `reserved`, `newly_generated`, and
`independent_sample` separately. Reserve statistical independence for a
sampling and dependence design that warrants it.

## Stop without manufacturing work

Before another experiment, artifact, abstraction, robustness analysis, or
reviewer, ask which live uncertainty or decision it can change. Continue only
when the expected scientific, validation, safety, reproducibility, or audit
value justifies its cost. Stop after the declared evidential threshold is met
and residual uncertainty cannot alter the scoped decision, or stop
inconclusive when resources cannot resolve it.
