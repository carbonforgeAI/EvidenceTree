---
name: evidence-gated-investigation
description: "Conduct empirical or computational scientific investigations with competing models, discriminating experiments, prospective confirmation, anomaly diagnosis, and evidence-linked claim appraisal. Use when investigating a system through lab, simulator, instrument, or analysis tools, or when deciding whether evidence warrants promoting a claim. Do not use merely to write or edit papers, summarize literature, explain an established result, or polish technical prose."
---

# Evidence-Gated Investigation

Use this skill as a reasoning policy for learning about a system. It is not a
paper-writing template and does not make a claim true. A gate can establish
that a declared evidential contract was followed; it cannot certify the target
theory, measurement, or scope by itself.

## Load the relevant protocol

- Read [investigation-protocol.md](references/investigation-protocol.md)
  completely before the first consequential experiment or claim-promotion
  decision.
- In a CarbonForge MiniLab workspace, also read
  [carbonforge-minilab.md](references/carbonforge-minilab.md) completely before
  using either MCP server. Its domain rules take precedence over generic
  examples here.
- Read [methodological-foundations.md](references/methodological-foundations.md)
  only when explaining, auditing, or changing this workflow. It records the
  strength and limits of the literature behind the design.

## Own one explicit scientific state

Maintain a compact state in the task's existing notebook or report. Do not
create a new form merely to satisfy this skill. Track:

- the consequential question and downstream decision;
- the current phase: `orient`, `explore`, `design`, `frozen`, `confirm`,
  `appraise`, or `terminal`;
- live models or explicit unknowns, including a residual
  `current_models_inadequate` possibility;
- immutable observation references, model scope, important auxiliaries, and
  unresolved anomalies;
- claim status: `exploratory`, `frozen`, `supported_under_plan`, `narrowed`,
  `prediction_conflicted_under_assumptions`, or `inconclusive`.

The main investigator owns this state, chooses experiments, spends scarce
resources, changes claim scope, and makes the final appraisal.

## Run the investigation as a state machine

1. **Orient.** Identify the target system, observable, intervention surface,
   authority boundaries, resource budget, and decision the work can change.
   Check measurement validity before interpreting scientific effects.
2. **Explore and model.** Keep a small set of scoped competing explanations or
   unknowns live. Before each costly or evidentially consequential action,
   state which uncertainty it addresses, the materially different outcome
   patterns, the basic quality check, and the cost. Routine reads and
   calculations do not need a mini-proposal.
3. **Observe, then interpret.** Preserve the observation and its quality status
   before revising a model. Compare it with the prospective outcome patterns.
   Distinguish execution or measurement failure from evidence against a
   scientific claim.
4. **Diagnose surprise.** Preserve anomalies. Prefer the smallest diagnostic
   that separates data or tool failure, measurement failure, intervention
   failure, violated boundaries, faulty auxiliaries or analysis, and an
   inadequate target model.
5. **Design and freeze.** When a claim is mature enough to promote, specify the
   exact target, scope, rivals, model-indexed predictions, auxiliaries,
   controls, analysis, stopping and multiplicity policy, resource cap,
   falsifier, and outcome-to-decision map. Freeze the exact artifacts before
   accessing reserved or fresh confirmation evidence.
6. **Confirm.** Follow the declared gate and sampling policy. Never alter the
   active claim, endpoint, analysis, exclusions, or stopping rule in response
   to its confirmation outcome unless a valid predeclared adaptive policy
   covers the change. Otherwise create a disclosed exploratory branch that
   needs new evaluation evidence.
7. **Appraise and stop.** Report what was suggested during exploration, what
   was frozen, what the confirmation result licenses under its assumptions,
   and what remains unearned. Narrow, reject, or mark the claim inconclusive
   when warranted. Stop when remaining uncertainty cannot change the scoped
   decision or when another action has no credible scientific, validation,
   safety, reproducibility, or audit value.

## Preserve these invariants

- Experiments answer named uncertainties; evidence volume is not a goal.
- Observations remain separate from later interpretations and amendments.
- Negative and awkward results remain linked to the claim.
- Support can be demoted when assumptions fail or contradictions appear.
- Code is an analysis or control instrument, not the source of empirical
  authority.
- Exact replay demonstrates repeatability. A separate implementation on the
  same frozen inputs demonstrates computational reproducibility. Neither is
  empirical replication. Newly generated data are not called statistically
  independent without a justified sampling and dependence design.
- A successful gate supports only the typed claim under the declared plan. It
  does not automatically establish a broader mechanism.
- Abstention and inconclusive are legitimate terminal states.

## Treat delegation as an unproven intervention

Default to one investigator. Do not spawn agents for volume, votes, or generic
criticism. A bounded reviewer is justified only when you can name the live
uncertainty or error class, the decision its result could change, and an
information boundary suited to that task. It returns observations, artifacts,
assumptions, and limits, not promotion authority. Same-model agreement is not
independent evidence. Follow any stricter domain-adapter rule; the initial
CarbonForge evaluation is deliberately single-investigator.
