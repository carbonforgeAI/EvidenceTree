# Methodological foundations and limits

This is a targeted integrative map, not a systematic review or a proof of one
universal scientific method. The full project review is in
`docs/evidence-gated-investigation-literature-review.md` in the source
repository. The exact Codex state machine remains an agent-design hypothesis
that must be evaluated.

## Convergent principles

- Iterative model construction and criticism are supported by work on multiple
  working hypotheses, strong inference, model-based reasoning, and Bayesian
  model checking. These sources support keeping credible rivals live, while
  criticism of strong inference cautions that alternatives are never exhaustive:
  [Chamberlin 1890](https://doi.org/10.1126/science.ns-15.366.92),
  [Platt 1964](https://doi.org/10.1126/science.146.3642.347),
  [Davis 2006](https://escholarship.org/uc/item/88f9r3j5), and
  [Gelman and Shalizi 2013](https://doi.org/10.1111/j.2044-8317.2011.02037.x).
- Exploratory and confirmatory work have complementary roles. Prospective
  specification exposes which choices preceded outcomes, but preregistration
  does not repair weak theory, measurement, or design:
  [Tukey 1980](https://doi.org/10.1080/00031305.1980.10482706),
  [Nosek et al. 2018](https://doi.org/10.1073/pnas.1708274114), and
  [Szollosi et al. 2020](https://doi.org/10.1016/j.tics.2019.11.009).
- A favorable result is more informative when the probe could expose a
  relevant error. Predictions depend on target theory plus measurement and
  other auxiliaries, so surprise calls for diagnosis rather than automatic
  falsification: [Mayo and Spanos 2006](https://doi.org/10.1093/bjps/axl003)
  and [Duhem 1906/1954](https://doi.org/10.1515/9780691233857).
- Experiment choice can be framed by expected information or utility, but any
  optimum is conditional on the model space, prior, utility, cost, and causal
  identification assumptions:
  [Lindley 1956](https://doi.org/10.1214/aoms/1177728069),
  [Chaloner and Verdinelli 1995](https://doi.org/10.1214/ss/1177009939), and
  [Holland 1986](https://doi.org/10.1080/01621459.1986.10478354).
- Sequential validity is conditional. Confidence sequences and e-processes can
  permit repeated looks under stated filtration and model assumptions; they do
  not validate an outcome-induced claim or invalid measurement:
  [Howard et al. 2021](https://doi.org/10.1214/20-AOS1991) and
  [Ramdas et al. 2023](https://doi.org/10.1214/23-STS894).
- Defensible analysis choices can create method uncertainty. Multiverse and
  specification-curve methods expose hinge choices but do not make the set of
  results a probability distribution:
  [Steegen et al. 2016](https://doi.org/10.1177/1745691616658637) and
  [Simonsohn et al. 2020](https://doi.org/10.1038/s41562-020-0912-z).
- Preserving anomalies and testing their source is consistent with empirical
  study of laboratory reasoning and model criticism:
  [Dunbar 2000](https://doi.org/10.1016/S0193-3973(99)00050-7).
- Provenance makes an inference inspectable, not true. Raw data, code,
  parameters, versions, and derivation links support repeatability and
  reproducibility:
  [Peng 2011](https://doi.org/10.1126/science.1213847),
  [Sandve et al. 2013](https://doi.org/10.1371/journal.pcbi.1003285), and
  [W3C PROV-O](https://www.w3.org/TR/prov-o/).

## Conditional and contested components

- There is no scholarly consensus on one context-free scientific method; see
  the [Stanford Encyclopedia of Philosophy review](https://plato.stanford.edu/entries/scientific-method/).
- Registered Reports and preregistration can reduce some degrees of freedom and
  improve transparency, but empirical comparisons do not establish universal
  truth or replicability gains. Their value depends on theory, measurement,
  detail, adherence, and how deviations are handled.
- Fixed-family, online, Bayesian, likelihood, randomization, and other
  inferential policies offer different guarantees under different assumptions.
  The workflow requires an explicit justified interpretation, not allegiance
  to one school or a universal threshold.
- Exact replay, implementation separation, reserved confirmation, newly
  generated observations, and statistically independent sampling are different
  properties. Do not collapse them into the word "replication."

## Agent-design inferences still requiring evaluation

Human work on adversarial collaboration, minority dissent, hidden profiles,
social influence, and automation bias motivates structured information
boundaries. It does not prove that same-model subagents improve scientific
reasoning:
[Mellers et al. 2001](https://doi.org/10.1111/1467-9280.00350),
[Nemeth et al. 2001](https://doi.org/10.1002/ejsp.58),
[Stasser and Titus 1985](https://doi.org/10.1037/0022-3514.48.6.1467),
[Lorenz et al. 2011](https://doi.org/10.1073/pnas.1008636108), and
[Bucinca et al. 2021](https://doi.org/10.1145/3449287).

Therefore:

- treat this skill's phase model, state contract, action gate, and stop rule as
  testable engineering choices;
- evaluate the single-investigator skill against an uncontaminated baseline;
- add a bounded design reviewer or computational auditor only after measuring
  its marginal error detection, cost, and failure modes;
- never treat agent agreement, shared-context reinterpretation, or fluent prose
  as independent empirical evidence.
