# EvidenceTree

EvidenceTree is a stateful verification service for adaptive investigators. An
LLM, a human, AIDE, or another scientific agent may explore however it wants.
When it asks to verify a claim, EvidenceTree binds that claim to a protected
confirmation resource, compiles a prospective e-value test, and owns the test
until it closes.

The compact mental model is:

```text
adaptive investigator                  trusted host
        |                                  |
        | Claim                            | ConfirmationProvider
        v                                  v
                 EvidenceTree service
 request_verification -> activate -> collect -> status
```

The investigator never submits confirmatory values. A host-registered
`ConfirmationProvider` owns the measurement contract, protocol, and outcome
stream. EvidenceTree owns compilation, activation order, local alpha,
e-process state, closure, and the append-only ledger.

## Why a service, not a test function?

A function can calculate an e-value from values the caller supplies. It cannot
establish that the claim was frozen before those values were opened.
EvidenceTree therefore keeps authoritative state:

```text
PREPARED -> ACTIVE -> SUPPORTED
                   -> INCONCLUSIVE
PREPARED -> CANCELLED
```

- `request_verification` asks the provider for its declaration, compiles it
  with the claim, asks the provider to reserve the resource, and writes one
  `verification_prepared` event. A compiler error reserves nothing and writes
  no verification event. Repeating an identical successful request returns the
  same deterministic ID without preparing, reserving, or writing again.
- `activate` registers the claim in the online-testing family on its first
  activation, freezing the next claim index and local alpha from the
  discoveries completed at that moment (async-e-LOND; Xu and Ramdas, AISTATS
  2024). Activating a replication of an unsupported claim resumes the frozen
  allocation and accumulated evidence. Activation does not read an outcome.
- `collect` presents the resource binding over the trusted provider channel and
  records observations until support, the sample cap, or stream exhaustion.
  An optional per-call observation bound lets one client interleave collection
  across concurrently active claims.
- `cancel` is legal only before activation and consumes no testing index. The
  service will not rebind the resource within that run. Preventing reuse across
  runs requires the provider to persist its one-shot `ResourceBinding`.

The multiplicity unit is the claim, identified by the digest of its scientific
content. Verifications of distinct claims may be active concurrently; each
claim runs at most one verification at a time, and a supported claim cannot be
re-tested. e-processes handle repeated looks within a verification;
multiplying a claim's e-processes across fresh one-shot resources handles
replication; alpha spending or async-e-LOND handles the family of claims.
Because a claim's local alpha counts only discoveries completed when it
registers — never pending registrations — concurrent activity keeps the
family's anytime FDR guarantee under arbitrary dependence.

## Python example

The host implements one provider for each protected confirmation resource:

```python
from collections.abc import Iterable

from evidence_tree import Claim
from evidence_tree.ir import MeasurementContract, ObservationModel, VerificationProtocol
from evidence_tree.provider import (
    ConfirmationObservation,
    ConfirmationPlan,
    ResourceBinding,
)


class BenchmarkProvider:
    provider_id = "benchmark-service"
    resource_id = "gpu/held-out-shard-7"

    def __init__(self):
        self._reservation = None

    def prepare(self, claim: Claim) -> ConfirmationPlan:
        # This method declares the test but must not inspect outcomes.
        contract = MeasurementContract(
            contract_id="energy-difference-v1",
            endpoint="energy difference (J/token)",
            experimental_unit="one matched workload pair",
            observation=ObservationModel("bounded_scalar", -1.0, 1.0),
            measurement="candidate minus baseline energy per token",
            support_justification="the adapter rejects values outside [-1, 1]",
            conditional_null_assumption=(
                "under the null, each next difference has conditional mean "
                "at least -0.10"
            ),
        )
        protocol = VerificationProtocol(
            design_id="energy-test-v1",
            method="prospective matched benchmark",
            comparison="candidate versus baseline",
            measurement_contract_id=contract.contract_id,
            experimental_allocation={"order": "provider-fixed"},
            information_boundary="the shard is unavailable before activation",
            maximum_observations=100,
        )
        return ConfirmationPlan(
            provider_id=self.provider_id,
            provider_version="1",
            resource_id=self.resource_id,
            declared_access_mode="gated",
            measurement_contract=contract,
            protocol=protocol,
        )

    def reserve(self, binding: ResourceBinding) -> None:
        # Persist this compare-and-set in a production provider database.
        if self._reservation is None:
            self._reservation = binding
        elif self._reservation != binding:
            raise RuntimeError("resource already reserved")

    def stream(
        self, binding: ResourceBinding
    ) -> Iterable[ConfirmationObservation]:
        # The authenticated service channel presents the persisted binding.
        if binding != self._reservation:
            raise ValueError("unknown resource binding")
        for index, value in enumerate(read_protected_shard(), start=1):
            yield ConfirmationObservation(index, f"pair-{index:03d}", value)
```

Trusted host code creates the service. The investigator-facing tool supplies
only a claim and the advertised resource ID:

```python
from evidence_tree import Claim, ELOND, EvidenceTree, OneSidedHypothesis

provider = BenchmarkProvider()
tree = EvidenceTree.create("runs", providers=[provider], procedure=ELOND(0.05))

claim = Claim(
    statement="The candidate saves more than 0.10 J/token on average.",
    population="the declared serving workload",
    endpoint="energy difference (J/token)",
    estimand="mean",
    hypothesis=OneSidedHypothesis(direction="less", null_boundary=-0.10),
)

request = tree.request_verification(claim, resource_id=provider.resource_id)
if not request.ok or request.verification_id is None:
    raise ValueError([item.to_dict() for item in request.diagnostics])

tree.activate(request.verification_id)
result = tree.collect(request.verification_id)
tree.finish()

print(result.state, result.e_value)
```

A complete executable example is in
[`examples/resource_gated_demo.py`](examples/resource_gated_demo.py). For the
claim-level family, run
[`examples/async_walkthrough.py`](examples/async_walkthrough.py), which
narrates two claims registering before either finishes, a replication carrying
its predecessor's evidence, the `K + 1` boost a later claim receives, and the
refusal to re-test a supported claim:

```bash
uv run python -m examples.async_walkthrough
uv run evidence-tree verify runs/async-walkthrough/<run-id>
```

## The agent-facing tool surface

An agent integration should expose narrow RPC or tool wrappers around:

```text
resources()
request_verification(claim, resource_id)
activate(verification_id)
collect(verification_id)
status(verification_id)
cancel(verification_id)
```

Do not give the investigator process the provider object, its credentials, or
its protected data. In-process Python enforces lifecycle order but is not a
security boundary. `declared_access_mode="gated"` records a deployment claim;
it does not prove that isolation exists. A real gated deployment places the
provider behind credentials or a process boundary unavailable to the
investigator.

The trusted host also owns run creation. One run is one FWER or e-LOND family;
creating a fresh run resets that error-control history. An agent must not be
allowed to split related claims across new runs to obtain fresh alpha.

This is why EvidenceTree need not orchestrate the LLM. The investigator can
use NumPy, SciPy, code execution, web search, or a domain-specific controller.
Validity does not depend on restricting that exploration. It depends on the
investigator lacking any route to the confirmation resource except the
stateful EvidenceTree service.

## MCP server

The optional MCP extra exposes the service as nine focused tools:

```text
list_resources          get_state              get_verification
request_verification    activate_verification  collect_verification
cancel_verification     finish_run              verify_ledger
```

The server intentionally has no tool for submitting observations, test
statistics, p-values, or e-values. `collect_verification` only drains the
provider that the trusted host bound before activation.

An MCP process is bootstrapped by a trusted `module:callable` factory. The
factory returns either an `EvidenceTree` service or `MCPHost`:

```python
import os
from pathlib import Path

from evidence_tree import ELOND, EvidenceTree
from evidence_tree.mcp_server import MCPHost


def build_host() -> MCPHost:
    providers = build_production_confirmation_providers()
    run_dir = Path(os.environ["EVIDENCE_TREE_RUN_DIR"]).resolve()
    if (run_dir / "manifest.json").is_file():
        tree = EvidenceTree.resume(run_dir, providers=providers)
    else:
        tree = EvidenceTree.create(
            run_dir.parent,
            run_id=run_dir.name,
            providers=providers,
            procedure=ELOND(0.05),
        )
    return MCPHost(
        tree=tree,
        workspace="/workspace/research-repo",
        git_policy="require-clean",
    )
```

Run it over stdio with:

```bash
uv run --extra mcp evidence-tree mcp \
  --factory your_package.evidencetree_host:build_host \
  --workspace /workspace/research-repo \
  --git-policy require-clean
```

The factory, not the model, owns provider credentials, run creation or
resumption, the testing family, and compiler policy. Persistence is a factory
contract: a custom factory that ignores `EVIDENCE_TREE_RUN_DIR` can create a
new family on every MCP restart. A resuming factory must reconstruct providers
capable of honoring every persisted `ResourceBinding`.

For a production run, install the factory/provider package in the same trusted
Python environment as EvidenceTree. Do not place it in the scientific
workspace: an investigator that can write that workspace could modify the
provider used after a restart. Likewise, do not put provider secrets in the
environment that the investigator process inherits; load them inside an
external service or through a credential mechanism unavailable to it.

Any MCP client can use this server. The LLM campaigns of the paper ran the
Codex CLI as the investigator, and the package ships that integration: the
launcher `evidence-tree discover` (see its `--help`) and the hook templates in
`.codex/`.

### Git policy

EvidenceTree never stages, commits, resets, pushes, or rewrites Git history.
The MCP host accepts three read-only policies:

- `off`: do not attach or enforce a scientific Git checkpoint;
- `record`: attach HEAD, cleanliness, and changed paths to the frozen claim;
- `require-clean`: require a clean repository and require the same HEAD at
  request, activation, and collection.

The checkpoint is stored under
`claim.metadata.evidence_tree_git_checkpoint`, so the existing compiled claim,
resource binding, and ledger transitively bind the scientific verification to
the commit. Git remains the versioned research workspace; EvidenceTree remains
the append-only epistemic record. External artifacts should still be stored by
content hash rather than committed merely to satisfy this policy.

The v0.5 service allows verifications of distinct claims to be active
concurrently. The MCP server is the single transactional authority for the
family: registration atomically freezes each claim's index and local alpha
from completed discoveries only, which is exactly the async-e-LOND rule, so
parallel investigators that share this server spend multiplicity budget
correctly without coordinating with each other.

## What the compiler consumes

The investigator owns `Claim`: statement, population, endpoint, estimand, and
hypothesis. The provider owns `MeasurementContract` and
`VerificationProtocol`: the observation model, support, unit, allocation,
information boundary, and sample cap. The service owns `CompilerPolicy`.

The compiler interprets a small set of fields: estimand and hypothesis,
observation kind and bounds, the sample cap, and compiler policy. It also checks
endpoint and contract IDs for exact string equality. It does not infer semantic
identity from those strings.

The remaining declarations are opaque to the compiler. Population, scientific
statement, experimental unit, method, comparison, allocation object,
measurement description, support justification, conditional-null explanation,
information boundary, and metadata are frozen for provider execution and
human/model review. Their JSON structure is validated, but their scientific
meaning is not parsed or proved.

The resulting IR is an intermediate representation because it sits between a
scientific declaration and executable statistical state. Compilation is the
deterministic lowering from that declaration to a complete `VerificationIR`
and `EProcessIR`, or to structured diagnostics. The authoritative service does
this lowering internally; the agent cannot choose an e-process implementation.

The standalone command validates a canonical `CompileRequest` without creating
a run. Its JSON object contains `ir_version`, `claim`, `measurement_contract`,
and `protocol`; it is not a serialized `ConfirmationPlan`:

```bash
evidence-tree compile request.json
```

It exits `0` with a compiled artifact or `2` with deterministic diagnostics.
It is an administrative/compiler interface, not the resource-gated execution
path.

## Guarantees and obligations

EvidenceTree enforces and replays:

- exact, versioned declarations and compiler output;
- prepare-before-activate-before-collection ordering;
- resource uniqueness within a run and one active verification per claim;
- registration-time FWER or async-e-LOND allocation from completed supported
  claims only, frozen across replications;
- the accumulated claim-evidence baseline of every replication;
- observation identity, numeric support, sample cap, and immediate closure;
- reconstruction of every built-in e-process update from schema-v5 events.

EvidenceTree cannot determine whether the provider's prose is true, whether
the measurement implements the intended construct, whether physical execution
was faithful, or whether the conditional-null assumption holds. A deployment
that also gives the investigator direct confirmation credentials defeats the
resource boundary even if its trace replays perfectly.

Cross-run one-shot behavior is a provider obligation. The provider must
persistently compare-and-set each `ResourceBinding`; replay cannot establish
that an external reservation occurred.

See [the service architecture](docs/architecture.md),
[the statistical contract](docs/statistical-contract.md), and
[event schema v5](docs/event-schema.md).

## Install and test

```bash
python -m pip install -e .
evidence-tree verify runs/<run-id>

uv sync --extra dev --extra mcp
uv run pytest -q
uv run ruff check src tests examples
```

The core has no runtime dependencies. Discovery harnesses choose their own
scientific packages and tools. Python 3.10+ and Apache-2.0.

## Repository layout

| Path | Content |
| --- | --- |
| `src/evidence_tree/` | the runtime: compiler, e-processes, online allocation, ledger, replay, and MCP server |
| `docs/` | the service architecture, the statistical contract, and the event schema |
| `examples/` | library examples, and the hyperparameter study of the paper in `examples/hpo_mlp/` |
| `demos/uci-concrete/` | the UCI Concrete demonstration behind Figure 1 |
| `scripts/restart_policy_audit.py` | the all-null synthetic audit |
| `benchmarks/causalgame/` | the CausalGame campaign and the verifier of its evidence bundle |
| `benchmarks/llmservingsim_*/`, `slurm/`, `src/carbonforge_minilab_host/` | the LLMServingSim campaign: simulator runner, provider, scoring, and Slurm scripts |
| `demos/carbonforge-minilab/.agents/` | the skill that the agents of the CausalGame campaign received |
| `paper/` | the paper, the frozen records behind its numbers, and the build |
| `tests/` | the regression suite |

## Reproduce the workshop paper

The paper, its frozen records, and the code that regenerates every figure and
table are in `paper/`. From the repository root:

```bash
uv sync --frozen --extra dev --extra paper --extra mcp
make -C paper          # figures, tables, and paper/build/main.pdf
make -C paper verify   # regenerate every table input and compare it with Git
```

The build needs GNU Make and a TeX distribution with `latexmk`.
[`paper/README.md`](paper/README.md) lists the system packages, maps each
figure and table to the command that regenerates it, and gives the commands
that rerun the experiments themselves (`make -C paper synthetic-audit` and
`make -C paper hpo-sweep`).

The `paper/` directory is outside the lint surface (`ruff check src tests
examples`), but it builds and verifies against this branch.
