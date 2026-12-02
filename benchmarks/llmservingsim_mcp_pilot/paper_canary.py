"""Live LLMServingSim instrument plus sealed EvidenceTree confirmation.

The exploratory surface is the raw two-tool pilot.  Confirmation uses fresh
provider-owned workload seeds, a disjoint cache namespace, and the typed
serving-claim compiler.  The investigator receives only aggregate
EvidenceTree state from confirmation; native confirmation artifacts and
simulator paths remain below the private scratch subtree.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from carbonforge_minilab_host.servingsim.claims_v2 import (
    ServingEvidenceTreeFacade,
)
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    FileContentAddressedCache,
)
from carbonforge_minilab_host.servingsim.provider_v2 import (
    ConfirmationResourceSpec,
    FactorialRound,
    PinnedSimulatorExecutor,
    SealedConfirmationProvider,
    WorkloadSpec,
)
from carbonforge_minilab_host.servingsim.schema import (
    WorkloadFactors,
    canonical_factor_grid,
    canonical_json,
)
from evidence_tree import ELOND, EvidenceTree
from evidence_tree.ir import CompilerPolicy

from .pilot import PilotRuntime, ServingSimPilot

CANARY_RUN_ID = "llmservingsim-paper-canary"
CANARY_ALPHA = 0.05
CANARY_MAX_CLAIMS = 1
CANARY_CONFIRMATION_RESOURCES = 1
CANARY_COMPILER_POLICY = CompilerPolicy(betting_strategy="grid_mixture_v1")


def _sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _experiment_id(result: Mapping[str, Any]) -> str:
    digest = result.get("request_digest")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("exploratory result has no canonical request digest")
    return f"experiment-{digest[:24]}"


def _confirmation_design(confirmation_seed: int = 0) -> tuple[
    dict[str, WorkloadSpec], tuple[ConfirmationResourceSpec, ...], str
]:
    """Create a fixed schedule of fresh, private simulator workloads."""

    if isinstance(confirmation_seed, bool) or not isinstance(confirmation_seed, int):
        raise ValueError("confirmation_seed must be a non-negative integer")
    if confirmation_seed < 0:
        raise ValueError("confirmation_seed must be a non-negative integer")

    catalog: dict[str, WorkloadSpec] = {}
    resources: list[ConfirmationResourceSpec] = []
    # Each episode receives a disjoint block. The block is much larger than
    # the 80 scheduled workloads, so tapes cannot overlap.
    generator_index = 10_000 + 1_000 * confirmation_seed

    def add(
        resource_index: int,
        purpose: str,
        position: int,
        context: WorkloadFactors,
    ) -> str:
        nonlocal generator_index
        key = f"sealed-r{resource_index + 1}-{purpose}-{position:03d}-{generator_index}"
        catalog[key] = WorkloadSpec(
            workload_key=key,
            generator_index=generator_index,
            realization=generator_index,
            context=context,
        )
        generator_index += 1
        return key

    grid = canonical_factor_grid()
    for resource_index in range(CANARY_CONFIRMATION_RESOURCES):
        target_schedule = tuple(
            add(resource_index, "target", position, grid[position % len(grid)])
            for position in range(16)
        )
        rounds: list[FactorialRound] = []
        for round_index in range(8):
            rounds.append(
                FactorialRound(
                    {
                        context: add(
                            resource_index,
                            f"round-{round_index + 1}",
                            context_index,
                            context,
                        )
                        for context_index, context in enumerate(grid)
                    }
                )
            )
        resources.append(
            ConfirmationResourceSpec(
                resource_id=f"paper-canary-sealed-{resource_index + 1}",
                target_schedule=target_schedule,
                factorial_rounds=tuple(rounds),
                factor_pair_draws={
                    "prefix_reuse": (0, 1, 2, 3, 0, 1, 2, 3),
                    "arrival_pattern": (0, 1, 2, 3, 0, 1, 2, 3),
                    "request_mix": (0, 1, 2, 3, 0, 1, 2, 3),
                },
            )
        )
    commitment = _sha256(
        {
            "catalog": [
                {
                    "workload_key": item.workload_key,
                    "generator_index": item.generator_index,
                    "realization": item.realization,
                    "context": item.context.to_dict(),
                }
                for item in catalog.values()
            ],
            "resources": [
                {
                    "resource_id": item.resource_id,
                    "target_schedule": list(item.target_schedule),
                    "factorial_rounds": [
                        {
                            "workloads": {
                                canonical_json(context.to_dict()): workload_key
                                for context, workload_key in round_.workloads.items()
                            }
                        }
                        for round_ in item.factorial_rounds
                    ],
                    "factor_pair_draws": {
                        key: list(value) for key, value in item.factor_pair_draws.items()
                    },
                }
                for item in resources
            ],
        }
    )
    return catalog, tuple(resources), commitment


class ExperimentBoundPilotEvidence:
    """Bind every submitted claim to completed exploratory experiment IDs."""

    def __init__(self, pilot: ServingSimPilot, facade: ServingEvidenceTreeFacade) -> None:
        self.pilot = pilot
        self.facade = facade

    def _known_experiment_ids(self) -> set[str]:
        return {
            _experiment_id(record["result"])
            for record in self.pilot.trace_records()
            if record["method"] == "run_experiment"
        }

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return self.facade.list_serving_claim_templates()

    def register_serving_claim(
        self,
        raw_claim: dict[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        known = self._known_experiment_ids()
        if not evidence_experiment_ids or any(
            item not in known for item in evidence_experiment_ids
        ):
            return {
                "ok": False,
                "error": {
                    "type": "ValueError",
                    "message": (
                        "every evidence_experiment_id must name a completed "
                        "exploratory experiment from this episode"
                    ),
                },
            }
        return self.facade.register_serving_claim(raw_claim, evidence_experiment_ids)

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        if max_observations not in {None, 1}:
            return {
                "ok": False,
                "error": {
                    "type": "ValueError",
                    "message": "paper canary advances one sealed observation per call",
                },
            }
        return self.facade.advance_claim(claim_id, max_observations=1)

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        return self.facade.get_claim_state(claim_id)

    def list_claims(self) -> dict[str, Any]:
        return self.facade.list_claims()

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.facade.finish_run(summary)


class PaperCanaryFacade:
    """One public MCP facade with logically separate lab and evidence tools."""

    def __init__(
        self, pilot: ServingSimPilot, evidence: ExperimentBoundPilotEvidence
    ) -> None:
        self.pilot = pilot
        self.evidence = evidence

    def lab_status(self) -> dict[str, Any]:
        return self.pilot.lab_status()

    def run_experiment(
        self,
        prefix_reuse: str,
        arrival_pattern: str,
        request_mix: str,
        realization: int,
        policy_ids: list[str],
    ) -> dict[str, Any]:
        result = self.pilot.run_experiment(
            prefix_reuse=prefix_reuse,
            arrival_pattern=arrival_pattern,
            request_mix=request_mix,
            realization=realization,
            policy_ids=policy_ids,
        )
        return {
            "evidence_experiment_id": _experiment_id(result),
            "exploratory_result": result,
        }

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return self.evidence.list_serving_claim_templates()

    def register_serving_claim(
        self,
        raw_claim: dict[str, Any],
        evidence_experiment_ids: list[str],
    ) -> dict[str, Any]:
        return self.evidence.register_serving_claim(raw_claim, evidence_experiment_ids)

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        return self.evidence.advance_claim(claim_id, max_observations)

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        return self.evidence.get_claim_state(claim_id)

    def list_claims(self) -> dict[str, Any]:
        return self.evidence.list_claims()

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.evidence.finish_run(summary)


def build_paper_canary(
    *,
    run_root: Path,
    runtime: PilotRuntime,
    trace_path: Path,
    max_experiments: int,
    max_policy_evaluations: int,
    confirmation_seed: int = 0,
) -> tuple[PaperCanaryFacade, EvidenceTree]:
    pilot = ServingSimPilot(
        run_root=run_root,
        runtime=runtime,
        trace_path=trace_path,
        max_experiments=max_experiments,
        max_policy_evaluations=max_policy_evaluations,
    )
    catalog, resource_specs, design_commitment = _confirmation_design(
        confirmation_seed
    )
    private_root = run_root / "private"
    executor = PinnedSimulatorExecutor(
        run_root=private_root,
        engine=runtime.engine,
        image=runtime.image,
        source=runtime.source,
        python_deps=runtime.python_deps,
        catalog=catalog,
    )
    confirmation_cache = FileContentAddressedCache(
        private_root / "sealed-confirmation-cache"
    )
    providers = [
        SealedConfirmationProvider(
            spec=spec,
            catalog=catalog,
            executor=executor,
            cache=confirmation_cache,
            state_root=private_root / "sealed-confirmation",
        )
        for spec in resource_specs
    ]
    tree = EvidenceTree.create(
        private_root / "evidence-tree",
        providers=providers,
        run_id=CANARY_RUN_ID,
        procedure=ELOND(CANARY_ALPHA),
        compiler_policy=CANARY_COMPILER_POLICY,
        metadata={
            "benchmark": "llmservingsim_mcp_paper_canary",
            "confirmation_boundary": "fresh_provider_owned_simulator_workloads",
            "confirmation_design_sha256": design_commitment,
            "confirmation_seed": confirmation_seed,
        },
    )
    evidence = ExperimentBoundPilotEvidence(
        pilot,
        ServingEvidenceTreeFacade(
            tree,
            max_claims=CANARY_MAX_CLAIMS,
        ),
    )
    return PaperCanaryFacade(pilot, evidence), tree


def build_mcp_server(facade: PaperCanaryFacade) -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "the MCP extra is required; run with `uv run --extra mcp`"
        ) from error
    server = FastMCP(
        "llmservingsim_evidencetree_paper_canary",
        instructions=(
            "Use lab_status and run_experiment for unrestricted exploratory work on "
            "public raw artifacts. EvidenceTree confirmation is a separate boundary: "
            "list the typed claim templates, register one claim citing completed "
            "exploratory experiment IDs, and advance it one sealed observation at a "
            "time. Confirmation rows and simulator artifacts are never returned."
        ),
        log_level="WARNING",
    )
    read_only = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    mutation = ToolAnnotations(
        readOnlyHint=False, destructiveHint=True, openWorldHint=False
    )
    for function, title, tool_annotations in (
        (facade.lab_status, "Get live LLMServingSim lab status", read_only),
        (facade.run_experiment, "Run one exploratory matched experiment", mutation),
        (
            facade.list_serving_claim_templates,
            "List typed EvidenceTree serving claims",
            read_only,
        ),
        (
            facade.register_serving_claim,
            "Freeze and activate one EvidenceTree claim",
            mutation,
        ),
        (facade.advance_claim, "Advance sealed confirmation by one draw", mutation),
        (facade.get_claim_state, "Get aggregate EvidenceTree claim state", read_only),
        (facade.list_claims, "List aggregate EvidenceTree claims", read_only),
        (facade.finish_run, "Finish the EvidenceTree claim family", mutation),
    ):
        server.tool(
            title=title,
            annotations=tool_annotations,
            structured_output=True,
        )(function)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve the live LLMServingSim plus EvidenceTree paper canary"
    )
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument(
        "--engine", choices=("singularity", "apptainer"), default="singularity"
    )
    parser.add_argument("--max-experiments", required=True, type=int)
    parser.add_argument("--max-policy-evaluations", required=True, type=int)
    parser.add_argument("--confirmation-seed", default=0, type=int)
    arguments = parser.parse_args(argv)
    runtime = PilotRuntime.staged(arguments.runtime_root, engine=arguments.engine)
    facade, tree = build_paper_canary(
        run_root=arguments.run_root,
        runtime=runtime,
        trace_path=arguments.trace,
        max_experiments=arguments.max_experiments,
        max_policy_evaluations=arguments.max_policy_evaluations,
        confirmation_seed=arguments.confirmation_seed,
    )
    try:
        build_mcp_server(facade).run(transport="stdio")
    finally:
        tree.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CANARY_ALPHA",
    "CANARY_CONFIRMATION_RESOURCES",
    "CANARY_COMPILER_POLICY",
    "CANARY_MAX_CLAIMS",
    "CANARY_RUN_ID",
    "ExperimentBoundPilotEvidence",
    "PaperCanaryFacade",
    "build_mcp_server",
    "build_paper_canary",
]
