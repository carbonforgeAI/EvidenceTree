"""Agent-facing MCP tool schemas must expose real domain parameters.

The v2 two-turn fallback campaign failed operationally because the two-turn
facades wrapped tool methods with ``(*args, **kwargs)`` signatures: FastMCP
builds each tool's input schema from the registered function signature, so the
agent-facing schema required literal ``args``/``kwargs`` fields that the
backend then rejected on dispatch.  These tests build the production MCP
servers and assert the exact schema every scientist sees.
"""

from __future__ import annotations

import asyncio
import inspect

import pytest

from benchmarks.llmservingsim_mcp_pilot.interleaved_campaign import (
    InterleavedCampaignFacade,
    NoEvidenceControlFacade,
    build_mcp_server,
)
from benchmarks.llmservingsim_mcp_pilot.two_turn_fallback import (
    TwoTurnControlFacade,
    TwoTurnEvidenceFacade,
    build_two_turn_mcp_server,
)

EXPECTED_TOOL_PARAMETERS = {
    "lab_status": [],
    "run_experiment": [
        "prefix_reuse",
        "arrival_pattern",
        "request_mix",
        "realization",
        "policy_ids",
    ],
    "list_serving_claim_templates": [],
    "register_serving_claim": ["raw_claim", "evidence_experiment_ids"],
    "advance_claim": ["claim_id", "max_observations"],
    "get_claim_state": ["claim_id"],
    "list_claims": [],
    "finish_run": ["report"],
    "checkpoint_turn": ["analysis_artifact_sha256"],
}
FACADE_TOOLS = {
    InterleavedCampaignFacade: [
        "lab_status",
        "run_experiment",
        "list_serving_claim_templates",
        "register_serving_claim",
        "advance_claim",
        "get_claim_state",
        "list_claims",
        "finish_run",
    ],
    NoEvidenceControlFacade: [
        "lab_status",
        "run_experiment",
        "list_serving_claim_templates",
        "register_serving_claim",
        "list_claims",
        "finish_run",
    ],
}
FACADE_TOOLS[TwoTurnEvidenceFacade] = FACADE_TOOLS[InterleavedCampaignFacade] + [
    "checkpoint_turn"
]
FACADE_TOOLS[TwoTurnControlFacade] = FACADE_TOOLS[NoEvidenceControlFacade] + [
    "checkpoint_turn"
]


def _expected_parameters(facade_type: type, tool: str) -> list[str]:
    del facade_type
    return EXPECTED_TOOL_PARAMETERS[tool]


@pytest.mark.parametrize("facade_type", sorted(FACADE_TOOLS, key=lambda t: t.__name__))
def test_tool_methods_never_use_variadic_signatures(facade_type: type) -> None:
    for tool in FACADE_TOOLS[facade_type]:
        signature = inspect.signature(getattr(facade_type, tool))
        kinds = {parameter.kind for parameter in signature.parameters.values()}
        assert inspect.Parameter.VAR_POSITIONAL not in kinds, (
            f"{facade_type.__name__}.{tool} uses *args"
        )
        assert inspect.Parameter.VAR_KEYWORD not in kinds, (
            f"{facade_type.__name__}.{tool} uses **kwargs"
        )
        names = [name for name in signature.parameters if name != "self"]
        assert names == _expected_parameters(facade_type, tool), (
            f"{facade_type.__name__}.{tool} parameters drifted"
        )


@pytest.mark.parametrize("facade_type", sorted(FACADE_TOOLS, key=lambda t: t.__name__))
def test_served_tool_schemas_expose_domain_fields(facade_type: type) -> None:
    pytest.importorskip("mcp")
    facade = object.__new__(facade_type)
    facade.condition = (
        "evidencetree"
        if facade_type in (InterleavedCampaignFacade, TwoTurnEvidenceFacade)
        else "no_evidencetree"
    )
    if facade_type in (TwoTurnEvidenceFacade, TwoTurnControlFacade):
        server = build_two_turn_mcp_server(facade)
    else:
        server = build_mcp_server(facade)
    tools = asyncio.run(server.list_tools())
    served = {tool.name: tool.inputSchema for tool in tools}
    assert sorted(served) == sorted(FACADE_TOOLS[facade_type])
    for tool, schema in served.items():
        properties = sorted(schema.get("properties", {}))
        assert "args" not in properties and "kwargs" not in properties, (
            f"{facade_type.__name__}.{tool} serves a variadic schema"
        )
        assert properties == sorted(_expected_parameters(facade_type, tool)), (
            f"{facade_type.__name__}.{tool} schema fields drifted"
        )
