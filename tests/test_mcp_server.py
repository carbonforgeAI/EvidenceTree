from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from evidence_tree import ELOND, Claim, EvidenceTree, OneSidedHypothesis
from evidence_tree.codex_hooks import post_tool_use, pre_tool_use
from evidence_tree.mcp_server import EvidenceTreeMCP, build_mcp_server, load_host
from examples.resource_gated_demo import HeldOutProvider


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repository(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "EvidenceTree Tests")
    _git(repo, "config", "user.email", "tests@example.invalid")
    (repo / "analysis.py").write_text("print('frozen')\n", encoding="utf-8")
    _git(repo, "add", "analysis.py")
    _git(repo, "commit", "-qm", "scientific checkpoint")
    return repo


def _claim() -> Claim:
    return Claim(
        statement="The candidate saves more than 0.10 J/token on average.",
        population="the declared serving workload",
        endpoint="energy difference (J/token)",
        estimand="mean",
        hypothesis=OneSidedHypothesis(direction="less", null_boundary=-0.10),
    )


def _facade(
    tmp_path: Path, *, policy: str = "require-clean"
) -> tuple[EvidenceTreeMCP, Path]:
    repo = _repository(tmp_path)
    provider = HeldOutProvider((-0.45, -0.35, -0.50, -0.40))
    tree = EvidenceTree.create(
        tmp_path / "runs", providers=[provider], procedure=ELOND(0.10)
    )
    return EvidenceTreeMCP(tree, workspace=repo, git_policy=policy), repo  # type: ignore[arg-type]


def test_mcp_facade_runs_the_authoritative_lifecycle(tmp_path: Path) -> None:
    facade, repo = _facade(tmp_path)
    resources = facade.list_resources()
    assert resources["ok"]
    assert resources["resources"] == ["demo/held-out-v1"]
    assert resources["total_resources"] == 1
    assert resources["bound_resources"] == 0
    assert resources["available_resources"] == 1
    assert resources["bound_resource_ids"] == []
    assert resources["available_resource_ids"] == ["demo/held-out-v1"]

    prepared = facade.request_verification(
        _claim().to_dict(), "demo/held-out-v1"
    )
    assert prepared["ok"]
    resources = facade.list_resources()
    assert resources["total_resources"] == 1
    assert resources["bound_resources"] == 1
    assert resources["available_resources"] == 0
    assert resources["bound_resource_ids"] == ["demo/held-out-v1"]
    assert resources["available_resource_ids"] == []
    verification_id = prepared["verification_id"]
    assert prepared["git_checkpoint"]["clean"] is True
    assert prepared["git_checkpoint"]["repository_root"] == str(repo)

    frozen = facade.get_verification(verification_id)
    metadata = frozen["claim"]["metadata"]
    assert metadata["evidence_tree_git_checkpoint"]["commit"] == prepared[
        "git_checkpoint"
    ]["commit"]

    active = facade.activate_verification(verification_id)
    assert active["ok"]
    assert active["verification"]["state"] == "active"
    result = facade.collect_verification(verification_id)
    assert result["ok"]
    assert result["verification"]["state"] in {"supported", "inconclusive"}
    audit = facade.verify_ledger()
    assert audit["ok"] and audit["verification"]["verified"]


def test_require_clean_rejects_workspace_drift(tmp_path: Path) -> None:
    facade, repo = _facade(tmp_path)
    prepared = facade.request_verification(
        _claim().to_dict(), "demo/held-out-v1"
    )
    assert prepared["ok"]
    (repo / "analysis.py").write_text("print('changed')\n", encoding="utf-8")
    active = facade.activate_verification(prepared["verification_id"])
    assert not active["ok"]
    assert "not checkpointed" in active["error"]["message"]


def test_require_clean_rejects_a_different_clean_commit(tmp_path: Path) -> None:
    facade, repo = _facade(tmp_path)
    prepared = facade.request_verification(
        _claim().to_dict(), "demo/held-out-v1"
    )
    (repo / "analysis.py").write_text("print('new checkpoint')\n", encoding="utf-8")
    _git(repo, "add", "analysis.py")
    _git(repo, "commit", "-qm", "move checkpoint")
    active = facade.activate_verification(prepared["verification_id"])
    assert not active["ok"]
    assert "workspace moved" in active["error"]["message"]


def test_codex_hooks_enforce_git_and_replay_postconditions(tmp_path: Path) -> None:
    facade, repo = _facade(tmp_path)
    pre = pre_tool_use(
        {
            "tool_name": "mcp__evidencetree__request_verification",
            "cwd": str(repo),
        },
        "require-clean",
    )
    assert pre["hookSpecificOutput"]["additionalContext"]

    prepared = facade.request_verification(
        _claim().to_dict(), "demo/held-out-v1"
    )
    post = post_tool_use(
        {
            "tool_name": "mcp__evidencetree__request_verification",
            "tool_response": {"structuredContent": prepared},
        }
    )
    assert "replay verified" in post["hookSpecificOutput"]["additionalContext"]

    (repo / "dirty.txt").write_text("dirty\n", encoding="utf-8")
    denied = pre_tool_use(
        {
            "tool_name": "mcp__evidencetree__activate_verification",
            "cwd": str(repo),
        },
        "require-clean",
    )
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_post_hook_turns_mcp_errors_into_corrective_feedback() -> None:
    output = post_tool_use(
        {
            "tool_name": "mcp__evidencetree__collect_verification",
            "tool_response": {
                "structuredContent": {
                    "ok": False,
                    "error": {"message": "verification is not active"},
                }
            },
        }
    )
    assert output["decision"] == "block"
    assert "not active" in output["reason"]


def test_load_host_imports_a_factory_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented config launches the server with cwd set to the host repo."""

    workspace = tmp_path / "host-repo"
    workspace.mkdir()
    (workspace / "trusted_host.py").write_text(
        "from evidence_tree import EvidenceTree\n"
        "from evidence_tree.mcp_server import MCPHost\n"
        "\n"
        "def build_host():\n"
        f"    tree = EvidenceTree.create({str(workspace / 'runs')!r}, providers=[])\n"
        "    return MCPHost(tree=tree)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(workspace)
    monkeypatch.delitem(sys.modules, "trusted_host", raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(workspace)])

    host = load_host("trusted_host:build_host")
    try:
        assert host.tree.resources() == ()
    finally:
        host.tree.close()


def test_reserved_git_metadata_is_rejected_under_every_policy(tmp_path: Path) -> None:
    facade, _ = _facade(tmp_path, policy="off")
    claim = _claim().to_dict()
    claim["metadata"] = {
        "evidence_tree_git_checkpoint": {
            "repository_root": "/forged",
            "commit": "0" * 40,
            "clean": True,
            "changed_paths": [],
            "ignored_paths": [],
        }
    }
    rejected = facade.request_verification(claim, "demo/held-out-v1")
    assert not rejected["ok"]
    assert "reserved for the MCP host" in rejected["error"]["message"]
    facade.tree.close()


def test_post_hook_reads_text_serialized_mcp_results(tmp_path: Path) -> None:
    facade, _ = _facade(tmp_path)
    prepared = facade.request_verification(_claim().to_dict(), "demo/held-out-v1")
    assert prepared["ok"]
    serialized = {
        "content": [{"type": "text", "text": json.dumps(prepared)}],
        "isError": False,
    }
    post = post_tool_use(
        {
            "tool_name": "mcp__evidencetree__request_verification",
            "tool_response": serialized,
        }
    )
    assert "replay verified" in post["hookSpecificOutput"]["additionalContext"]

    as_string = post_tool_use(
        {
            "tool_name": "mcp__evidencetree__request_verification",
            "tool_response": json.dumps(prepared),
        }
    )
    assert "replay verified" in as_string["hookSpecificOutput"]["additionalContext"]


def test_post_hook_fails_closed_on_unrecognized_and_transport_errors() -> None:
    unrecognized = post_tool_use(
        {
            "tool_name": "mcp__evidencetree__finish_run",
            "tool_response": {"content": [{"type": "text", "text": "done"}]},
        }
    )
    assert unrecognized["decision"] == "block"
    assert "no structured result" in unrecognized["reason"]

    transport = post_tool_use(
        {
            "tool_name": "mcp__evidencetree__finish_run",
            "tool_response": {
                "isError": True,
                "content": [{"type": "text", "text": "boom"}],
            },
        }
    )
    assert transport["decision"] == "block"
    assert "transport layer" in transport["reason"]


def test_post_hook_ignores_nested_ok_noise_in_diagnostics() -> None:
    output = post_tool_use(
        {
            "tool_name": "mcp__evidencetree__request_verification",
            "tool_response": {
                "structuredContent": {
                    "ok": False,
                    "diagnostics": [{"ok": True, "run_dir": "/nonexistent"}],
                }
            },
        }
    )
    assert output["decision"] == "block"


def test_require_clean_ignores_the_run_ledger_inside_the_workspace(
    tmp_path: Path,
) -> None:
    repo = _repository(tmp_path)
    provider = HeldOutProvider((-0.45, -0.35, -0.50, -0.40))
    tree = EvidenceTree.create(
        repo / "runs", providers=[provider], procedure=ELOND(0.10)
    )
    facade = EvidenceTreeMCP(tree, workspace=repo, git_policy="require-clean")
    prepared = facade.request_verification(_claim().to_dict(), "demo/held-out-v1")
    assert prepared["ok"]
    assert prepared["git_checkpoint"]["clean"] is True
    assert any(
        path.startswith("runs/")
        for path in prepared["git_checkpoint"]["ignored_paths"]
    )
    active = facade.activate_verification(prepared["verification_id"])
    assert active["ok"]
    result = facade.collect_verification(prepared["verification_id"])
    assert result["ok"]
    facade.tree.close()


@pytest.mark.filterwarnings(
    "ignore:Field 'lifespan' has an incomplete definition:UserWarning"
)
def test_fastmcp_advertises_typed_tools_and_write_annotations(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    facade, _ = _facade(tmp_path, policy="off")
    server = build_mcp_server(facade)
    tools = {item.name: item for item in asyncio.run(server.list_tools())}
    assert set(tools) == {
        "activate_verification",
        "cancel_verification",
        "collect_verification",
        "finish_run",
        "get_state",
        "get_verification",
        "list_resources",
        "request_verification",
        "verify_ledger",
    }
    request = tools["request_verification"]
    assert set(request.inputSchema["required"]) >= {
        "resource_id",
        "statement",
        "population",
        "endpoint",
        "estimand",
        "hypothesis_kind",
    }
    assert request.annotations is not None
    assert request.annotations.readOnlyHint is False
    assert request.annotations.destructiveHint is True
    assert tools["get_state"].annotations.readOnlyHint is True
    assert tools["get_state"].annotations.destructiveHint is False
    collect = tools["collect_verification"]
    assert "max_observations" in collect.inputSchema["properties"]
    assert "max_observations" not in set(collect.inputSchema.get("required", ()))
    facade.tree.close()


def test_get_state_reports_the_claim_family(tmp_path: Path) -> None:
    facade, _ = _facade(tmp_path)
    prepared = facade.request_verification(_claim().to_dict(), "demo/held-out-v1")
    assert prepared["ok"]
    facade.activate_verification(prepared["verification_id"])
    partial = facade.collect_verification(
        prepared["verification_id"], max_observations=1
    )
    assert partial["ok"]
    assert partial["verification"]["state"] == "active"
    assert partial["verification"]["observations"] == 1

    state = facade.get_state()
    assert state["ok"]
    assert state["total_resources"] == 1
    assert state["bound_resources"] == 1
    assert state["available_resources"] == 0
    assert len(state["claims"]) == 1
    (claim,) = state["claims"].values()
    assert claim["claim_index"] == 1
    assert claim["active_verification_id"] == prepared["verification_id"]
    assert claim["supported"] is False
    assert claim["replication_count"] == 0

    final = facade.collect_verification(prepared["verification_id"])
    assert final["ok"]
    assert final["verification"]["state"] in {"supported", "inconclusive"}
    facade.tree.close()


def test_get_state_counts_exact_claim_replications(tmp_path: Path) -> None:
    repo = _repository(tmp_path)
    first = HeldOutProvider((0.0,))
    second = HeldOutProvider((0.0,))
    second.resource_id = "demo/held-out-v2"
    tree = EvidenceTree.create(
        tmp_path / "runs", providers=[first, second], procedure=ELOND(0.10)
    )
    facade = EvidenceTreeMCP(tree, workspace=repo, git_policy="require-clean")

    initial = facade.list_resources()
    assert initial["resources"] == ["demo/held-out-v1", "demo/held-out-v2"]
    assert initial["total_resources"] == 2
    assert initial["bound_resources"] == 0
    assert initial["available_resources"] == 2
    assert initial["available_resource_ids"] == initial["resources"]

    for resource_id in initial["resources"]:
        prepared = facade.request_verification(_claim().to_dict(), resource_id)
        assert prepared["ok"]
        active = facade.activate_verification(prepared["verification_id"])
        assert active["ok"]
        terminal = facade.collect_verification(prepared["verification_id"])
        assert terminal["ok"]
        assert terminal["verification"]["state"] == "inconclusive"

    state = facade.get_state()
    assert state["total_resources"] == 2
    assert state["bound_resources"] == 2
    assert state["available_resources"] == 0
    assert state["bound_resource_ids"] == initial["resources"]
    assert state["available_resource_ids"] == []
    (claim,) = state["claims"].values()
    assert len(claim["verification_ids"]) == 2
    assert claim["replication_count"] == 1
    facade.tree.close()


def test_resource_inventory_retains_terminal_binding_without_provider(
    tmp_path: Path,
) -> None:
    repo = _repository(tmp_path)
    consumed = HeldOutProvider((0.0,))
    remaining = HeldOutProvider((0.0,))
    remaining.resource_id = "demo/held-out-v2"
    tree = EvidenceTree.create(
        tmp_path / "runs", providers=[consumed, remaining], procedure=ELOND(0.10)
    )
    run_dir = tree.run_dir
    facade = EvidenceTreeMCP(tree, workspace=repo, git_policy="require-clean")

    prepared = facade.request_verification(_claim().to_dict(), consumed.resource_id)
    assert prepared["ok"]
    assert facade.activate_verification(prepared["verification_id"])["ok"]
    terminal = facade.collect_verification(prepared["verification_id"])
    assert terminal["ok"]
    assert terminal["verification"]["state"] == "inconclusive"
    tree.close()

    replacement = HeldOutProvider((0.0,))
    replacement.resource_id = remaining.resource_id
    resumed = EvidenceTree.resume(run_dir, providers=[replacement])
    try:
        assert resumed.resources() == ("demo/held-out-v2",)
        resumed_facade = EvidenceTreeMCP(
            resumed, workspace=repo, git_policy="require-clean"
        )
        expected = {
            "resources": ["demo/held-out-v1", "demo/held-out-v2"],
            "total_resources": 2,
            "bound_resources": 1,
            "available_resources": 1,
            "bound_resource_ids": ["demo/held-out-v1"],
            "available_resource_ids": ["demo/held-out-v2"],
        }
        listed = resumed_facade.list_resources()
        state = resumed_facade.get_state()
        assert listed["ok"] and state["ok"]
        for key, value in expected.items():
            assert listed[key] == value
            assert state[key] == value
    finally:
        resumed.close()
