"""A thin MCP facade over the authoritative EvidenceTree service.

The MCP layer owns transport, tool descriptions, and optional Git checkpoint
policy.  Statistical compilation, provider access, lifecycle rules, and ledger
updates remain inside :class:`evidence_tree.service.EvidenceTree`.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from evidence_tree.git import (
    GitCheckpoint,
    GitCheckpointError,
    GitPolicy,
    enforce_git_policy,
)
from evidence_tree.ir import IR_VERSION, Claim
from evidence_tree.replay import RunSnapshot, load_snapshot, verify_run
from evidence_tree.service import EvidenceTree

_GIT_METADATA_KEY = "evidence_tree_git_checkpoint"
_MUTATION_INSTRUCTIONS = (
    "EvidenceTree is the authority for confirmatory evidence. First call "
    "list_resources, then request_verification with a complete typed claim. "
    "Activate before collect. Confirmation outcomes can only come from the "
    "host-owned provider; never submit observations or e-values yourself. "
    "The multiplicity unit is the claim: its index and alpha freeze at first "
    "activation, replications of an unsupported claim on fresh resources "
    "extend the same claim-level e-process, and distinct claims may collect "
    "concurrently (one active verification per claim)."
)


@dataclass(frozen=True)
class MCPHost:
    """Trusted host configuration returned by an MCP factory."""

    tree: EvidenceTree
    workspace: str | Path | None = None
    git_policy: GitPolicy | None = None


class EvidenceTreeMCP:
    """Transport-independent handlers used by both MCP and unit tests."""

    def __init__(
        self,
        tree: EvidenceTree,
        *,
        workspace: str | Path,
        git_policy: GitPolicy = "record",
    ) -> None:
        if not isinstance(tree, EvidenceTree):
            raise TypeError("tree must be an EvidenceTree service")
        if git_policy not in ("off", "record", "require-clean"):
            raise ValueError(f"unknown Git policy: {git_policy!r}")
        self.tree = tree
        self.workspace = Path(workspace).expanduser().resolve()
        self.git_policy = git_policy

    def _ledger(self) -> dict[str, str]:
        return {"run_id": self.tree.run_id, "run_dir": str(self.tree.run_dir)}

    def _resource_inventory(self, snapshot: RunSnapshot) -> dict[str, Any]:
        provider_resource_ids = set(self.tree.resources())
        bound_resource_ids = {
            item.plan["resource_id"] for item in snapshot.verifications.values()
        }
        # Terminal verifications do not need their providers in order to resume a
        # run.  Keep those consumed resources in the durable inventory even when
        # the current host reconstructs only providers that can still be used.
        resources = sorted(provider_resource_ids | bound_resource_ids)
        bound = sorted(bound_resource_ids)
        available = sorted(provider_resource_ids - bound_resource_ids)
        return {
            "resources": resources,
            "total_resources": len(resources),
            "bound_resources": len(bound),
            "available_resources": len(available),
            "bound_resource_ids": bound,
            "available_resource_ids": available,
        }

    def _ok(self, **payload: Any) -> dict[str, Any]:
        return {"ok": True, **payload, "ledger": self._ledger()}

    def _error(self, error: BaseException) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {"type": type(error).__name__, "message": str(error)},
            "ledger": self._ledger(),
        }

    def _checkpoint(self) -> GitCheckpoint | None:
        # The run ledger is written by the service itself and is authoritative
        # in its own right; it must not block a require-clean checkpoint.
        return enforce_git_policy(
            self.workspace,
            self.git_policy,
            ignore_prefixes=(self.tree.run_dir,),
        )

    def _bind_checkpoint(self, claim: Claim) -> tuple[Claim, GitCheckpoint | None]:
        raw = claim.to_dict()
        metadata = dict(raw["metadata"])
        # Enforce the reserved namespace under every policy, including "off":
        # a caller-supplied checkpoint would otherwise be frozen into the claim
        # and later trusted as host-recorded provenance.
        if _GIT_METADATA_KEY in metadata:
            raise ValueError(
                f"claim.metadata.{_GIT_METADATA_KEY} is reserved for the MCP host"
            )
        checkpoint = self._checkpoint()
        if checkpoint is None:
            return claim, None
        metadata[_GIT_METADATA_KEY] = checkpoint.to_dict()
        raw["metadata"] = metadata
        return Claim.from_dict(raw), checkpoint

    def _check_bound_checkpoint(self, verification_id: str) -> GitCheckpoint | None:
        checkpoint = self._checkpoint()
        if checkpoint is None or self.git_policy != "require-clean":
            return checkpoint
        claim = self.tree.verification_claim(verification_id).to_dict()
        bound = claim["metadata"].get(_GIT_METADATA_KEY)
        if not isinstance(bound, dict):
            raise GitCheckpointError(
                "this verification has no MCP-bound Git checkpoint; use Git policy "
                "'record' or resume it through a compatible trusted host"
            )
        expected_commit = bound.get("commit")
        if checkpoint.commit != expected_commit:
            raise GitCheckpointError(
                "the workspace moved after verification was prepared; expected "
                f"commit {expected_commit}, found {checkpoint.commit}"
            )
        return checkpoint

    def list_resources(self) -> dict[str, Any]:
        try:
            snapshot = load_snapshot(self.tree.run_dir)
            return self._ok(**self._resource_inventory(snapshot))
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            return self._error(error)

    def get_state(self) -> dict[str, Any]:
        try:
            snapshot = load_snapshot(self.tree.run_dir)
            verifications = {
                key: {
                    "state": item.state,
                    "resource_id": item.plan["resource_id"],
                    "claim_digest": item.claim_digest,
                    "claim_index": item.claim_index,
                    "allocated_alpha": item.allocated_alpha,
                    "observations": len(item.observations),
                    "log_e_value": item.log_e_value,
                    "close_reason": item.close_reason,
                }
                for key, item in sorted(snapshot.verifications.items())
            }
            claims = {
                digest: {
                    "claim_index": claim.claim_index,
                    "completed_supports": claim.completed_supports,
                    "allocated_alpha": claim.allocated_alpha,
                    "log_threshold": claim.log_threshold,
                    "closed_log_e": claim.closed_log_e,
                    "supported": claim.supported,
                    "active_verification_id": claim.active_verification_id,
                    "verification_ids": list(claim.verification_ids),
                    "replication_count": max(0, len(claim.verification_ids) - 1),
                }
                for digest, claim in sorted(
                    snapshot.claims.items(), key=lambda pair: pair[1].claim_index
                )
            }
            return self._ok(
                finished=snapshot.finished,
                procedure=snapshot.manifest["procedure"],
                **self._resource_inventory(snapshot),
                verifications=verifications,
                claims=claims,
                git_policy=self.git_policy,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            return self._error(error)

    def request_verification(
        self,
        claim: dict[str, Any],
        resource_id: str,
        verification_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            parsed, checkpoint = self._bind_checkpoint(Claim.from_dict(claim))
            result = self.tree.request_verification(
                parsed,
                resource_id=resource_id,
                verification_id=verification_id,
            )
            if not result.ok:
                return {
                    "ok": False,
                    "verification_id": None,
                    "diagnostics": [item.to_dict() for item in result.diagnostics],
                    "git_checkpoint": (
                        None if checkpoint is None else checkpoint.to_dict()
                    ),
                    "ledger": self._ledger(),
                }
            return self._ok(
                verification_id=result.verification_id,
                diagnostics=[item.to_dict() for item in result.diagnostics],
                git_checkpoint=None if checkpoint is None else checkpoint.to_dict(),
            )
        except (GitCheckpointError, KeyError, RuntimeError, TypeError, ValueError) as error:
            return self._error(error)

    def activate_verification(self, verification_id: str) -> dict[str, Any]:
        try:
            checkpoint = self._check_bound_checkpoint(verification_id)
            status = self.tree.activate(verification_id)
            return self._ok(
                verification=status.to_dict(),
                git_checkpoint=None if checkpoint is None else checkpoint.to_dict(),
            )
        except (GitCheckpointError, KeyError, RuntimeError, TypeError, ValueError) as error:
            return self._error(error)

    def collect_verification(
        self, verification_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        try:
            checkpoint = self._check_bound_checkpoint(verification_id)
            status = self.tree.collect(
                verification_id, max_observations=max_observations
            )
            return self._ok(
                verification=status.to_dict(),
                git_checkpoint=None if checkpoint is None else checkpoint.to_dict(),
            )
        except (GitCheckpointError, KeyError, RuntimeError, TypeError, ValueError) as error:
            return self._error(error)

    def get_verification(self, verification_id: str) -> dict[str, Any]:
        try:
            return self._ok(
                verification=self.tree.status(verification_id).to_dict(),
                claim=self.tree.verification_claim(verification_id).to_dict(),
            )
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return self._error(error)

    def cancel_verification(self, verification_id: str) -> dict[str, Any]:
        try:
            return self._ok(
                verification=self.tree.cancel(verification_id).to_dict()
            )
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return self._error(error)

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            self.tree.finish(summary)
            return self._ok(verification=verify_run(self.tree.run_dir))
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            return self._error(error)

    def verify_ledger(self) -> dict[str, Any]:
        try:
            return self._ok(verification=verify_run(self.tree.run_dir))
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            return self._error(error)


def load_host(factory_spec: str) -> MCPHost:
    """Load ``module:callable`` from trusted host configuration.

    The MCP client may launch this server with a trusted host directory as its
    working directory, so that directory is placed on the import path: a
    console-script entry point does not add it. Only trusted configuration may
    choose both the directory and the factory. The unattended Codex runner uses
    a non-investigator-writable working directory and therefore requires custom
    production factories to be installed in its Python environment.
    """

    if ":" not in factory_spec:
        raise ValueError("MCP factory must use the form 'module:callable'")
    module_name, attribute = factory_spec.rsplit(":", 1)
    if not module_name or not attribute:
        raise ValueError("MCP factory must use the form 'module:callable'")
    working_directory = str(Path.cwd())
    if working_directory not in sys.path:
        sys.path.insert(0, working_directory)
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"MCP factory is not callable: {factory_spec}")
    result = factory()
    if isinstance(result, EvidenceTree):
        return MCPHost(result)
    if isinstance(result, MCPHost):
        return result
    raise TypeError("MCP factory must return EvidenceTree or MCPHost")


def build_mcp_server(facade: EvidenceTreeMCP) -> Any:
    """Create a FastMCP stdio server, importing the optional SDK lazily."""

    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as error:  # pragma: no cover - exercised without the extra
        raise RuntimeError(
            "the MCP extra is not installed; run with `uv run --extra mcp` or "
            "install `evidence-tree[mcp]`"
        ) from error

    server = FastMCP(
        "evidencetree",
        instructions=_MUTATION_INSTRUCTIONS,
        log_level="WARNING",
    )

    read_only = ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    write = ToolAnnotations(
        readOnlyHint=False, destructiveHint=True, openWorldHint=False
    )

    def request_verification(
        resource_id: str,
        statement: str,
        population: str,
        endpoint: str,
        estimand: Literal["mean", "probability"],
        hypothesis_kind: Literal["one_sided", "equivalence"],
        direction: Literal["greater", "less"] | None = None,
        null_boundary: float | None = None,
        equivalence_lower: float | None = None,
        equivalence_upper: float | None = None,
        metadata: dict[str, Any] | None = None,
        verification_id: str | None = None,
    ) -> dict[str, Any]:
        """Construct the canonical Claim IR before crossing the service boundary."""

        if hypothesis_kind == "one_sided":
            hypothesis = {
                "kind": hypothesis_kind,
                "direction": direction,
                "null_boundary": null_boundary,
            }
        else:
            hypothesis = {
                "kind": hypothesis_kind,
                "lower": equivalence_lower,
                "upper": equivalence_upper,
            }
        claim = {
            "ir_version": IR_VERSION,
            "statement": statement,
            "population": population,
            "endpoint": endpoint,
            "estimand": estimand,
            "hypothesis": hypothesis,
            "metadata": metadata or {},
        }
        return facade.request_verification(claim, resource_id, verification_id)

    server.tool(
        title="List confirmation resources",
        description=(
            "List resource IDs owned by trusted confirmation providers and report "
            "total, already-bound, and still-available counts and ID lists. Call "
            "this before requesting a verification."
        ),
        annotations=read_only,
        structured_output=True,
    )(facade.list_resources)
    server.tool(
        title="Get EvidenceTree state",
        description=(
            "Read the durable run state: procedure, verification statuses, the "
            "claim-level online-testing family with replication counts, confirmation "
            "resource budget, and Git policy. This does not open confirmation data."
        ),
        annotations=read_only,
        structured_output=True,
    )(facade.get_state)
    server.tool(
        title="Request verification",
        description=(
            "Construct, freeze, and compile a typed claim against a trusted "
            "confirmation resource. For one_sided hypotheses provide direction and "
            "null_boundary; for equivalence provide equivalence_lower and "
            "equivalence_upper. This reserves the resource but does not open outcomes."
        ),
        annotations=write,
        structured_output=True,
    )(request_verification)
    server.tool(
        title="Activate verification",
        description=(
            "Activate one prepared verification. A claim's first activation "
            "registers it in the online-testing family, freezing its index and "
            "local alpha from the discoveries completed at that moment "
            "(async-e-LOND); activating a replication of an unsupported claim "
            "resumes its frozen allocation and accumulated evidence. Distinct "
            "claims may be active concurrently; each claim runs one "
            "verification at a time. Call before collect_verification."
        ),
        annotations=write,
        structured_output=True,
    )(facade.activate_verification)
    server.tool(
        title="Collect confirmation evidence",
        description=(
            "Open the active host-owned confirmation stream and let EvidenceTree "
            "record observations until the verification closes. The caller cannot "
            "supply outcomes or e-values. Pass max_observations to record at most "
            "that many new observations per call, interleaving collection across "
            "concurrently active claims; the verification stays active when the "
            "bound is reached first."
        ),
        annotations=write,
        structured_output=True,
    )(facade.collect_verification)
    server.tool(
        title="Get verification",
        description="Read one frozen claim and its current verification status.",
        annotations=read_only,
        structured_output=True,
    )(facade.get_verification)
    server.tool(
        title="Cancel prepared verification",
        description=(
            "Cancel a prepared verification before activation. The bound resource "
            "remains consumed for this run."
        ),
        annotations=write,
        structured_output=True,
    )(facade.cancel_verification)
    server.tool(
        title="Finish EvidenceTree run",
        description=(
            "Append run_finished after every verification is closed, release the "
            "writer lease, and strictly replay the final ledger."
        ),
        annotations=write,
        structured_output=True,
    )(facade.finish_run)
    server.tool(
        title="Verify EvidenceTree ledger",
        description="Strictly replay the append-only ledger and report its summary.",
        annotations=read_only,
        structured_output=True,
    )(facade.verify_ledger)
    return server


def run_mcp_server(host: MCPHost, *, workspace: str | Path, git_policy: GitPolicy) -> None:
    """Run the configured host on MCP stdio until the client disconnects."""

    resolved_workspace = host.workspace if host.workspace is not None else workspace
    resolved_policy = host.git_policy if host.git_policy is not None else git_policy
    facade = EvidenceTreeMCP(
        host.tree, workspace=resolved_workspace, git_policy=resolved_policy
    )
    server = build_mcp_server(facade)
    try:
        server.run(transport="stdio")
    finally:
        host.tree.close()
