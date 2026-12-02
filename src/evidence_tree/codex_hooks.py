"""Codex PreToolUse/PostToolUse hooks for the EvidenceTree MCP boundary."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evidence_tree.git import GitCheckpointError, GitPolicy, enforce_git_policy
from evidence_tree.replay import verify_run

_CHECKPOINT_TOOLS = {
    "request_verification",
    "activate_verification",
    "collect_verification",
}
_MUTATING_TOOLS = _CHECKPOINT_TOOLS | {
    "cancel_verification",
    "finish_run",
}


def _read_input() -> dict[str, Any]:
    try:
        value = json.load(sys.stdin)
    except (json.JSONDecodeError, OSError, ValueError) as error:
        raise ValueError(f"hook stdin is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("hook stdin must be a JSON object")
    return value


def _tool_basename(tool_name: object) -> str:
    if not isinstance(tool_name, str):
        return ""
    return tool_name.rsplit("__", 1)[-1]


def _looks_like_result(value: object) -> bool:
    return isinstance(value, Mapping) and isinstance(value.get("ok"), bool)


def _extract_result(tool_response: object) -> dict[str, Any] | None:
    """Find the structured EvidenceTree result inside a Codex tool_response.

    Codex delivers the MCP call result, which may carry the typed payload as
    ``structuredContent``, as serialized JSON inside ``content`` text blocks,
    directly as the response object, or as one JSON-encoded string.
    """

    if isinstance(tool_response, str):
        try:
            decoded = json.loads(tool_response)
        except json.JSONDecodeError:
            return None
        return _extract_result(decoded) if isinstance(decoded, (dict, list)) else None
    if isinstance(tool_response, list):
        for item in tool_response:
            found = _extract_result(item)
            if found is not None:
                return found
        return None
    if not isinstance(tool_response, Mapping):
        return None
    if _looks_like_result(tool_response):
        return dict(tool_response)
    structured = tool_response.get("structuredContent")
    if _looks_like_result(structured):
        return dict(structured)
    content = tool_response.get("content")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, Mapping):
                continue
            text = block.get("text")
            if not isinstance(text, str):
                continue
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError:
                continue
            if _looks_like_result(decoded):
                return dict(decoded)
    return None


def _deny(reason: str, event: str = "PreToolUse") -> dict[str, Any]:
    if event == "PreToolUse":
        return {
            "hookSpecificOutput": {
                "hookEventName": event,
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
    return {"decision": "block", "reason": reason}


def _trace_hook(
    command: str, payload: dict[str, Any], output: dict[str, Any]
) -> None:
    """Append a minimal opt-in receipt without recording claims or raw results."""

    destination = os.environ.get("EVIDENCE_TREE_HOOK_TRACE")
    if not destination:
        return
    tool_name = payload.get("tool_name")
    tool = _tool_basename(tool_name)
    raw_input = payload.get("tool_input")
    if not isinstance(raw_input, Mapping):
        raw_input = payload.get("tool_arguments")
    arguments = raw_input if isinstance(raw_input, Mapping) else {}
    allowed_arguments = {
        "request_verification": ("resource_id", "verification_id"),
        "activate_verification": ("verification_id",),
        "collect_verification": ("verification_id", "max_observations"),
        "cancel_verification": ("verification_id",),
    }.get(tool, ())
    safe_input = {key: arguments.get(key) for key in allowed_arguments if key in arguments}

    blocked = (
        output.get("decision") == "block"
        or output.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"
    )
    record: dict[str, Any] = {
        "command": command,
        "tool_name": tool_name,
        "tool_input": safe_input,
        "blocked": blocked,
    }
    if command == "post-tool-use":
        result = _extract_result(payload.get("tool_response"))
        if result is not None:
            summary: dict[str, Any] = {"ok": result.get("ok")}
            verification_id = result.get("verification_id")
            if isinstance(verification_id, str):
                summary["verification_id"] = verification_id
            verification = result.get("verification")
            if isinstance(verification, Mapping):
                for key in ("state", "observations", "verified", "events"):
                    value = verification.get(key)
                    if isinstance(value, (bool, int, float, str)):
                        summary[key] = value
            for key in ("finished", "total_resources", "available_resources"):
                value = result.get(key)
                if isinstance(value, (bool, int)):
                    summary[key] = value
            record["result"] = summary
    encoded = (
        json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    try:
        descriptor = os.open(
            Path(destination).expanduser(),
            os.O_APPEND | os.O_CREAT | os.O_WRONLY,
            0o600,
        )
        try:
            os.write(descriptor, encoded)
        finally:
            os.close(descriptor)
    except OSError:
        # Tracing is test instrumentation, never part of the enforcement path.
        pass


def pre_tool_use(
    payload: dict[str, Any],
    git_policy: GitPolicy,
    ignore_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    tool = _tool_basename(payload.get("tool_name"))
    if tool not in _CHECKPOINT_TOOLS or git_policy == "off":
        return {}
    cwd = payload.get("cwd")
    if not isinstance(cwd, str) or not cwd:
        return _deny("EvidenceTree could not determine the Codex workspace.")
    try:
        checkpoint = enforce_git_policy(
            cwd, git_policy, ignore_prefixes=ignore_prefixes
        )
    except (GitCheckpointError, OSError, ValueError) as error:
        return _deny(str(error))
    if checkpoint is None:
        return {}
    state = "clean" if checkpoint.clean else "dirty"
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": (
                f"EvidenceTree Git checkpoint: {checkpoint.commit} ({state}). "
                "The MCP server will bind its authoritative inspection to the claim."
            ),
        }
    }


def post_tool_use(payload: dict[str, Any]) -> dict[str, Any]:
    tool = _tool_basename(payload.get("tool_name"))
    if tool not in _MUTATING_TOOLS:
        return {}
    response = payload.get("tool_response")
    if isinstance(response, Mapping) and response.get("isError") is True:
        return _deny(
            f"The EvidenceTree MCP call {tool} failed at the transport layer; "
            "treat this operation as not performed.",
            event="PostToolUse",
        )
    result = _extract_result(response)
    if result is None:
        return _deny(
            "EvidenceTree returned no structured result; treat this operation "
            "as unverified.",
            event="PostToolUse",
        )
    if result["ok"] is False:
        detail = result.get("error", result.get("diagnostics"))
        return _deny(
            "EvidenceTree rejected the operation. Repair the request before "
            f"continuing: {detail}",
            event="PostToolUse",
        )
    ledger = result.get("ledger")
    run_dir = ledger.get("run_dir") if isinstance(ledger, Mapping) else None
    if not isinstance(run_dir, str) or not run_dir:
        return _deny(
            "EvidenceTree returned no ledger path; treat this operation as "
            "unverified.",
            event="PostToolUse",
        )
    try:
        report = verify_run(Path(run_dir))
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        return _deny(
            f"EvidenceTree ledger replay failed after {tool}: {error}",
            event="PostToolUse",
        )
    events = report.get("events", "unknown")
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": (
                f"EvidenceTree replay verified the ledger after {tool} "
                f"({events} events)."
            ),
        }
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evidence-tree-codex-hook")
    subparsers = parser.add_subparsers(dest="command", required=True)
    pre = subparsers.add_parser("pre-tool-use")
    pre.add_argument(
        "--git-policy",
        choices=("off", "record", "require-clean"),
        default="require-clean",
    )
    pre.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="PATH",
        help="workspace path whose changes never block the checkpoint policy",
    )
    subparsers.add_parser("post-tool-use")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload: dict[str, Any] = {}
    try:
        payload = _read_input()
        if args.command == "pre-tool-use":
            output = pre_tool_use(payload, args.git_policy, tuple(args.ignore))
        else:
            output = post_tool_use(payload)
    except (TypeError, ValueError) as error:
        event = "PreToolUse" if args.command == "pre-tool-use" else "PostToolUse"
        output = _deny(str(error), event=event)
    _trace_hook(args.command, payload, output)
    if output:
        json.dump(output, sys.stdout, sort_keys=True, allow_nan=False)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
