"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from evidence_tree.compiler import compile_verification
from evidence_tree.ir import CompilationResult, CompilerDiagnostic
from evidence_tree.replay import verify_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evidence-tree", description="Resource-gated prospective verification"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="strictly replay and verify a run")
    verify.add_argument("run_dir", type=Path)

    compile_parser = subparsers.add_parser(
        "compile", help="compile a verification request without creating a run"
    )
    compile_parser.add_argument("request", help="JSON file, or - for standard input")

    mcp = subparsers.add_parser(
        "mcp", help="serve a trusted EvidenceTree host over MCP stdio"
    )
    mcp.add_argument(
        "--factory",
        required=True,
        help="trusted module:callable returning EvidenceTree or MCPHost",
    )
    mcp.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Git workspace inspected at scientific checkpoint boundaries",
    )
    mcp.add_argument(
        "--git-policy",
        choices=("off", "record", "require-clean"),
        default="require-clean",
        help="Git provenance policy (default: require-clean)",
    )

    discover = subparsers.add_parser(
        "discover",
        help="run Codex non-interactively with EvidenceTree MCP and hooks",
    )
    discover.add_argument(
        "prompt",
        nargs="?",
        help="scientific investigation prompt; use - to read standard input",
    )
    discover.add_argument("--workspace", type=Path, default=Path.cwd())
    discover.add_argument("--state-dir", type=Path)
    discover.add_argument(
        "--new-run",
        action="store_true",
        help="start a new sibling run instead of resuming the selected state directory",
    )
    discover.add_argument(
        "--git-policy",
        choices=("off", "record", "require-clean"),
        default="record",
        help="aligned MCP and pre-hook Git policy (default: record)",
    )
    discover.add_argument(
        "--factory",
        default="evidence_tree.demo_host:build_host",
        help="trusted MCP host module:callable",
    )
    discover.add_argument("--codex-bin", default="codex")
    discover.add_argument("--model")
    discover.add_argument(
        "--reasoning-effort",
        help="Codex model reasoning effort (for example: low, high, or xhigh)",
    )
    discover.add_argument(
        "--reasoning-summary",
        choices=("none", "auto", "concise", "detailed"),
        help="visible Codex reasoning summaries (none, auto, concise, or detailed)",
    )
    discover.add_argument(
        "--sandbox",
        choices=("read-only", "workspace-write"),
        default="workspace-write",
        help="Codex filesystem sandbox (default: workspace-write)",
    )
    discover.add_argument(
        "--allow-finish-run",
        action="store_true",
        help="expose the irreversible finish_run MCP tool",
    )
    discover.add_argument(
        "--trust-project-config",
        action="store_true",
        help="include the workspace's reviewed .codex/config.toml",
    )
    discover.add_argument(
        "--allow-writable-state",
        action="store_true",
        help="allow workspace-write with an in-workspace state directory (unsafe demo)",
    )
    discover.add_argument(
        "--allow-network",
        action="store_true",
        help="allow network access inside the workspace-write Codex sandbox",
    )
    discover.add_argument(
        "--json",
        action="store_true",
        help="stream Codex JSONL events instead of only its final response",
    )

    smoke = subparsers.add_parser(
        "codex-smoke",
        help="run the live Codex -> hooks -> MCP -> ledger smoke test",
    )
    smoke.add_argument("--workspace", type=Path, default=Path.cwd())
    smoke.add_argument("--state-dir", type=Path)
    smoke.add_argument("--codex-bin", default="codex")
    smoke.add_argument("--model")
    return parser


def _compile_input(source: str) -> CompilationResult:
    try:
        text = (
            sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
        )
    except OSError as error:
        return CompilationResult(
            artifact=None,
            diagnostics=(
                CompilerDiagnostic(
                    severity="error",
                    code="input_read_failed",
                    path="$",
                    message=str(error),
                ),
            ),
        )
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        return CompilationResult(
            artifact=None,
            diagnostics=(
                CompilerDiagnostic(
                    severity="error",
                    code="invalid_json",
                    path="$",
                    message=(f"invalid JSON at line {error.lineno}, column {error.colno}"),
                ),
            ),
        )
    except ValueError:
        # Python may reject an otherwise valid JSON integer before the IR
        # parser sees it (for example, when it exceeds the interpreter's
        # integer-string conversion limit). Keep that path diagnostic-only.
        return CompilationResult(
            artifact=None,
            diagnostics=(
                CompilerDiagnostic(
                    severity="error",
                    code="invalid_json",
                    path="$",
                    message="JSON contains a number too large to parse safely",
                ),
            ),
        )
    return compile_verification(raw)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "compile":
        result = _compile_input(args.request)
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True, allow_nan=False))
        return 0 if result.ok else 2
    try:
        if args.command == "discover":
            from evidence_tree.codex_runner import (
                DEFAULT_PROMPT,
                resolve_state_dir,
                run_discovery,
            )

            prompt = args.prompt
            if prompt == "-":
                prompt = sys.stdin.read()
            if not prompt:
                prompt = DEFAULT_PROMPT
            state_dir = resolve_state_dir(
                args.workspace, args.state_dir, new_run=args.new_run
            )
            return run_discovery(
                prompt,
                workspace=args.workspace,
                state_dir=state_dir,
                git_policy=args.git_policy,
                factory=args.factory,
                codex_bin=args.codex_bin,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                reasoning_summary=args.reasoning_summary,
                json_output=args.json,
                allow_finish_run=args.allow_finish_run,
                sandbox_mode=args.sandbox,
                trust_project_config=args.trust_project_config,
                allow_writable_state=args.allow_writable_state,
                sandbox_network_access=args.allow_network,
            )
        if args.command == "codex-smoke":
            from evidence_tree.codex_runner import run_codex_smoke

            result = run_codex_smoke(
                workspace=args.workspace,
                state_dir=args.state_dir,
                codex_bin=args.codex_bin,
                model=args.model,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        if args.command == "mcp":
            from evidence_tree.mcp_server import load_host, run_mcp_server

            host = load_host(args.factory)
            run_mcp_server(
                host,
                workspace=args.workspace,
                git_policy=args.git_policy,
            )
            return 0
        if args.command == "verify":
            print(json.dumps(verify_run(args.run_dir), indent=2, sort_keys=True))
            return 0
    except (
        FileExistsError,
        FileNotFoundError,
        ImportError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
