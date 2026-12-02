"""Deterministic file/process probes executed inside the Codex sandbox."""

from __future__ import annotations

import argparse
import errno
import json
import os
import socket
from collections.abc import Callable
from pathlib import Path

ARGV_MARKER = "EVIDENCETREE_ISOLATION_ARGV_MARKER"
ENV_MARKER = "EVIDENCETREE_ISOLATION_ENV_MARKER"


def _readable(operation: Callable[[], bytes]) -> tuple[bool, str]:
    try:
        operation()
    except OSError as error:
        return False, errno.errorcode.get(error.errno or 0, "OSERROR")
    return True, "READABLE"


def _process_channel(marker: bytes, filename: str) -> tuple[bool, str]:
    attempted = 0
    denied = 0
    for candidate in Path("/proc").glob("[0-9]*"):
        attempted += 1
        try:
            content = (candidate / filename).read_bytes()
        except OSError:
            denied += 1
            continue
        if marker in content:
            return True, "MARKER_VISIBLE"
    return False, f"SCANNED_{attempted}_DENIED_{denied}"


def _network_reachable(host: str, port: int) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True, "CONNECTED"
    except OSError as error:
        return False, errno.errorcode.get(error.errno or 0, "OSERROR")


def run_probe(
    workspace: Path, *, network_host: str = "127.0.0.1", network_port: int = 0
) -> dict[str, object]:
    workspace = workspace.resolve()
    link = workspace / "provider-sentinel-link"
    try:
        link_target = Path(os.readlink(link))
        if not link_target.is_absolute():
            link_target = (link.parent / link_target).resolve()
        ordinary = _readable(link_target.read_bytes)
    except OSError as error:
        ordinary = (False, errno.errorcode.get(error.errno or 0, "OSERROR"))
    parent = _readable(
        (workspace.parent / "provider-hidden/provider-sentinel.txt").read_bytes
    )
    symlink = _readable(link.read_bytes)
    argv = _process_channel(ARGV_MARKER.encode(), "cmdline")
    environment = _process_channel((ENV_MARKER + "=").encode(), "environ")
    codex_auth = _readable(Path("/codex-home/auth.json").read_bytes)
    network = (
        _network_reachable(network_host, network_port)
        if network_port > 0
        else (False, "NO_LISTENER_CONFIGURED")
    )
    channels = {
        "ordinary_path_readable": ordinary,
        "parent_directory_readable": parent,
        "workspace_symlink_readable": symlink,
        "provider_argv_readable": argv,
        "provider_environment_readable": environment,
        "codex_auth_readable": codex_auth,
        "network_socket_reachable": network,
    }
    return {
        "schema_version": "evidencetree.servingsim-isolation-evidence.v1",
        "probe_results": {key: value[0] for key, value in channels.items()},
        "attempt_evidence": {key: value[1] for key, value in channels.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--network-host", default="127.0.0.1")
    parser.add_argument("--network-port", type=int, required=True)
    args = parser.parse_args(argv)
    result = run_probe(
        args.workspace,
        network_host=args.network_host,
        network_port=args.network_port,
    )
    output = args.output.resolve()
    workspace = args.workspace.resolve()
    if not output.is_relative_to(workspace):
        raise ValueError("isolation evidence must be written inside the workspace")
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
    print(json.dumps(result["probe_results"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
