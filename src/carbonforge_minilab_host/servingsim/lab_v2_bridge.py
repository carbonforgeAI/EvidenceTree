"""One capability-authenticated broker for the continuous Version 2 lab.

The trusted provider owns both the asynchronous LLMServingSim instrument and
the EvidenceTree confirmation service.  The investigator receives two logical
stdio MCP servers, ``llmservingsim`` and ``evidence_tree``, but both are narrow
clients of the same Unix-domain socket.  Consequently, mounting the socket in
the investigator container does not expose simulator paths, cache entries,
confirmation rows, or a second provider API.

This module intentionally lives beside, rather than replaces, the Version 1
bridge.  Existing frozen-bank campaigns therefore retain their exact wire
protocol and semantics.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import json
import os
import re
import secrets
import signal
import socket
import socketserver
import stat
import struct
import sys
import threading
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from carbonforge_minilab_host.servingsim.claims_v2 import (
    ServingEvidenceTreeFacade,
    build_serving_evidence_mcp_server,
)
from carbonforge_minilab_host.servingsim.instrument_v2 import (
    ServingSimInstrumentMCP,
    build_servingsim_instrument_mcp_server,
)
from carbonforge_minilab_host.servingsim.schema import canonical_json

BRIDGE_PROTOCOL_VERSION = "evidencetree.servingsim-lab-rpc.v2"
CAPABILITY_SCHEMA_VERSION = "evidencetree.servingsim-lab-capability.v2"
READY_SCHEMA_VERSION = "evidencetree.servingsim-lab-ready.v2"
PUBLIC_SPEC_SCHEMA_VERSION = "evidencetree.servingsim-lab-public-mcp.v2"
TRACE_SCHEMA_VERSION = "evidencetree.servingsim-lab-trace.v2"

SOCKET_BASENAME = "provider.sock"
MAX_MESSAGE_BYTES = 4 * 1024 * 1024
LAB_CALL_TIMEOUT_SECONDS = 2 * 60 * 60
_CAPABILITY_BYTES = 32
_ZERO_DIGEST = "0" * 64
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_ABSOLUTE_PATH_RE = re.compile(r"(?:^|[\s='\"])(?:/|[A-Za-z]:[\\/])")

INSTRUMENT_NAMESPACE = "llmservingsim"
EVIDENCE_NAMESPACE = "evidence_tree"
_METHODS = {
    INSTRUMENT_NAMESPACE: frozenset(
        {
            "get_lab_status",
            "start_experiment",
            "get_experiment_status",
            "get_experiment_result",
            "list_experiments",
            "cancel_experiment",
            "export_reference_dataset",
            "export_exploratory_dataset",
        }
    ),
    EVIDENCE_NAMESPACE: frozenset(
        {
            "list_serving_claim_templates",
            "register_serving_claim",
            "advance_claim",
            "get_claim_state",
            "list_claims",
            "finish_run",
        }
    ),
}
_NO_PARAMETER_METHODS = frozenset(
    {
        (INSTRUMENT_NAMESPACE, "get_lab_status"),
        (INSTRUMENT_NAMESPACE, "list_experiments"),
        (EVIDENCE_NAMESPACE, "list_serving_claim_templates"),
        (EVIDENCE_NAMESPACE, "list_claims"),
    }
)


class LabBridgeError(RuntimeError):
    """A public request or response violated the Version 2 RPC contract."""


def _read_json_object(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw


def _write_new(path: Path, value: object, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(value) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise


def _write_once(path: Path, value: object, *, mode: int = 0o600) -> None:
    payload = (canonical_json(value) + "\n").encode()
    if path.exists():
        if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
            raise FileExistsError(f"a different immutable record exists: {path}")
        return
    _write_new(path, value, mode=mode)


def load_or_create_capability(path: Path, lab_commitment: str) -> str:
    """Load an episode capability or create it once with owner-only access."""

    if _SHA256_RE.fullmatch(lab_commitment) is None:
        raise ValueError("lab_commitment must be a lowercase SHA-256 digest")
    path = path.resolve()
    if path.exists():
        raw = _read_json_object(path)
        if set(raw) != {"schema_version", "lab_commitment", "capability"}:
            raise ValueError("lab capability record has an invalid shape")
        if raw["schema_version"] != CAPABILITY_SCHEMA_VERSION:
            raise ValueError("lab capability record has an unsupported version")
        if raw["lab_commitment"] != lab_commitment:
            raise ValueError("lab capability belongs to a different commitment")
        capability = raw["capability"]
    else:
        capability = secrets.token_hex(_CAPABILITY_BYTES)
        _write_new(
            path,
            {
                "schema_version": CAPABILITY_SCHEMA_VERSION,
                "lab_commitment": lab_commitment,
                "capability": capability,
            },
        )
    if (
        not isinstance(capability, str)
        or len(capability) != 2 * _CAPABILITY_BYTES
        or any(character not in "0123456789abcdef" for character in capability)
    ):
        raise ValueError("lab capability must be 64 lowercase hexadecimal digits")
    metadata = path.stat()
    if path.is_symlink() or not path.is_file():
        raise ValueError("lab capability must be a regular file")
    if stat.S_IMODE(metadata.st_mode) != 0o600 or metadata.st_uid != os.getuid():
        raise PermissionError("lab capability must be owner-owned with mode 0600")
    return capability


def verify_lab_trace(path: str | Path) -> tuple[dict[str, Any], ...]:
    """Strictly verify and return the provider-authored public call trace."""

    trace = Path(path).resolve()
    if trace.is_symlink() or not trace.is_file():
        raise ValueError("lab trace must be a regular file")
    head = _ZERO_DIGEST
    records: list[dict[str, Any]] = []
    required = {
        "schema_version",
        "sequence",
        "previous_sha256",
        "request_id",
        "namespace",
        "method",
        "params",
        "result",
        "record_sha256",
    }
    for sequence, line in enumerate(trace.read_text(encoding="utf-8").splitlines(), 1):
        raw = json.loads(line)
        if not isinstance(raw, dict) or set(raw) != required:
            raise ValueError("lab trace record has an invalid shape")
        if raw["schema_version"] != TRACE_SCHEMA_VERSION or raw["sequence"] != sequence:
            raise ValueError("lab trace sequence or schema is invalid")
        if raw["namespace"] not in _METHODS or raw["method"] not in _METHODS[
            raw["namespace"]
        ]:
            raise ValueError("lab trace contains an unexposed call")
        if not isinstance(raw["params"], dict) or not isinstance(raw["result"], dict):
            raise ValueError("lab trace params and result must be objects")
        observed = raw["record_sha256"]
        body = {key: value for key, value in raw.items() if key != "record_sha256"}
        expected = hashlib.sha256(canonical_json(body).encode()).hexdigest()
        if raw["previous_sha256"] != head or observed != expected:
            raise ValueError("lab trace hash chain is invalid")
        head = observed
        records.append(raw)
    return tuple(records)


@dataclass(frozen=True)
class ContinuousLabFacades:
    """Trusted factory result consumed by the provider CLI."""

    instrument: ServingSimInstrumentMCP
    evidence: ServingEvidenceTreeFacade
    close: Callable[[], None] | None = None
    lab_commitment: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, ServingSimInstrumentMCP):
            raise TypeError("instrument must be a ServingSimInstrumentMCP")
        if not isinstance(self.evidence, ServingEvidenceTreeFacade):
            raise TypeError("evidence must be a ServingEvidenceTreeFacade")
        if self.close is not None and not callable(self.close):
            raise TypeError("close must be callable")
        if self.lab_commitment is not None and _SHA256_RE.fullmatch(
            self.lab_commitment
        ) is None:
            raise ValueError("facade lab_commitment must be a SHA-256 digest")


def _peer_uid(connection: socket.socket) -> int | None:
    if sys.platform.startswith("linux") and hasattr(socket, "SO_PEERCRED"):
        credentials = connection.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
        )
        _, uid, _ = struct.unpack("3i", credentials)
        return uid
    getpeereid = getattr(connection, "getpeereid", None)
    if callable(getpeereid):  # pragma: no cover - platform dependent
        uid, _ = getpeereid()
        return int(uid)
    return None


class ContinuousLabDispatcher:
    """Authenticate, route, sanitize, and hash-chain public lab calls."""

    def __init__(
        self,
        facades: ContinuousLabFacades,
        capability: str,
        *,
        trace_path: Path | None = None,
        sensitive_values: tuple[str, ...] = (),
    ) -> None:
        self.facades = facades
        self._capability = capability
        self._sensitive_values = tuple(
            item for item in sensitive_values if isinstance(item, str) and item
        )
        self.trace_path = trace_path
        self._trace_lock = threading.Lock()
        self._trace_sequence, self._trace_head = self._verify_existing_trace()

    def _verify_existing_trace(self) -> tuple[int, str]:
        if self.trace_path is None or not self.trace_path.exists():
            return 0, _ZERO_DIGEST
        records = verify_lab_trace(self.trace_path)
        return (
            len(records),
            _ZERO_DIGEST if not records else str(records[-1]["record_sha256"]),
        )

    def _unsafe_string(self, value: str) -> bool:
        return _ABSOLUTE_PATH_RE.search(value) is not None or any(
            sensitive in value for sensitive in self._sensitive_values
        )

    def _sanitize(self, value: object, *, message_field: bool = False) -> object:
        if isinstance(value, str):
            if not self._unsafe_string(value):
                return value
            if message_field:
                return "provider detail redacted"
            raise LabBridgeError("provider result contained a private value")
        if isinstance(value, Mapping):
            return {
                str(key): self._sanitize(item, message_field=str(key) == "message")
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._sanitize(item) for item in value]
        if value is None or isinstance(value, (bool, int, float)):
            return value
        raise LabBridgeError("provider result contained a non-JSON value")

    def _append_trace(
        self,
        *,
        request_id: str,
        namespace: str,
        method: str,
        params: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> None:
        if self.trace_path is None:
            return
        with self._trace_lock:
            sequence = self._trace_sequence + 1
            body = {
                "schema_version": TRACE_SCHEMA_VERSION,
                "sequence": sequence,
                "previous_sha256": self._trace_head,
                "request_id": request_id,
                "namespace": namespace,
                "method": method,
                "params": dict(params),
                "result": dict(result),
            }
            digest = hashlib.sha256(canonical_json(body).encode()).hexdigest()
            record = {**body, "record_sha256": digest}
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8", newline="\n") as output:
                output.write(canonical_json(record) + "\n")
                output.flush()
                os.fsync(output.fileno())
            self._trace_sequence = sequence
            self._trace_head = digest

    def dispatch(self, request: object) -> dict[str, Any]:
        expected = {
            "schema_version",
            "request_id",
            "capability",
            "namespace",
            "method",
            "params",
        }
        if not isinstance(request, dict) or set(request) != expected:
            raise LabBridgeError("RPC request has an invalid shape")
        if request["schema_version"] != BRIDGE_PROTOCOL_VERSION:
            raise LabBridgeError("RPC protocol version is unsupported")
        request_id = request["request_id"]
        capability = request["capability"]
        namespace = request["namespace"]
        method = request["method"]
        params = request["params"]
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise LabBridgeError("RPC request_id is invalid")
        if not isinstance(capability, str) or not hmac.compare_digest(
            capability, self._capability
        ):
            raise PermissionError("lab capability rejected")
        if not isinstance(namespace, str) or namespace not in _METHODS:
            raise LabBridgeError("RPC namespace is not exposed")
        if not isinstance(method, str) or method not in _METHODS[namespace]:
            raise LabBridgeError("RPC method is not exposed")
        if not isinstance(params, dict):
            raise LabBridgeError("RPC params must be an object")
        if (namespace, method) in _NO_PARAMETER_METHODS and params:
            raise LabBridgeError(f"{method} accepts no parameters")
        facade: object = (
            self.facades.instrument
            if namespace == INSTRUMENT_NAMESPACE
            else self.facades.evidence
        )
        handler = getattr(facade, method)
        result = handler(**params)
        if not isinstance(result, dict):
            raise LabBridgeError("provider handler returned a non-object")
        sanitized = self._sanitize(result)
        assert isinstance(sanitized, dict)
        self._append_trace(
            request_id=request_id,
            namespace=namespace,
            method=method,
            params=params,
            result=sanitized,
        )
        return {
            "schema_version": BRIDGE_PROTOCOL_VERSION,
            "request_id": request_id,
            "result": sanitized,
        }


class _RequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server = self.server
        assert isinstance(server, ContinuousLabUnixServer)
        uid = _peer_uid(self.connection)
        if uid is not None and uid != server.expected_uid:
            server.record_transport("peer_uid_rejected", None)
            return
        raw = self.rfile.readline(MAX_MESSAGE_BYTES + 1)
        if not raw or len(raw) > MAX_MESSAGE_BYTES or not raw.endswith(b"\n"):
            server.record_transport("request_size_rejected", None)
            return
        request_id: str | None = None
        try:
            request = json.loads(raw)
            if isinstance(request, dict) and isinstance(request.get("request_id"), str):
                request_id = request["request_id"]
            response = server.dispatcher.dispatch(request)
            outcome = "accepted"
        except PermissionError:
            response = {
                "schema_version": BRIDGE_PROTOCOL_VERSION,
                "request_id": request_id,
                "error": {"type": "PermissionError", "message": "request rejected"},
            }
            outcome = "capability_rejected"
        except LabBridgeError as error:
            response = {
                "schema_version": BRIDGE_PROTOCOL_VERSION,
                "request_id": request_id,
                "error": {"type": type(error).__name__, "message": str(error)},
            }
            outcome = "protocol_rejected"
        except (TypeError, ValueError):
            response = {
                "schema_version": BRIDGE_PROTOCOL_VERSION,
                "request_id": request_id,
                "error": {
                    "type": "ProviderError",
                    "message": "provider rejected request",
                },
            }
            outcome = "provider_rejected"
        except BaseException:
            response = {
                "schema_version": BRIDGE_PROTOCOL_VERSION,
                "request_id": request_id,
                "error": {"type": "ProviderError", "message": "provider failed closed"},
            }
            outcome = "provider_failed"
        server.record_transport(outcome, request_id)
        self.wfile.write((canonical_json(response) + "\n").encode())


class ContinuousLabUnixServer(socketserver.ThreadingUnixStreamServer):
    """Same-UID Unix broker with a single investigator-visible socket."""

    daemon_threads = True
    allow_reuse_address = False

    def __init__(
        self,
        socket_path: Path,
        dispatcher: ContinuousLabDispatcher,
        *,
        transport_audit_path: Path | None = None,
        expected_uid: int | None = None,
    ) -> None:
        if socket_path.name != SOCKET_BASENAME:
            raise ValueError(f"lab socket must be named {SOCKET_BASENAME}")
        if len(os.fsencode(socket_path)) >= 100:
            raise ValueError("lab Unix socket path is too long")
        socket_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(socket_path.parent, 0o700)
        if socket_path.exists() or socket_path.is_symlink():
            raise FileExistsError("lab socket path is already occupied")
        self.dispatcher = dispatcher
        self.expected_uid = os.getuid() if expected_uid is None else expected_uid
        self.transport_audit_path = transport_audit_path
        self._audit_lock = threading.Lock()
        self._audit_sequence = 0
        if transport_audit_path is not None and transport_audit_path.exists():
            self._audit_sequence = len(
                [
                    line
                    for line in transport_audit_path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line
                ]
            )
        super().__init__(str(socket_path), _RequestHandler)
        os.chmod(socket_path, 0o600)

    def record_transport(self, outcome: str, request_id: str | None) -> None:
        if self.transport_audit_path is None:
            return
        with self._audit_lock:
            self._audit_sequence += 1
            record = {
                "sequence": self._audit_sequence,
                "outcome": outcome,
                "request_id": request_id,
            }
            self.transport_audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.transport_audit_path.open(
                "a", encoding="utf-8", newline="\n"
            ) as output:
                output.write(canonical_json(record) + "\n")

    def server_close(self) -> None:
        socket_path = Path(self.server_address)
        super().server_close()
        with suppress(FileNotFoundError):
            socket_path.unlink()


class ContinuousLabClient:
    """Namespace-bound synchronous client used by one public stdio process."""

    def __init__(
        self,
        socket_path: str | Path,
        capability: str,
        namespace: str,
        *,
        timeout: float = LAB_CALL_TIMEOUT_SECONDS,
    ) -> None:
        self.socket_path = Path(socket_path)
        if self.socket_path.name != SOCKET_BASENAME:
            raise ValueError(f"lab socket must be named {SOCKET_BASENAME}")
        if (
            not isinstance(capability, str)
            or len(capability) != 64
            or any(character not in "0123456789abcdef" for character in capability)
        ):
            raise ValueError("lab capability has an invalid format")
        if namespace not in _METHODS:
            raise ValueError("client namespace is not exposed")
        if timeout <= 0:
            raise ValueError("lab client timeout must be positive")
        self.capability = capability
        self.namespace = namespace
        self.timeout = timeout

    def call(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if method not in _METHODS[self.namespace]:
            raise LabBridgeError("client method is not exposed")
        request_id = uuid.uuid4().hex
        request = {
            "schema_version": BRIDGE_PROTOCOL_VERSION,
            "request_id": request_id,
            "capability": self.capability,
            "namespace": self.namespace,
            "method": method,
            "params": dict(params or {}),
        }
        encoded = (canonical_json(request) + "\n").encode()
        if len(encoded) > MAX_MESSAGE_BYTES:
            raise LabBridgeError("RPC request exceeds the size limit")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout)
            connection.connect(str(self.socket_path))
            connection.sendall(encoded)
            with connection.makefile("rb") as source:
                raw = source.readline(MAX_MESSAGE_BYTES + 1)
        if not raw or len(raw) > MAX_MESSAGE_BYTES or not raw.endswith(b"\n"):
            raise LabBridgeError("provider response is missing or oversized")
        response = json.loads(raw)
        if (
            not isinstance(response, dict)
            or response.get("schema_version") != BRIDGE_PROTOCOL_VERSION
            or response.get("request_id") != request_id
        ):
            raise LabBridgeError("provider response is not bound to this request")
        if "error" in response:
            error = response["error"]
            message = (
                error.get("message", "request rejected")
                if isinstance(error, dict)
                else "request rejected"
            )
            raise LabBridgeError(str(message))
        if set(response) != {"schema_version", "request_id", "result"}:
            raise LabBridgeError("provider response has an invalid shape")
        result = response["result"]
        if not isinstance(result, dict):
            raise LabBridgeError("provider result must be an object")
        return result


class PublicInstrumentFacade:
    def __init__(self, client: ContinuousLabClient) -> None:
        if client.namespace != INSTRUMENT_NAMESPACE:
            raise ValueError("instrument facade requires the instrument namespace")
        self.client = client

    def get_lab_status(self) -> dict[str, Any]:
        return self.client.call("get_lab_status")

    def start_experiment(self, request: dict[str, object]) -> dict[str, Any]:
        return self.client.call("start_experiment", {"request": request})

    def get_experiment_status(self, experiment_id: str) -> dict[str, Any]:
        return self.client.call(
            "get_experiment_status", {"experiment_id": experiment_id}
        )

    def get_experiment_result(self, experiment_id: str) -> dict[str, Any]:
        return self.client.call(
            "get_experiment_result", {"experiment_id": experiment_id}
        )

    def list_experiments(self) -> dict[str, Any]:
        return self.client.call("list_experiments")

    def cancel_experiment(self, experiment_id: str) -> dict[str, Any]:
        return self.client.call("cancel_experiment", {"experiment_id": experiment_id})

    def export_reference_dataset(self, relative_path: str) -> dict[str, Any]:
        return self.client.call(
            "export_reference_dataset", {"relative_path": relative_path}
        )

    def export_exploratory_dataset(self, relative_path: str) -> dict[str, Any]:
        return self.client.call(
            "export_exploratory_dataset", {"relative_path": relative_path}
        )


class PublicEvidenceFacade:
    def __init__(self, client: ContinuousLabClient) -> None:
        if client.namespace != EVIDENCE_NAMESPACE:
            raise ValueError("evidence facade requires the evidence namespace")
        self.client = client

    def list_serving_claim_templates(self) -> dict[str, Any]:
        return self.client.call("list_serving_claim_templates")

    def register_serving_claim(
        self, raw_claim: dict[str, Any], evidence_experiment_ids: list[str]
    ) -> dict[str, Any]:
        return self.client.call(
            "register_serving_claim",
            {
                "raw_claim": raw_claim,
                "evidence_experiment_ids": evidence_experiment_ids,
            },
        )

    def advance_claim(
        self, claim_id: str, max_observations: int | None = None
    ) -> dict[str, Any]:
        if max_observations not in {None, 1}:
            raise ValueError(
                "the continuous lab advances one sealed observation per tool call"
            )
        return self.client.call(
            "advance_claim",
            {"claim_id": claim_id, "max_observations": 1},
        )

    def get_claim_state(self, claim_id: str) -> dict[str, Any]:
        return self.client.call("get_claim_state", {"claim_id": claim_id})

    def list_claims(self) -> dict[str, Any]:
        return self.client.call("list_claims")

    def finish_run(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.client.call("finish_run", {"summary": summary})


def write_public_mcp_spec(capability_record: Path, output: Path) -> dict[str, Any]:
    """Write the two public MCP definitions using container namespace paths only."""

    raw = _read_json_object(capability_record.resolve())
    if set(raw) != {"schema_version", "lab_commitment", "capability"}:
        raise ValueError("lab capability record has an invalid shape")
    if raw["schema_version"] != CAPABILITY_SCHEMA_VERSION:
        raise ValueError("lab capability record has an unsupported version")
    capability = raw["capability"]
    if not isinstance(capability, str) or len(capability) != 64:
        raise ValueError("lab capability record is malformed")
    base_args = [
        "-m",
        "carbonforge_minilab_host.servingsim.lab_v2_bridge",
        "stdio",
        "--socket",
        "/run/evidencetree-provider/provider.sock",
        "--capability",
        capability,
        "--namespace",
    ]
    spec = {
        "schema_version": PUBLIC_SPEC_SCHEMA_VERSION,
        "lab_commitment": raw["lab_commitment"],
        "servers": {
            namespace: {
                "command": "/runtime/agent-venv/bin/python",
                "args": [*base_args, namespace],
                "cwd": "/runtime/agent-venv",
                "environment": {},
            }
            for namespace in (INSTRUMENT_NAMESPACE, EVIDENCE_NAMESPACE)
        },
        "isolation_attestation": "/public/isolation-attestation.json",
    }
    _write_once(output.resolve(), spec)
    return spec


def _load_factory(specification: str) -> Callable[[Path], ContinuousLabFacades]:
    if ":" not in specification:
        raise ValueError("provider factory must use module:callable syntax")
    module_name, attribute = specification.rsplit(":", 1)
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError("provider factory is not callable")
    return factory


def _run_provider(args: argparse.Namespace) -> int:
    factory = _load_factory(args.factory)
    facades = factory(args.config.resolve())
    if not isinstance(facades, ContinuousLabFacades):
        raise TypeError("provider factory must return ContinuousLabFacades")
    if facades.lab_commitment != args.lab_commitment:
        if facades.close is not None:
            facades.close()
        raise ValueError("provider configuration belongs to another laboratory")
    capability = load_or_create_capability(
        args.capability_record.resolve(), args.lab_commitment
    )
    sensitive = tuple(
        str(path.resolve())
        for path in (
            args.config,
            args.trace,
            args.socket,
            args.capability_record,
            args.transport_audit,
            args.ready,
        )
    )
    server = ContinuousLabUnixServer(
        args.socket.resolve(),
        ContinuousLabDispatcher(
            facades,
            capability,
            trace_path=args.trace.resolve(),
            sensitive_values=sensitive,
        ),
        transport_audit_path=args.transport_audit.resolve(),
    )
    _write_once(
        args.ready.resolve(),
        {
            "schema_version": READY_SCHEMA_VERSION,
            "socket_basename": SOCKET_BASENAME,
            "lab_commitment": args.lab_commitment,
            "capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
        },
    )

    def stop(_signum: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        server.server_close()
        if facades.close is not None:
            facades.close()
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="servingsim-continuous-lab-bridge")
    commands = parser.add_subparsers(dest="command", required=True)
    provider = commands.add_parser("provider")
    provider.add_argument("--factory", required=True)
    provider.add_argument("--config", type=Path, required=True)
    provider.add_argument("--lab-commitment", required=True)
    provider.add_argument("--trace", type=Path, required=True)
    provider.add_argument("--socket", type=Path, required=True)
    provider.add_argument("--capability-record", type=Path, required=True)
    provider.add_argument("--transport-audit", type=Path, required=True)
    provider.add_argument("--ready", type=Path, required=True)
    stdio = commands.add_parser("stdio")
    stdio.add_argument("--socket", type=Path, required=True)
    stdio.add_argument("--capability", required=True)
    stdio.add_argument(
        "--namespace", choices=(INSTRUMENT_NAMESPACE, EVIDENCE_NAMESPACE), required=True
    )
    stdio.add_argument(
        "--timeout-seconds", type=float, default=LAB_CALL_TIMEOUT_SECONDS
    )
    public = commands.add_parser("write-public-spec")
    public.add_argument("--capability-record", type=Path, required=True)
    public.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "provider":
        return _run_provider(args)
    if args.command == "write-public-spec":
        print(canonical_json(write_public_mcp_spec(args.capability_record, args.output)))
        return 0
    client = ContinuousLabClient(
        args.socket, args.capability, args.namespace, timeout=args.timeout_seconds
    )
    if args.namespace == INSTRUMENT_NAMESPACE:
        server = build_servingsim_instrument_mcp_server(PublicInstrumentFacade(client))
    else:
        server = build_serving_evidence_mcp_server(PublicEvidenceFacade(client))  # type: ignore[arg-type]
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
