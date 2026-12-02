from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import pytest

from carbonforge_minilab_host.servingsim.claims_v2 import ServingEvidenceTreeFacade
from carbonforge_minilab_host.servingsim.instrument_v2 import ServingSimInstrumentMCP
from carbonforge_minilab_host.servingsim.lab_v2_bridge import (
    BRIDGE_PROTOCOL_VERSION,
    CAPABILITY_SCHEMA_VERSION,
    EVIDENCE_NAMESPACE,
    INSTRUMENT_NAMESPACE,
    ContinuousLabDispatcher,
    ContinuousLabFacades,
    LabBridgeError,
    load_or_create_capability,
    verify_lab_trace,
    write_public_mcp_spec,
)
from evidence_tree.procedures import ELOND
from evidence_tree.service import EvidenceTree


class _StatusOnlyInstrument:
    def __init__(self, status: dict[str, object] | None = None) -> None:
        self.status = status or {"schema_version": "test.lab.v2", "ready": True}

    def lab_status(self) -> dict[str, object]:
        return dict(self.status)


def _facades(tmp_path: Path, *, status: dict[str, object] | None = None) -> tuple[
    ContinuousLabFacades, EvidenceTree
]:
    tree = EvidenceTree.create(
        tmp_path / "state",
        run_id="continuous-test",
        providers=[],
        procedure=ELOND(0.05),
    )
    instrument = ServingSimInstrumentMCP(_StatusOnlyInstrument(status))  # type: ignore[arg-type]
    return ContinuousLabFacades(instrument, ServingEvidenceTreeFacade(tree)), tree


def _request(
    *,
    namespace: str,
    method: str,
    capability: str = "a" * 64,
    params: dict[str, Any] | None = None,
    request_id: str = "request-1",
) -> dict[str, Any]:
    return {
        "schema_version": BRIDGE_PROTOCOL_VERSION,
        "request_id": request_id,
        "capability": capability,
        "namespace": namespace,
        "method": method,
        "params": params or {},
    }


def test_one_dispatcher_exposes_two_namespaces_and_hash_chains_trace(
    tmp_path: Path,
) -> None:
    facades, tree = _facades(tmp_path)
    trace = tmp_path / "provider/lab-trace.jsonl"
    dispatcher = ContinuousLabDispatcher(facades, "a" * 64, trace_path=trace)
    try:
        status = dispatcher.dispatch(
            _request(namespace=INSTRUMENT_NAMESPACE, method="get_lab_status")
        )["result"]
        assert status == {
            "ok": True,
            "schema_version": "test.lab.v2",
            "ready": True,
        }
        templates = dispatcher.dispatch(
            _request(
                namespace=EVIDENCE_NAMESPACE,
                method="list_serving_claim_templates",
                request_id="request-2",
            )
        )["result"]
        assert templates["ok"] is True
        assert set(templates["templates"]) == {
            "factor_interaction",
            "conditional_policy_rule",
        }
        records = verify_lab_trace(trace)
        assert [record["namespace"] for record in records] == [
            INSTRUMENT_NAMESPACE,
            EVIDENCE_NAMESPACE,
        ]
        assert records[1]["previous_sha256"] == records[0]["record_sha256"]
        assert "capability" not in trace.read_text(encoding="utf-8")
    finally:
        tree.close()


def test_dispatcher_rejects_cross_namespace_and_wrong_capability(tmp_path: Path) -> None:
    facades, tree = _facades(tmp_path)
    dispatcher = ContinuousLabDispatcher(facades, "a" * 64)
    try:
        with pytest.raises(LabBridgeError, match="method is not exposed"):
            dispatcher.dispatch(
                _request(namespace=INSTRUMENT_NAMESPACE, method="list_claims")
            )
        with pytest.raises(PermissionError, match="capability rejected"):
            dispatcher.dispatch(
                _request(
                    namespace=INSTRUMENT_NAMESPACE,
                    method="get_lab_status",
                    capability="b" * 64,
                )
            )
        with pytest.raises(LabBridgeError, match="accepts no parameters"):
            dispatcher.dispatch(
                _request(
                    namespace=INSTRUMENT_NAMESPACE,
                    method="get_lab_status",
                    params={"path": "relative"},
                )
            )
    finally:
        tree.close()


def test_dispatcher_fails_closed_on_provider_path(tmp_path: Path) -> None:
    private = str(tmp_path / "provider/confirmation.jsonl")
    facades, tree = _facades(tmp_path, status={"private": private})
    dispatcher = ContinuousLabDispatcher(
        facades, "a" * 64, sensitive_values=(private,)
    )
    try:
        with pytest.raises(LabBridgeError, match="private value"):
            dispatcher.dispatch(
                _request(namespace=INSTRUMENT_NAMESPACE, method="get_lab_status")
            )
    finally:
        tree.close()


def test_public_spec_contains_two_clients_but_no_host_path(tmp_path: Path) -> None:
    commitment = "c" * 64
    capability_record = tmp_path / "private/capability.json"
    capability = load_or_create_capability(capability_record, commitment)
    assert stat.S_IMODE(capability_record.stat().st_mode) == 0o600
    output = tmp_path / "public/mcp.json"
    spec = write_public_mcp_spec(capability_record, output)
    assert set(spec["servers"]) == {INSTRUMENT_NAMESPACE, EVIDENCE_NAMESPACE}
    encoded = json.dumps(spec, sort_keys=True)
    assert str(tmp_path) not in encoded
    assert capability in encoded
    assert json.loads(capability_record.read_text(encoding="utf-8")) == {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "lab_commitment": commitment,
        "capability": capability,
    }
