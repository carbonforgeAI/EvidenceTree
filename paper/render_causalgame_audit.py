#!/usr/bin/env python3
"""Validate the frozen complete CausalGame audit and render TeX macros.

The paper reports protocol-integrity counts, not a CausalGame score or an
investigator-condition effect. The independently regenerated audit is bound to
the published evidence bundle by its manifest; this renderer checks that
binding and emits only the quantities used by the manuscript.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = HERE / "data/causalgame/complete-18pair-v1"
DEFAULT_OUTPUT = HERE / "tables/causalgame_audit_metrics.tex"

AUDIT_SCHEMA = "evidencetree.causalgame-complete-audit.v1"
BUNDLE_SCHEMA = "evidencetree.causalgame-complete-bundle.v1"
ARMS = ("domain_prompt_only", "evidence_gated_investigation")
AUDIT_SHA256 = "6135d426fd9c5d31be51bdc4e9121c843508ecc0b4b2f7b2aa66927e782be5b0"
MANIFEST_SHA256 = "ddf05d059e9d3ee84d1211274f376befd375b85c128e06c1078d7bd2db165135"


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"missing frozen artifact: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def _load_manifested_audit(bundle: Path) -> tuple[dict[str, Any], str, str]:
    manifest_path = bundle / "BUNDLE-MANIFEST.json"
    detached_path = bundle / "BUNDLE-MANIFEST.sha256"
    audit_path = bundle / "complete-run-audit.json"
    manifest = _read_object(manifest_path)
    _require(
        manifest.get("schema_version") == BUNDLE_SCHEMA,
        "CausalGame bundle schema changed",
    )

    fields = detached_path.read_text(encoding="utf-8").split()
    _require(
        len(fields) == 2 and fields[1] == "BUNDLE-MANIFEST.json",
        "malformed CausalGame bundle digest",
    )
    manifest_sha = _sha256(manifest_path)
    _require(fields[0] == manifest_sha, "CausalGame bundle-manifest digest mismatch")
    _require(manifest_sha == MANIFEST_SHA256, "frozen CausalGame manifest changed")

    record = manifest.get("files", {}).get("complete-run-audit.json")
    _require(isinstance(record, dict), "bundle manifest omits complete-run-audit.json")
    audit_sha = _sha256(audit_path)
    _require(
        record.get("bytes") == audit_path.stat().st_size
        and record.get("sha256") == audit_sha
        and audit_sha == AUDIT_SHA256,
        "complete CausalGame audit is not bound by the bundle manifest",
    )
    return _read_object(audit_path), audit_sha, manifest_sha


def _validate(audit: dict[str, Any]) -> dict[str, int]:
    _require(
        audit.get("schema_version") == AUDIT_SCHEMA,
        "complete CausalGame audit schema changed",
    )
    scope = audit.get("scope", {})
    _require(
        scope.get("task_pairs") == 18
        and scope.get("arms") == list(ARMS)
        and scope.get("sessions") == 36
        and scope.get("complete_preregistered_prefix_not_full_14_scenario_benchmark")
        is True,
        "CausalGame campaign scope changed",
    )

    integrity = audit.get("integrity", {})
    required_checks = (
        "session_summaries_match_run_summary",
        "seed_commitments_verified",
        "public_mcp_traces_verified",
        "frozen_submission_and_receipt_digests_verified",
        "prospective_ledger_order_verified",
        "receipt_outcome_prefixes_match_ledgers",
        "final_family_replays_verified",
    )
    _require(
        all(integrity.get(name) is True for name in required_checks),
        "one or more CausalGame integrity checks failed",
    )

    rows = [audit.get("per_arm", {}).get(arm, {}) for arm in ARMS]
    for row in rows:
        _require(
            row.get("sessions") == 18
            and row.get("claims") == 18
            and row.get("verifications") == 18
            and row.get("final_replay_verified") is True
            and row.get("finished") is True,
            "CausalGame arm scope or final replay changed",
        )

    totals = audit.get("totals", {})
    expected = {
        "sessions": 36,
        "supports": 20,
        "inconclusives": 16,
        "observations": 20_246,
        "events": 20_322,
    }
    _require(
        all(totals.get(name) == value for name, value in expected.items()),
        "CausalGame aggregate counts changed",
    )
    _require(
        sum(int(row["supports"]) for row in rows) == expected["supports"]
        and sum(int(row["inconclusives"]) for row in rows)
        == expected["inconclusives"]
        and sum(int(row["observations"]) for row in rows)
        == expected["observations"]
        and sum(int(row["events"]) for row in rows) == expected["events"],
        "CausalGame per-arm and aggregate counts disagree",
    )
    _require(
        len(audit.get("session_witnesses", [])) == expected["sessions"],
        "CausalGame session witnesses are incomplete",
    )
    return {
        **expected,
        "claims": sum(int(row["claims"]) for row in rows),
        "families": len(rows),
        "pairs": int(scope["task_pairs"]),
        "provider_outcomes": expected["sessions"] * 1_000,
    }


def render(bundle: Path, output: Path) -> None:
    audit, audit_sha, manifest_sha = _load_manifested_audit(bundle)
    values = _validate(audit)

    def fmt(value: int) -> str:
        return f"{value:,}".replace(",", r"{,}")

    lines = [
        "% Generated by render_causalgame_audit.py from the frozen evidence bundle.",
        rf"\newcommand{{\CGAuditClaims}}{{{values['claims']}}}",
        rf"\newcommand{{\CGAuditSupports}}{{{values['supports']}}}",
        rf"\newcommand{{\CGAuditInconclusives}}{{{values['inconclusives']}}}",
        rf"\newcommand{{\CGAuditObservations}}{{{fmt(values['observations'])}}}",
        rf"\newcommand{{\CGAuditProviderOutcomes}}{{{fmt(values['provider_outcomes'])}}}",
        rf"\newcommand{{\CGAuditEvents}}{{{fmt(values['events'])}}}",
        rf"\newcommand{{\CGAuditFamilies}}{{{values['families']}}}",
        rf"\newcommand{{\CGAuditSessions}}{{{values['sessions']}}}",
        rf"\newcommand{{\CGAuditPairs}}{{{values['pairs']}}}",
        r"\newcommand{\CGAuditAuditSHA}{\url{" + audit_sha + "}}",
        r"\newcommand{\CGAuditManifestSHA}{\url{" + manifest_sha + "}}",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"validated {values['claims']} claims; wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(args.bundle, args.output)


if __name__ == "__main__":
    main()
