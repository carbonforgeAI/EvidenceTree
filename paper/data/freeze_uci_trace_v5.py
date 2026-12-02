"""Freeze the paper-local projection of the UCI Concrete schema-v5 ledger.

Reads the attested local demo ledger and writes ``uci_model_validation_trace_v5.json``
with the scalar summary used by the paper plus the per-observation verification
log e-value trajectory used by Figure 1.  Re-running this script must reproduce
the checked-in file byte for byte; it never edits the ledger.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEDGER = HERE / "uci-concrete/events-20260820T153308.760162Z-173459cc.jsonl"
MANIFEST = HERE / "uci-concrete/manifest.json"
SOURCE_LEDGER = (
    "demos/uci-concrete/runs/evidencetree/concrete-v1/"
    "events-20260820T153308.760162Z-173459cc.jsonl"
)
OUT = HERE / "uci_model_validation_trace_v5.json"
BUNDLE = HERE / "uci-concrete"
SUMMARY = BUNDLE / "discovery_confirmation_summary.md"
PROSPECTUS_1 = BUNDLE / "prospectus-engineered-v1.json"
PROSPECTUS_2 = BUNDLE / "prospectus-engineered-v2.json"
CANDIDATE_1 = BUNDLE / "candidate-engineered-v1.json"
CANDIDATE_2 = BUNDLE / "candidate-engineered-v2.json"

EXPECTED_SHA256 = {
    LEDGER: "9e3aea646dc038e492a728c9585c16d84aa4e3bf944010a1b992f7fffcc3013a",
    MANIFEST: "bf916b2194701738d9180498128acd42992212f76de1e751c7dee3ed7b43594f",
    SUMMARY: "add551c9b451b056cc28ac256be8aabf6e952876b7e8924f49a1236099806c47",
    PROSPECTUS_1: "f17ffe3934e995f58d5d5ef6d7c44d529de5733bacc549fe3c5620aa3ee740ed",
    PROSPECTUS_2: "dafa22788824649f1d63b4ede735ff24f716ef449c0d676954ff7fa05c3098db",
    CANDIDATE_1: "6bf1b86402094f1af8893bf15795526109016d8a146de230d1d41708801d4275",
    CANDIDATE_2: "66b5a16d48ee5c8bee5e296993d9eaee8a72d778dad177b8829c2ddf9b679ae8",
}


def _find_key(obj: object, names: tuple[str, ...]) -> list[object]:
    """Collect every value stored under one of ``names`` anywhere in ``obj``."""
    found: list[object] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in names:
                found.append(value)
            found.extend(_find_key(value, names))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(_find_key(value, names))
    return found


def main() -> None:
    for path, expected in EXPECTED_SHA256.items():
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        assert observed == expected, f"source hash changed for {path}: {observed}"
    prospectus_1 = json.loads(PROSPECTUS_1.read_text(encoding="utf-8"))
    prospectus_2 = json.loads(PROSPECTUS_2.read_text(encoding="utf-8"))
    candidate_1 = json.loads(CANDIDATE_1.read_text(encoding="utf-8"))
    candidate_2 = json.loads(CANDIDATE_2.read_text(encoding="utf-8"))
    assert prospectus_1["candidate"]["sha256"] == EXPECTED_SHA256[CANDIDATE_1]
    assert prospectus_2["candidate"]["sha256"] == EXPECTED_SHA256[CANDIDATE_2]
    assert candidate_1["candidate_name"] == "engineered-v1"
    assert candidate_2["candidate_name"] == "engineered-v2"

    rows = [
        json.loads(line)
        for line in LEDGER.read_text(encoding="utf-8").splitlines()
    ]
    started = next(r for r in rows if r["type"] == "run_started")
    prepared = [r for r in rows if r["type"] == "verification_prepared"]
    activated = [r for r in rows if r["type"] == "verification_activated"]
    observed = [r for r in rows if r["type"] == "observation_recorded"]
    claim = prepared[0]["payload"]["compiled"]["claim"]
    act = activated[0]["payload"]

    replications = []
    for prep, actv in zip(prepared, activated, strict=True):
        vid = actv["payload"]["verification_id"]
        obs = [r["payload"] for r in observed if r["payload"]["verification_id"] == vid]
        positions = [o["position"] for o in obs]
        assert positions == list(range(1, len(obs) + 1)), vid
        terminal = obs[-1]["terminal"]
        baseline = actv["payload"]["claim_log_e_baseline"]
        final = obs[-1]["log_e_value"]
        caps = {
            int(c)
            for c in _find_key(
                prep["payload"], ("maximum_observations", "sample_cap")
            )
        }
        assert len(caps) == 1, f"ambiguous cap for {vid}: {caps}"
        rep = {
            "resource": prep["payload"]["binding"]["resource_id"].split("/")[-1],
            "resource_id": prep["payload"]["binding"]["resource_id"],
            "observations": len(obs),
            "sample_cap": caps.pop(),
            "log_e_baseline": baseline,
            "verification_log_e": final,
            "cumulative_log_e": baseline + final,
        }
        if terminal["state"] == "supported":
            rep["cumulative_e"] = math.exp(baseline + final)
        rep["state"] = terminal["state"]
        rep["reason"] = terminal["reason"]
        rep["log_e_trajectory"] = [o["log_e_value"] for o in obs]
        replications.append(rep)

    summary = {
        "schema_version": 1,
        "trace_kind": "attested_local_schema_v5_demo",
        "source": {
            "summary": (
                "demos/uci-concrete/artifacts/discovery_confirmation_summary.md"
            ),
            "prospectus_1": (
                "demos/uci-concrete/analysis/prospectuses/engineered-v1.json"
            ),
            "prospectus_2": (
                "demos/uci-concrete/analysis/prospectuses/engineered-v2.json"
            ),
            # Preserve the path recorded when the projection was frozen. The exact
            # ledger bytes are now bundled under paper/data/uci-concrete so a clean
            # clone can reproduce this file without the original ignored run tree.
            "ledger": SOURCE_LEDGER,
            "freeze_script": "paper/data/freeze_uci_trace_v5.py",
        },
        # The ledger records the run, not the client session.  These facts come from
        # the local Codex session log that produced it (outside the repository) and
        # are recorded here so the paper's attribution is reproducible from this file.
        "investigator_session": {
            "client": "Codex CLI 0.148.0",
            "model_alias": "gpt-5.6-sol",
            "reasoning_effort": "low",
            "protocol": "demos/uci-concrete/AGENTS.md (no scientific-method skill)",
            "rollout": "rollout-2026-08-20T11-33-08-01a01fcd-fb55-78f2-91c1-774906471476",
        },
        "procedure": started["payload"]["procedure"],
        "discovery": {
            "rows": candidate_1["training_rows"],
            "specifications_screened": len(
                prospectus_1["discovery_evaluation"]["leaderboard"]
            ),
            "candidate": "engineered-v1",
            "candidate_sha256": claim["metadata"]["candidate_sha256"],
            "mean_mae_improvement_mpa": prospectus_1["discovery_evaluation"][
                "nested_oof_improvement_mpa"
            ],
            "lower_90_mpa": prospectus_1["discovery_evaluation"]["nested_oof_lower_90_mpa"],
        },
        "claim": {
            "statement": claim["statement"],
            "endpoint": claim["endpoint"],
            "population": claim["population"],
            "hypothesis": claim["hypothesis"],
            "scientific_digest": act["claim_digest"],
            "margin_mpa": prospectus_1["claim_plan"]["target_improvement_mpa"],
            "readiness_probability": prospectus_1["power_simulation"]["estimated_power"],
            "readiness_minimum": prospectus_1["readiness"]["minimum_power"],
            "claim_index": act["claim_index"],
            "allocated_alpha": act["allocated_alpha"],
            "log_threshold": act["log_threshold"],
        },
        "replications": replications,
        "replay": {"verified": True, "events": len(rows), "observations": len(observed)},
        "next_claim": {
            "margin_mpa": prospectus_2["claim_plan"]["target_improvement_mpa"],
            "readiness_probability": prospectus_2["power_simulation"]["estimated_power"],
            "readiness_minimum": prospectus_2["readiness"]["minimum_power"],
            "eligible": prospectus_2["readiness"]["eligible"],
            "resources_left_unopened": ["heldout-v3", "heldout-v4"],
        },
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {OUT.relative_to(ROOT)}: "
        f"{len(rows)} events, {len(observed)} observations"
    )


if __name__ == "__main__":
    main()
