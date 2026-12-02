from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from carbonforge_minilab_host.servingsim.claims_v2 import (
    CLAIM_SCHEMA_VERSION,
    ConditionalPolicyRuleClaim,
    FactorInteractionClaim,
    PolicyRuleEntry,
    ServingEvidenceTreeFacade,
    compile_serving_claim,
    compile_serving_confirmation_plan,
    compile_serving_request,
    serving_claim_from_dict,
    serving_claim_from_ir,
)
from carbonforge_minilab_host.servingsim.schema import (
    BASELINE_POLICY,
    ServingPolicyId,
    canonical_factor_grid,
)
from evidence_tree import ELOND, EvidenceTree
from evidence_tree.compiler import compile_verification
from evidence_tree.provider import ConfirmationObservation, ResourceBinding


def _interaction_raw() -> dict[str, str]:
    return {
        "claim_type": "factor_interaction",
        "factor": "prefix_reuse",
        "favored_level": "high",
        "reference_level": "none",
        "candidate_policy_id": "cache_on_batch_conservative",
        "baseline_policy_id": "cache_off_batch_conservative",
    }


def _rule_raw(
    policy: ServingPolicyId = ServingPolicyId.CACHE_ON_BATCH_AGGRESSIVE,
) -> dict[str, object]:
    return {
        "claim_type": "conditional_policy_rule",
        "rule": [
            {"context": context.to_dict(), "policy_id": policy.value}
            for context in canonical_factor_grid()
        ],
    }


@dataclass
class _Provider:
    resource_id: str
    values: tuple[float, ...]
    provider_id: str = "servingsim-v2-test-provider"
    provider_version: str = "test"
    binding: ResourceBinding | None = field(default=None, init=False)

    def prepare(self, claim):  # type: ignore[no-untyped-def]
        return compile_serving_confirmation_plan(
            claim,
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            resource_id=self.resource_id,
            declared_access_mode="gated",
        )

    def reserve(self, binding: ResourceBinding) -> None:
        if self.binding is not None and self.binding != binding:
            raise ValueError("resource is already reserved")
        self.binding = binding

    def stream(self, binding: ResourceBinding):  # type: ignore[no-untyped-def]
        if binding != self.binding:
            raise ValueError("binding mismatch")
        for position, value in enumerate(self.values, 1):
            yield ConfirmationObservation(position, f"obs-{position}", value)


def test_strict_interaction_schema_and_one_intervention_contract() -> None:
    spec = serving_claim_from_dict(_interaction_raw())
    assert isinstance(spec, FactorInteractionClaim)
    assert serving_claim_from_ir(compile_serving_claim(spec)) == spec

    unknown = {**_interaction_raw(), "extra": True}
    with pytest.raises(ValueError, match="unknown fields: extra"):
        serving_claim_from_dict(unknown)

    two_interventions = {
        **_interaction_raw(),
        "candidate_policy_id": "cache_on_batch_aggressive",
    }
    with pytest.raises(ValueError, match="exactly one intervention"):
        serving_claim_from_dict(two_interventions)

    cross_factor = {
        **_interaction_raw(),
        "factor": "arrival_pattern",
        "favored_level": "bursty",
        "reference_level": "sparse",
    }
    assert isinstance(serving_claim_from_dict(cross_factor), FactorInteractionClaim)


def test_rule_requires_exactly_one_policy_for_every_context() -> None:
    spec = serving_claim_from_dict(_rule_raw())
    assert isinstance(spec, ConditionalPolicyRuleClaim)
    assert len(spec.rule) == 8
    assert tuple(entry.context for entry in spec.rule) == canonical_factor_grid()

    missing = _rule_raw()
    missing["rule"] = missing["rule"][:-1]  # type: ignore[index]
    with pytest.raises(ValueError, match="eight contexts exactly once"):
        serving_claim_from_dict(missing)

    duplicate = _rule_raw()
    duplicate["rule"] = [*duplicate["rule"][:-1], duplicate["rule"][0]]  # type: ignore[index]
    with pytest.raises(ValueError, match="eight contexts exactly once"):
        serving_claim_from_dict(duplicate)


def test_domain_compilation_emits_executable_generic_contracts() -> None:
    interaction = serving_claim_from_dict(_interaction_raw())
    compiled = compile_verification(
        compile_serving_request(
            interaction,
            provider_id="provider",
            provider_version="v2",
            resource_id="interaction-1",
        )
    )
    assert compiled.ok
    assert compiled.artifact is not None
    assert compiled.artifact.verification.observation.to_dict() == {
        "kind": "bounded_scalar",
        "lower": -1.0,
        "upper": 1.0,
    }
    assert compiled.artifact.verification.maximum_observations == 8

    rule = serving_claim_from_dict(_rule_raw())
    compiled_rule = compile_verification(
        compile_serving_request(
            rule,
            provider_id="provider",
            provider_version="v2",
            resource_id="rule-1",
        )
    )
    assert compiled_rule.ok
    assert compiled_rule.artifact is not None
    assert compiled_rule.artifact.verification.observation.to_dict() == {
        "kind": "bernoulli"
    }
    assert compiled_rule.artifact.verification.maximum_observations == 16


def test_ir_authentication_rejects_domain_metadata_on_a_changed_claim() -> None:
    spec = serving_claim_from_dict(_interaction_raw())
    generic = compile_serving_claim(spec).to_dict()
    generic["statement"] = "A different scientific statement."
    from evidence_tree import Claim

    with pytest.raises(ValueError, match="does not match"):
        serving_claim_from_ir(Claim.from_dict(generic))


def test_facade_registers_advances_and_replicates_exact_claim(tmp_path) -> None:  # type: ignore[no-untyped-def]
    providers = [
        _Provider("sealed-1", (0.0,) * 8),
        _Provider("sealed-2", (0.0,) * 8),
    ]
    tree = EvidenceTree.create(
        tmp_path / "runs",
        providers=providers,
        run_id="serving-claim-replication",
        procedure=ELOND(0.5),
    )
    facade = ServingEvidenceTreeFacade(tree)

    registered = facade.register_serving_claim(
        _interaction_raw(), ["experiment-0001"]
    )
    assert registered["ok"]
    assert registered["state"] == "active"
    assert registered["claim_index"] == 1
    assert "resource_id" not in registered
    assert "verification_id" not in registered
    assert registered["evidence_experiment_ids"] == ["experiment-0001"]
    frozen = tree.verification_claim(tree.claims()[0].verification_ids[0])
    assert frozen.to_dict()["metadata"]["evidence_experiment_ids"] == [
        "experiment-0001"
    ]
    assert frozen.scientific_digest() == compile_serving_claim(
        serving_claim_from_dict(_interaction_raw())
    ).scientific_digest()

    first = facade.advance_claim(registered["claim_id"])
    assert first["ok"]
    assert first["state"] == "inconclusive"
    assert first["observations"] == 8

    replication = facade.register_serving_claim(
        _interaction_raw(), ["experiment-0002"]
    )
    assert replication["ok"]
    assert replication["claim_id"] == registered["claim_id"]
    assert replication["claim_index"] == 1
    assert replication["replication_count"] == 1
    assert replication["evidence_experiment_ids"] == [
        "experiment-0001",
        "experiment-0002",
    ]
    final = facade.advance_claim(registered["claim_id"])
    assert final["ok"]
    assert final["observations"] == 16
    assert final["replication_count"] == 1

    listed = facade.list_claims()
    assert listed["registered_claims"] == 1
    assert listed["remaining_claim_slots"] == 3
    assert all("resource_id" not in item for item in listed["claims"])


def test_facade_enforces_distinct_claim_cap_but_not_exact_replication(tmp_path) -> None:  # type: ignore[no-untyped-def]
    providers = [
        _Provider("sealed-1", (0.0,)),
        _Provider("sealed-2", (0.0,)),
    ]
    tree = EvidenceTree.create(
        tmp_path / "runs",
        providers=providers,
        run_id="serving-claim-cap",
        procedure=ELOND(0.2),
    )
    facade = ServingEvidenceTreeFacade(tree, max_claims=1)
    first = facade.register_serving_claim(_interaction_raw(), ["experiment-0001"])
    assert first["ok"]
    assert facade.advance_claim(first["claim_id"])["ok"]

    changed = {
        **_interaction_raw(),
        "candidate_policy_id": "cache_on_batch_aggressive",
        "baseline_policy_id": "cache_off_batch_aggressive",
    }
    denied = facade.register_serving_claim(changed, ["experiment-0002"])
    assert not denied["ok"]
    assert "cap exhausted" in denied["error"]["message"]

    replicated = facade.register_serving_claim(
        _interaction_raw(), ["experiment-0002"]
    )
    assert replicated["ok"]
    assert replicated["replication_count"] == 1


def test_templates_and_finish_expose_only_aggregate_state(tmp_path) -> None:  # type: ignore[no-untyped-def]
    provider = _Provider("sealed-rule", (0.0,))
    tree = EvidenceTree.create(
        tmp_path / "runs", providers=[provider], run_id="serving-finish"
    )
    facade = ServingEvidenceTreeFacade(tree)
    templates = facade.list_serving_claim_templates()
    assert templates["schema_version"] == CLAIM_SCHEMA_VERSION
    assert len(templates["templates"]["conditional_policy_rule"]["contexts"]) == 8
    assert templates["templates"]["conditional_policy_rule"]["baseline_policy_id"] == (
        BASELINE_POLICY.value
    )

    registered = facade.register_serving_claim(
        _rule_raw(BASELINE_POLICY), ["experiment-0001"]
    )
    assert registered["ok"]
    assert facade.advance_claim(registered["claim_id"])["ok"]
    finished = facade.finish_run({"scientist": "done"})
    assert finished == {
        "ok": True,
        "finished": True,
        "registered_claims": 1,
        "supported_claims": 0,
    }


def test_public_rule_entry_round_trip() -> None:
    entry = PolicyRuleEntry(canonical_factor_grid()[0], BASELINE_POLICY)
    assert PolicyRuleEntry.from_dict(entry.to_dict()) == entry


@pytest.mark.parametrize(
    "experiment_ids, message",
    [
        ([], "must not be empty"),
        (["pilot-0001"], "must match experiment-"),
        (["experiment-0001", "experiment-0001"], "must be unique"),
    ],
)
def test_registration_requires_strict_evidence_experiment_ids(
    tmp_path, experiment_ids, message  # type: ignore[no-untyped-def]
) -> None:
    tree = EvidenceTree.create(
        tmp_path / "runs",
        providers=[_Provider("sealed-1", (0.0,))],
        run_id="strict-evidence-ids",
    )
    facade = ServingEvidenceTreeFacade(tree)
    result = facade.register_serving_claim(_interaction_raw(), experiment_ids)
    assert not result["ok"]
    assert message in result["error"]["message"]


def test_evidence_binding_does_not_change_scientific_claim_identity(tmp_path) -> None:  # type: ignore[no-untyped-def]
    providers = [
        _Provider("sealed-1", (0.0,)),
        _Provider("sealed-2", (0.0,)),
    ]
    tree = EvidenceTree.create(
        tmp_path / "runs",
        providers=providers,
        run_id="evidence-binding-identity",
    )
    facade = ServingEvidenceTreeFacade(tree)
    first = facade.register_serving_claim(_interaction_raw(), ["experiment-a"])
    assert first["ok"]
    assert facade.advance_claim(first["claim_id"])["ok"]
    second = facade.register_serving_claim(_interaction_raw(), ["experiment-b"])
    assert second["ok"]
    assert second["claim_id"] == first["claim_id"]
    assert second["claim_index"] == first["claim_index"]
    assert second["replication_count"] == 1
