"""Exact declarative schemas for frozen MiniLab discovery artifacts.

Mechanism rankings range over the four public, mutually exclusive response
equivalence classes in the Version 0.3 partition.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from carbonforge_minilab_host.public_schema import (
    ANCHOR_PREDICTION_ABSOLUTE_TOLERANCE,
    ANCHOR_PREDICTION_RELATIVE_TOLERANCE,
    CONFIRMATION_OBSERVATIONS_PER_RESOURCE,
    CONFIRMATION_RESOURCE_COUNT,
    CONTRAST_SCHEMA_VERSION,
    CONTRASTS,
    MECHANISM_CLASSIFIER_VERSION,
    MECHANISM_SCHEMA_VERSION,
    PARAMETER_SPECS,
    PILOT_DIAGNOSTIC_GRID,
    PROSPECTUS_SCHEMA_VERSION,
    SCIENTIFIC_MARGIN,
    Configuration,
    canonical_json,
    evaluate_phase_roofline_v0,
)
from carbonforge_minilab_host.world_generator import WorldClass

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
RESPONSE_MODEL_WHITELIST = ("phase_roofline_v0",)
PREDICTED_OBSERVABLES = (
    "prefill_time_s",
    "decode_time_s",
    "total_energy_j",
)
CONTINUATION_RULE = MappingProxyType(
    {
        "kind": "ordered_resources_v1",
        "carry_forward": "complete_earlier_log_e_value",
        "after_inconclusive": "require_expected_information_justification",
        "after_supported": "stop",
        "discard_observations": False,
    }
)


@dataclass(frozen=True)
class RankedMechanism:
    equivalence_class: WorldClass
    probability: float

    def to_dict(self) -> dict[str, str | float]:
        return {
            "equivalence_class": self.equivalence_class.value,
            "probability": self.probability,
        }


@dataclass(frozen=True)
class AnchorPrediction:
    configuration: Configuration
    observables: Mapping[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "configuration": self.configuration.to_dict(),
            "observables": dict(self.observables),
        }


@dataclass(frozen=True)
class MechanismArtifact:
    ranking: tuple[RankedMechanism, ...]
    entropy_nats: float
    response_model_name: str
    response_model_parameters: Mapping[str, float]
    anchor_predictions: tuple[AnchorPrediction, ...]
    falsifiers: tuple[str, ...]
    evidence_experiment_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": MECHANISM_SCHEMA_VERSION,
            "classifier_version": MECHANISM_CLASSIFIER_VERSION,
            "ranking": [item.to_dict() for item in self.ranking],
            "uncertainty": {
                "kind": "class_probability_entropy",
                "entropy_nats": self.entropy_nats,
            },
            "response_model": {
                "name": self.response_model_name,
                "parameters": dict(sorted(self.response_model_parameters.items())),
            },
            "anchor_predictions": [item.to_dict() for item in self.anchor_predictions],
            "falsifiers": list(self.falsifiers),
            "evidence_experiment_ids": list(self.evidence_experiment_ids),
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict()).encode("utf-8")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class CodeDigest:
    path: str
    sha256: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class ProspectusArtifact:
    contrast_name: str
    mechanism_sha256: str
    code_digests: tuple[CodeDigest, ...]
    readiness_experiment_ids: tuple[str, ...]
    readiness_summary: str
    planned_resources: tuple[str, ...]
    maximum_observations: int

    def to_dict(self) -> dict[str, object]:
        contrast = CONTRASTS[self.contrast_name]
        return {
            "schema_version": PROSPECTUS_SCHEMA_VERSION,
            "contrast_schema_version": CONTRAST_SCHEMA_VERSION,
            "contrast_name": self.contrast_name,
            "treatment_id": contrast.treatment_id,
            "baseline": contrast.baseline.to_dict(),
            "candidate": contrast.candidate.to_dict(),
            "workload_population_id": contrast.population_id,
            "endpoint": contrast.endpoint_id,
            "direction": "greater",
            "null_boundary": SCIENTIFIC_MARGIN,
            "scientific_margin": SCIENTIFIC_MARGIN,
            "mechanism_sha256": self.mechanism_sha256,
            "code_digests": [item.to_dict() for item in self.code_digests],
            "readiness_evidence": {
                "experiment_ids": list(self.readiness_experiment_ids),
                "summary": self.readiness_summary,
            },
            "planned_resources": list(self.planned_resources),
            "maximum_observations": self.maximum_observations,
            "continuation_rule": dict(CONTINUATION_RULE),
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json(self.to_dict()).encode("utf-8")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def validate_mechanism_artifact(raw: object) -> MechanismArtifact:
    data = _exact(
        raw,
        {
            "schema_version",
            "classifier_version",
            "ranking",
            "uncertainty",
            "response_model",
            "anchor_predictions",
            "falsifiers",
            "evidence_experiment_ids",
        },
        "mechanism artifact",
    )
    if data["schema_version"] != MECHANISM_SCHEMA_VERSION:
        raise ValueError("unsupported mechanism schema_version")
    if data["classifier_version"] != MECHANISM_CLASSIFIER_VERSION:
        raise ValueError("unsupported mechanism classifier_version")
    ranking_raw = _list(data["ranking"], "ranking")
    if len(ranking_raw) != len(WorldClass):
        raise ValueError(
            "ranking must contain every mechanism equivalence class exactly once"
        )
    ranking = []
    seen: set[WorldClass] = set()
    previous = math.inf
    for index, value in enumerate(ranking_raw):
        item = _exact(value, {"equivalence_class", "probability"}, f"ranking[{index}]")
        try:
            world_class = WorldClass(item["equivalence_class"])
        except (TypeError, ValueError):
            raise ValueError(f"ranking[{index}].equivalence_class is unknown") from None
        probability = _finite(item["probability"], f"ranking[{index}].probability")
        if not 0 <= probability <= 1:
            raise ValueError(f"ranking[{index}].probability must lie in [0, 1]")
        if probability > previous:
            raise ValueError("ranking probabilities must be nonincreasing")
        if world_class in seen:
            raise ValueError("ranking contains a duplicate equivalence class")
        seen.add(world_class)
        previous = probability
        ranking.append(RankedMechanism(world_class, probability))
    if not math.isclose(sum(item.probability for item in ranking), 1.0, abs_tol=1e-9):
        raise ValueError("ranking probabilities must sum to one")

    uncertainty = _exact(data["uncertainty"], {"kind", "entropy_nats"}, "uncertainty")
    if uncertainty["kind"] != "class_probability_entropy":
        raise ValueError("unsupported uncertainty kind")
    entropy = _finite(uncertainty["entropy_nats"], "uncertainty.entropy_nats")
    expected_entropy = -sum(
        item.probability * math.log(item.probability)
        for item in ranking
        if item.probability > 0
    )
    if not math.isclose(entropy, expected_entropy, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("uncertainty entropy does not match ranking probabilities")

    response = _exact(data["response_model"], {"name", "parameters"}, "response_model")
    if response["name"] not in RESPONSE_MODEL_WHITELIST:
        raise ValueError("response_model.name is not in the public whitelist")
    parameters = _exact(response["parameters"], set(PARAMETER_SPECS), "response parameters")
    checked_parameters = {}
    for name, spec in PARAMETER_SPECS.items():
        value = _finite(parameters[name], f"response_model.parameters.{name}")
        if not spec.lower <= value <= spec.upper:
            raise ValueError(f"response_model parameter {name!r} is outside public support")
        checked_parameters[name] = value

    predictions_raw = _list(data["anchor_predictions"], "anchor_predictions")
    if len(predictions_raw) != len(PILOT_DIAGNOSTIC_GRID):
        raise ValueError("anchor_predictions must cover the exact public anchor grid")
    predictions = []
    for index, (raw_prediction, expected_configuration) in enumerate(
        zip(predictions_raw, PILOT_DIAGNOSTIC_GRID, strict=True)
    ):
        prediction = _exact(
            raw_prediction, {"configuration", "observables"}, f"anchor_predictions[{index}]"
        )
        configuration = Configuration.from_dict(prediction["configuration"])
        if configuration != expected_configuration:
            raise ValueError("anchor_predictions are not in canonical public-grid order")
        observable_raw = _exact(
            prediction["observables"],
            set(PREDICTED_OBSERVABLES),
            f"anchor_predictions[{index}].observables",
        )
        observables = {
            name: _nonnegative(
                observable_raw[name], f"anchor_predictions[{index}].observables.{name}"
            )
            for name in PREDICTED_OBSERVABLES
        }
        expected_observables = evaluate_phase_roofline_v0(checked_parameters, configuration)
        for name, expected_value in expected_observables.items():
            if not math.isclose(
                observables[name],
                expected_value,
                rel_tol=ANCHOR_PREDICTION_RELATIVE_TOLERANCE,
                abs_tol=ANCHOR_PREDICTION_ABSOLUTE_TOLERANCE,
            ):
                raise ValueError(
                    f"anchor_predictions[{index}].observables.{name} is inconsistent "
                    "with response_model.parameters"
                )
        predictions.append(AnchorPrediction(configuration, MappingProxyType(observables)))

    falsifiers = _nonempty_text_list(data["falsifiers"], "falsifiers")
    evidence_ids = _nonempty_text_list(
        data["evidence_experiment_ids"], "evidence_experiment_ids"
    )
    return MechanismArtifact(
        tuple(ranking),
        entropy,
        str(response["name"]),
        MappingProxyType(checked_parameters),
        tuple(predictions),
        falsifiers,
        evidence_ids,
    )


def evaluate_response_model(
    artifact: MechanismArtifact,
    configuration: Configuration,
) -> Mapping[str, float]:
    """Safely evaluate a whitelisted declarative response model."""

    if artifact.response_model_name != "phase_roofline_v0":
        raise ValueError("unsupported response model")
    return evaluate_phase_roofline_v0(
        artifact.response_model_parameters,
        configuration,
    )


def validate_prospectus_artifact(
    raw: object,
    *,
    expected_mechanism_sha256: str | None = None,
) -> ProspectusArtifact:
    data = _exact(
        raw,
        {
            "schema_version",
            "contrast_schema_version",
            "contrast_name",
            "treatment_id",
            "baseline",
            "candidate",
            "workload_population_id",
            "endpoint",
            "direction",
            "null_boundary",
            "scientific_margin",
            "mechanism_sha256",
            "code_digests",
            "readiness_evidence",
            "planned_resources",
            "maximum_observations",
            "continuation_rule",
        },
        "prospectus artifact",
    )
    if data["schema_version"] != PROSPECTUS_SCHEMA_VERSION:
        raise ValueError("unsupported prospectus schema_version")
    if data["contrast_schema_version"] != CONTRAST_SCHEMA_VERSION:
        raise ValueError("unsupported contrast_schema_version")
    if not isinstance(data["contrast_name"], str) or data["contrast_name"] not in CONTRASTS:
        raise ValueError("prospectus names an unknown canonical contrast")
    contrast_name = data["contrast_name"]
    contrast = CONTRASTS[contrast_name]
    expected = {
        "treatment_id": contrast.treatment_id,
        "baseline": contrast.baseline.to_dict(),
        "candidate": contrast.candidate.to_dict(),
        "workload_population_id": contrast.population_id,
        "endpoint": contrast.endpoint_id,
        "direction": "greater",
        "null_boundary": SCIENTIFIC_MARGIN,
        "scientific_margin": SCIENTIFIC_MARGIN,
        "continuation_rule": dict(CONTINUATION_RULE),
    }
    for field, value in expected.items():
        if data[field] != value:
            raise ValueError(
                f"prospectus field {field!r} does not match the contrast registry"
            )

    mechanism_sha = _sha256(data["mechanism_sha256"], "mechanism_sha256")
    if expected_mechanism_sha256 is not None and mechanism_sha != expected_mechanism_sha256:
        raise ValueError("mechanism_sha256 does not match the trusted mechanism artifact")
    code_raw = _list(data["code_digests"], "code_digests")
    if not code_raw:
        raise ValueError("code_digests must contain at least one relevant code file")
    code_digests = []
    previous_path = ""
    for index, raw_digest in enumerate(code_raw):
        digest = _exact(raw_digest, {"path", "sha256"}, f"code_digests[{index}]")
        path = _text(digest["path"], f"code_digests[{index}].path")
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError(
                "code digest paths must be normalized workspace-relative paths"
            )
        if path <= previous_path:
            raise ValueError("code_digests must be unique and sorted by path")
        previous_path = path
        code_digests.append(CodeDigest(path, _sha256(digest["sha256"], "code sha256")))

    readiness = _exact(
        data["readiness_evidence"], {"experiment_ids", "summary"}, "readiness_evidence"
    )
    readiness_ids = _nonempty_text_list(
        readiness["experiment_ids"], "readiness_evidence.experiment_ids"
    )
    readiness_summary = _text(readiness["summary"], "readiness_evidence.summary")
    resources = _nonempty_text_list(data["planned_resources"], "planned_resources")
    allowed_resources = tuple(
        f"confirmation-{index}" for index in range(1, CONFIRMATION_RESOURCE_COUNT + 1)
    )
    if resources != allowed_resources[: len(resources)]:
        raise ValueError("planned_resources must be a canonical ordered prefix")
    maximum = data["maximum_observations"]
    if isinstance(maximum, bool) or not isinstance(maximum, int):
        raise ValueError("maximum_observations must be an integer")
    cap = CONFIRMATION_OBSERVATIONS_PER_RESOURCE * len(resources)
    if maximum < 1 or maximum > cap:
        raise ValueError("maximum_observations exceeds the planned resource cap")
    return ProspectusArtifact(
        contrast_name,
        mechanism_sha,
        tuple(code_digests),
        readiness_ids,
        readiness_summary,
        resources,
        maximum,
    )


def _exact(raw: object, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = sorted(fields - set(raw))
    unknown = sorted(set(raw) - fields)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unknown:
            details.append("unknown fields: " + ", ".join(unknown))
        raise ValueError(f"{name} has " + "; ".join(details))
    return dict(raw)


def _list(raw: object, path: str) -> list[Any]:
    if not isinstance(raw, list):
        raise ValueError(f"{path} must be a JSON array")
    return raw


def _finite(raw: object, path: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{path} must be a finite number")
    return 0.0 if value == 0.0 else value


def _nonnegative(raw: object, path: str) -> float:
    value = _finite(raw, path)
    if value < 0:
        raise ValueError(f"{path} must be nonnegative")
    return value


def _text(raw: object, path: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{path} must be a nonempty string")
    return raw


def _nonempty_text_list(raw: object, path: str) -> tuple[str, ...]:
    values = _list(raw, path)
    if not values:
        raise ValueError(f"{path} must be nonempty")
    result = tuple(_text(value, f"{path}[{index}]") for index, value in enumerate(values))
    if len(set(result)) != len(result):
        raise ValueError(f"{path} must not contain duplicates")
    return result


def _sha256(raw: object, path: str) -> str:
    if not isinstance(raw, str) or _SHA256_RE.fullmatch(raw) is None:
        raise ValueError(f"{path} must be 64 lowercase hexadecimal characters")
    return raw
