"""EvidenceTree integration for the official CausalGame Stage-2 resource."""

from benchmarks.causalgame.adapter import (
    CausalGameEvaluation,
    CausalGameInvestigatorSurface,
    CausalGameStage2Provider,
    CausalGameSubmissionFreezer,
    FrozenCausalGameSubmission,
    PinnedActionSpaceBackend,
    make_survival_claim,
    verify_causalgame_sidecar,
)

__all__ = [
    "CausalGameEvaluation",
    "CausalGameInvestigatorSurface",
    "CausalGameStage2Provider",
    "CausalGameSubmissionFreezer",
    "FrozenCausalGameSubmission",
    "PinnedActionSpaceBackend",
    "make_survival_claim",
    "verify_causalgame_sidecar",
]
