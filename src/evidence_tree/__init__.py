"""EvidenceTree: prospective verification for adaptive investigators."""

from evidence_tree.ir import Claim, EquivalenceHypothesis, OneSidedHypothesis
from evidence_tree.models import VerificationState
from evidence_tree.procedures import ELOND, AlphaSpendingFWER
from evidence_tree.service import (
    ClaimStatus,
    EvidenceTree,
    VerificationRequestResult,
    VerificationStatus,
)

__all__ = [
    "AlphaSpendingFWER",
    "Claim",
    "ClaimStatus",
    "ELOND",
    "EquivalenceHypothesis",
    "EvidenceTree",
    "OneSidedHypothesis",
    "VerificationRequestResult",
    "VerificationState",
    "VerificationStatus",
]

__version__ = "0.5.0"
