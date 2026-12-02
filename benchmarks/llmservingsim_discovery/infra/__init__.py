"""Mila and LLMServingSim infrastructure for the discovery benchmark.

This package deliberately uses only the Python standard library.  It is copied
to compute nodes and can therefore validate and publish simulator artifacts
without installing EvidenceTree or the agent-facing benchmark package.
"""

from .pins import load_campaign, load_pins

__all__ = ["load_campaign", "load_pins"]
