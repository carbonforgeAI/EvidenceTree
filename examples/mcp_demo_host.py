"""Trusted-host factory for manually exercising the MCP server.

This is an attested local demo, not a security boundary: the held-out values are
in the source tree. Production factories should connect providers whose data and
credentials are unavailable to the investigator process.
"""

from evidence_tree.demo_host import build_host

__all__ = ["build_host"]
