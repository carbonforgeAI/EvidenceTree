# Completed-v2 experiment source snapshots

These non-importable `.py.txt` files preserve the three CausalGame sources owned by the
completed live-pair experiment. Their byte counts and SHA-256 digests exactly match the
campaign's `CODE-ENVIRONMENT-MANIFEST.json`; see [`manifest.json`](manifest.json).

The adapter was recovered from the recorded 0.5.0 source distribution, the Stage-1 MCP
still matched the campaign digest, and the live runner was reconstructed by reversing only
the subsequent commitment-label hardening patch. The reconstructed runner was 66,557 bytes
and matched `956d6bdc6d64f6e121fa48b09b9c9716c3e7dce4958df1fd20361c4788b84a17`
before it was archived. The active sources may evolve; these snapshots must not.

This directory intentionally does not duplicate the full EvidenceTree dependency closure.
It preserves source bytes needed to recover the experiment-specific execution path without
changing the historical `/private/tmp` campaign or its detached manifest.
