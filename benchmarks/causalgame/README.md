# CausalGame integration

This directory holds the EvidenceTree adapter for the official CausalGame Stage-2
resource, the complete 18-pair campaign (`official_campaign*.py`), and the bundle
verifier and freeze script for the record in `paper/data/causalgame/complete-18pair-v1/`.

Upstream source: [CausalGame](https://github.com/viewsetting/CausalGame)
([paper](https://arxiv.org/abs/2607.04293)), pinned at commit
`34223510a0e7466ad399ff19714425f8708b7fbe`. File and method hashes are in
[`upstream_manifest.json`](upstream_manifest.json). The pinned repository is released
under the MIT License (copyright 2026, The CausalGame Team); its `LICENSE` file has
SHA-256 `8cf2504648eb42a028a547d8a144c47ccda8883f9beb1c0c25b01af8dbb170b2`. No upstream
code is vendored here; the adapter runs against a separate checkout and fails closed on a
commit, scenario, action-space, or submit-method mismatch.
