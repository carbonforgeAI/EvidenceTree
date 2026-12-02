# UCI Concrete discovery and confirmation summary

## Discovery-only analysis

- Discovery rows: 721; no missing or non-finite feature/target values.
- Screen: 12 whitelisted feature-map/ridge specifications with nested out-of-fold model selection.
- Robustness check: 20 repeated 10-fold splits. The leading `quadratic_v1:ridge=1` specification had mean paired MAE improvement 8.285 MPa (range 8.235–8.331 MPa across splits); every repeat's lower 90% estimate exceeded 3 MPa.
- Frozen `engineered-v1` nested-OOF candidate MAE: 4.914 MPa; baseline MAE: 13.145 MPa; improvement: 8.231 MPa; lower 90% estimate: 7.646 MPa.
- Exact two-resource readiness simulation: 0.843 probability of support (threshold 0.80), so the >3 MPa mean-improvement claim was eligible.

These are exploratory metrics and are not confirmatory support.

## Held-out EvidenceTree result

Claim: `engineered-v1` improves clipped absolute error over the training-mean baseline by more than 3 MPa on average in the deterministic confirmation bank.

- Allocated alpha: 0.0607927102; log-e support threshold: 2.8002854.
- `heldout-v1`: inconclusive after all 78 rows; log e-value 1.6697119.
- `heldout-v2`: support crossed after 44 rows; shard log e-value 1.1441282.
- Cumulative claim log e-value at crossing: 2.8138400; cumulative e-value approximately 16.67.
- Ledger replay after every mutation was verified; final replay reported 127 events, 122 observations, one supported claim, and an unfinished run.

## Resource decision

A distinct stronger >5 MPa claim (`engineered-v2`) was screened after support. Its discovery lower 90% estimate cleared 5 MPa, but its exact claim-2 two-resource support simulation was only 0.003, below the 0.80 readiness threshold. It is ineligible and was not submitted for confirmation. `heldout-v3` and `heldout-v4` remain unused. The run was not finished.
