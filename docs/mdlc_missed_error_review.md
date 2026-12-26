# MDLC missed-error review — profit unit error (Issue 10)

## 1. What was missed

`src/arpeely/price.py::replay_profit` multiplied per-row gross revenue and bid cost by 1,000, then also scaled the summed mean by 1,000. With `bid`/`feedback_bid` in CPM USD (per 1,000 impressions), `p_click` as probability per won impression and `R` as USD per click, the correct per-1,000-row net surplus is `mean(won × (p_click × R − bid/1000)) × 1000`. The coded version was 1,000× too large. The error propagated into dev results, protected Stage 11 profit output, the notebook, reports and HTML. Predictions, policies, thresholds and CTR/price metrics were unaffected.

## 2. Why verification missed it

1. **Consistency checks were not semantic checks.** Stage reviews verified code → output → report agreement and leakage/artifact integrity. A consistent wrong unit in producer and consumer passes those checks.
2. **No dimensional analysis in the reviewer kit.** The prose formula (`1000 × p × R − bid` in CPM units) and the code shape (`1000 * gross`, `1000 * cost`, then `/n * 1000`) were both accepted without tracking units per variable and per aggregation step.
3. **No theoretical-bound or known-answer fixture.** Values such as 46,059 per 1,000 requests were economically implausible for a ~$3 CPM threshold (spend ~$3 per 1,000 requests, not ~$2,600), yet no bound test (net ≥ −spend, one guaranteed win at $2 CPM costs exactly $2 per 1,000) existed.
4. **Business metric treated as presentation.** Profit replay sat outside the core Q1/Q2/Q3/Q4 acceptance gates; reviewers audited model quality and protected exposure but treated the profit table as descriptive.
5. **Assumption/sensitivity wasn't requested.** No break-even click value or ROI sanity check was computed, so the high ROI (12–56×) did not trigger a unit review.
6. **Independent review shared context.** Reviewers were given prior summaries and result tables; fewer derived the formula from raw columns and units.

## 3. Fixes applied in this remediation

- Corrected `replay_profit`; added dimensional/known-answer/bounds tests in `tests/test_data_pipeline.py` (spend, gross, net identity, ROI, bounds, one-win oracle, multi-row oracle).
- Added `scripts/correct_protected_profit.py` to derive protected corrected aggregates deterministically from the hash-pinned original (scaling gross/spend by 1/1000, recomputing net) without loading protected rows or changing predictions/policies. Original protected file remains untouched and hash-pinned.
- Added break-even/revenue sensitivity (`breakeven_revenue_per_click`) and business-value audit (`scripts/business_value_audit.py`) showing calibration-driven expected-click bias and why F1 thresholds are not economic thresholds.
- Added `scripts/verify_business_semantics.py` as a reusable gate: recomputes profit from first principles on synthetic and saved data, checks units, identities, ROI, break-even, bound conditions and protected correction consistency. Submission-audit update: hardcoded row counts, revenue scenario and scale bounds were replaced by identities derived from artifact columns; CLI options parameterize `--results-dir`, `--output`, `--revenue-scenario`, `--max-breakeven`, repeatable `--audit-file`, `--summary-profit-key` and optional `--max-summary-net-per-1000`; check parameters are recorded in `results/business_semantics_check.json`. Residual project-specific assumptions remain (artifact filenames/schema and CPM/per-click unit convention), documented as configurable rather than universal.
- Added independent issue re-review and this root-cause/plugin-improvement record.

## 4. Reusable AIE-MDLC plugin improvements

1. **Stage-gate business semantic verifier hook.** For any stage with money, rates, counts or units, run `verify_business_semantics` before gate completion: dimensional labels, known-answer synthetic oracle, scale bounds (e.g., per-1,000 vs per-row), monotonicity, identity equations, break-even sanity, negative/zero edge cases.
2. **Require unit annotations in artifacts.** Each formula must state units for inputs, intermediate terms and outputs; reviewers must re-derive one numeric example from raw columns.
3. **Add an economic plausibility section to reviewer prompts.** Ask explicitly: is ROI consistent with spend/bid scale? What is break-even click value? Does a 10% scenario change produce expected direction? Are assumed revenue and observed cost separated?
4. **Protected-result correction protocol.** Pin original hashes; allow deterministic recomputation of aggregates from saved outputs into new artifacts when predictions are untouched; record source/corrected hashes and scaling metadata.
5. **Reviewer independence safeguards.** Provide raw schema and formulas, not just prior summaries; require at least one reviewer to recompute headline numbers from source code/output; separate scientific, statistical, economic and implementation review scopes.
6. **Gate rubric additions.** Stage 5/9/10/11 checklists add business-metric unit tests, sensitivity bounds and "scenario vs measured" labeling checks. Failed checks block the gate rather than becoming notes.
7. **Artifact dependency invalidation.** When a corrected aggregate is registered, require all downstream reports/notebook/HTML to reconcile against the new artifact (the existing `check_summary_reconciliation.py` now covers corrected profit and new audit tables).
8. **Ledger discipline.** Record hypotheses/reviews/decisions for remediation cycles; add a post-hoc "missed-error audit" artifact after any correction.

## 5. Evidence

- `scripts/verify_business_semantics.py` output; `results/business_semantics_check.json`
- `tests/test_data_pipeline.py` profit bounds tests
- `results/protected_profit_correction.json`; `results/protected_profit_simulation_corrected.csv`
- `results/protected_artifact_hashes.json` (originals unchanged)
- `results/business_value_audit.json`, `results/policy_replay_diagnostics.json`
- Independent review records in `.mdlc/mdlc.sqlite3` (implementation/compliance review ID 34 PASS; scientific/statistical/economic review ID 35 PASS) and `MDLC_ASSESSMENT.md`
