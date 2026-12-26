# Arpeely RTB Assignment — Summary

**Project:** independent ML research on the Arpeely Senior Data Scientist home assignment (`data/data_assignment_v2.csv`, 249,232 rows × 27 cols, one UTC day 2021-02-01).
**Process:** AIE-MDLC Stages 1–11, then post-Stage-11 remediation for 10 issues (`docs/remediation_issue_log.md`). Protected 20% unseen-domain holdout sealed until Stage 11 human approval; original artifacts hash-pinned and unchanged. New work uses development data only.

**Headline:** On this one-day sample, CTR is mainly a Shopping-interest signal with unverified provenance, while Q4 is an inventory-support problem: empirical quantiles hit the coverage target on supported inventory and collapse to the global threshold on unseen domains. Profit replay is a corrected scenario model, not a production forecast.

## Deliverables

| Deliverable | Path |
|---|---|
| Technical report (Q1–Q4 + bonus + remediation) | `REPORT.md`, `REPORT.html` |
| Executable notebook (standalone embedded snapshot + dev computations + protected summary; 23 tables, 4 figures) | [`Arpeely_Home_Assignment.ipynb`](Arpeely_Home_Assignment.ipynb) |
| Issue-by-issue remediation findings/verdict | `docs/remediation_issue_log.md` |
| Bonus ecosystem design | `docs/bonus_ecosystem.md` |
| MDLC missed-error review + plugin improvements | `docs/mdlc_missed_error_review.md` |
| Reproducible code | `src/arpeely/`, `scripts/` |
| Single-source summary JSON | `results/assignment_summary.json` |
| Tests + business-semantics gate | `tests/test_data_pipeline.py`, `scripts/verify_business_semantics.py`, `results/pytest_output.txt` |
| Frozen finalists + metadata/hashes | `models/final_*`, `models/finalists_meta.json`, `results/finalists_hash_verification.txt` |
| MDLC assessment | `MDLC_ASSESSMENT.md` |

## Data and evaluation design

- Raw SHA-256 `7a435eaebbc957385e0bc2b9f0198f7215cfb3c837098bb313b5ea05e408c43c`; 8,636 domains (incl. missing sentinel).
- Deterministic 20% unseen-domain protected test (1,727 domains, 52,976 rows, seed 42); remaining domains chronological 70/15/15: `dev_train` 137,379 / `dev_val` 29,438 / `dev_temporal` 29,439.
- Dev funnel: 196,256 requests → 98,836 bidded → 36,928 wins → 3,360 clicks (9.10% CTR). Shopping 5,675 wins/3,017 clicks (53.16%) vs Non-Shopping 31,253/343 (1.10%); 89.79% of clicks from 16.30% of requests.
- CTR label only on served wins; win-price target `feedback_bid` proxy on FIRST_PRICE participated rows (dev n=91,356; 99.75% threshold agreement; censored/selected). Second-price reported separately.

## Key findings and fixes

1. **Profit replay 1000× bug fixed (verified):** `replay_profit` had multiplied per-row gross/cost by 1,000 then scales by `/n × 1000`; inputs are CPM. Correct per-row surplus `win × (p_click × R − bid/1000)` USD. Corrected dev R=$1/1,000 rows from preserved predictions (`scripts/correct_dev_profit.py`; original aggregate kept in `results/legacy/profit_simulation_original_units.csv`): global q80 $42.47, hierarchy $42.00, LightGBM $40.51, fixed 1.0 $21.55, fixed 2.0 $33.73, value-aware grid $46.94. Corrected protected R=$1 from frozen aggregates: global/hier $46.06 (ROI 18.69×), LightGBM $42.65, fixed 1.0 $22.43, fixed 2.0 $36.69. Original `results/protected_profit_simulation.csv` untouched; corrected artifact `results/protected_profit_simulation_corrected.csv`. Break-even click value $0.0117–$0.0819 → scenario-sensitive, not measured profit.
2. **Shopping (verified/exploratory; provenance unresolved):** temporal CTR 55.61% vs 1.03%; higher 24/24 hours; inside 535 mixed domains 53.18% vs 1.11% — suspicious for leakage/outcome-correlated generation. Ablation models: shopping_only AP 0.5126 (within-Shopping AP 0.5561 equals 0.5561 prevalence, zero lift), +history 0.5579, +inventory 0.6605, both 0.6675, combined 0.7046; no-Shopping (also drops interest_count) 0.4084. Segment calibration cuts dev Shopping ECE 0.062→0.020 but did not transfer post-hoc (protected 0.071).
3. **Feature selection (verified/exploratory):** `interest_count = sum(cat_*)`; dropping only `cat_shopping` leaves AP 0.7086 because LR reconstructs it linearly; dropping both drops to 0.4084. Inventory/device/timing groups matter; cookie/history/other-interest single drops near-neutral; smoothing prior and explicit interactions no material gain; top-10 coefficient share 92.5%; early/late coefficient corr 0.953; unseen categories postal_code 21.0%, ad_slot 12.2%, url 10.4%.
4. **Evaluation (verified/exploratory):** warm val AP 0.6635, temporal 0.7046, cold unseen-domain 0.6556 (0.554–0.758); dev_temporal reused (selection optimism). Refit raw temporal ECE 0.0050; stale isotonic after refit worsens ECE to 0.0108.
5. **Business objective (verified/exploratory):** raw expected clicks ~7–14% low (LR 551.8 vs 596 observed, ECE 0.0092; calibrated 625.2, ECE 0.0063). Break-even click probability `bid/(1000R)` is far below F1 thresholds; optimize expected surplus/calibration, not F1 alone. Acquisition cost/real revenue absent.
6. **Pricing (verified; cold-start unresolved):** hierarchical q80 temporal coverage 0.8001/pinball 1.594; support bins show domain unseen coverage 0.439, 1–4 0.568, 5–19 0.658; per-slot spread wide. Empirical quantiles monotone; the multi-q LightGBM audit refit violates monotonicity on 4.5–9.5% of rows and both LightGBM fits undercover. Dev shrunk hierarchy 0.8008/pinball 1.456; cold-start 5-seed range 0.735–0.856. Protected frozen 0.7659 (global/hier), 0.7398 (LightGBM).
7. **Policy replay (exploratory):** only 50.08% of temporal requests (14,744) are first-price participated threshold rows; historical wins 5,110; model expected clicks/observed on historical wins 0.9925. Counterfactual assumptions untestable without propensities; no causal/profitability claim. Proposed propensity-logged shadow/randomized online tests.
8. **Production benchmark (local, no deployment):** LR CTR ~32.7k rows/s (0.85 MB), CatBoost ~20.2k rows/s (13.8 MB), VW CLI adapter ~2.65k rows/s (0.47 MB), LightGBM price ~15.6k rows/s (4.75 MB), hierarchical price ~109.5k rows/s (0.073 MB).
9. **Bonus ecosystem:** expanded design in `docs/bonus_ecosystem.md` (arbiter, pacing/budgets, exploration/OPE/propensities, logging, monitoring, rollback, failure modes). Design only.
10. **MDLC missed-error review:** verification checked consistency/integrity not units/economic bounds; added reusable `verify_business_semantics.py`, dimensional/bounds tests, protected correction protocol, plugin gate recommendations (`docs/mdlc_missed_error_review.md`).

## Models and held-out status

- **Models (dev):** LR α30 temporal AP 0.7043; CatBoost 0.7155; VW 0.7012; blend 0.7247. Frozen finalists temporal AP 0.7143/0.7277/0.7117/0.7346. Dev segment-calibrated challenger AP 0.7247, ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268, F1 0.615; paired blend−LR AP +0.0205 [0.0065, 0.0385].
- **Protected Stage 11 (single exposure):** LR AP 0.6912/ECE 0.0054; blend 0.6889/0.0073 (Shopping ECE 0.0617, Non-Shopping recall 0); constant AP 0.1046; Q4 coverage 0.7659/0.7398. Post-hoc protected revalidation: challenger calibration did not transfer (Shopping ECE 0.0708, Non-Shopping recall 0.021); Q3 no-Shopping lift transferred (+0.234 [0.196, 0.266]).
- **Held-out gate closure:** protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain UNMET for honest dev-selected candidates; protected AP ≥0.70/paired CI >0 over LR not met for valid finalists; fresh unseen-domain data required. No further protected tuning.

## Limits and verdict

One-day single table; no revenue/fees/creative/repeated-user panel/propensity logs/budgets. Shopping provenance and viewability/session_depth timing unverified; `feedback_bid` censored proxy; single split/seed for finalists; dev_temporal reused; local benchmark not SLA. Earlier full-file aggregate label exposure disclosed in `docs/stages/03_data_discovery.md` §0 and accepted with caveat. **Submission readiness:** ready as an honest offline research package with corrected profit accounting and explicit evidence labels; not production-ready and no unqualified profit/win-rate claims.
