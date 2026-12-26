# Arpeely RTB Assignment — Concise Summary

**Data:** `data/data_assignment_v2.csv`, 249,232 requests × 27 columns, 8,636 domain groups (incl. missing sentinel), one UTC day 2021-02-01. Raw SHA-256 `7a435eaebbc957385e0bc2b9f0198f7215cfb3c837098bb313b5ea05e408c43c`.

**Headline:** CTR is dominated by a Shopping-interest signal whose provenance is unverified; Q4 win-price coverage is an inventory-support problem. Empirical quantiles hit ~80% proxy coverage on supported development inventory and collapse to the global q80 on unseen domains. Corrected profit replay is a scenario model, not measured profit.

**Data-sharing flag:** `https://github.com/nadavkal/arpeely-assignment` is currently **PUBLIC** and contains the company assignment PDF plus company-derived aggregates, predictions and model artifacts. Make it private or remove/sanitize company-derived files before submitting/sharing. Raw `data/` is gitignored and should not be redistributed.

## Deliverables

| Deliverable | Path |
|---|---|
| Single executable notebook (core code + embedded results snapshot) | [`Arpeely_Home_Assignment.ipynb`](Arpeely_Home_Assignment.ipynb) |
| Technical report | `REPORT.md`, `REPORT.html` |
| This concise summary | `SUMMARY.md` |
| Bonus multi-bidder ecosystem design | `docs/bonus_ecosystem.md` |
| Reproducible code | `src/arpeely/`, `scripts/` |
| Single-source summary JSON | `results/assignment_summary.json` |
| Tests + business-semantics gate | `tests/test_data_pipeline.py`, `scripts/verify_business_semantics.py` |
| Frozen finalists + hashes | `models/final_*`, `models/finalists_meta.json`, `results/finalists_hash_verification.txt` |

Internal process/audit records are kept separate in `MDLC_ASSESSMENT.md` and `docs/` (`remediation_issue_log.md`, `mdlc_missed_error_review.md`, stage notes).

## Data and validation design

- Deterministic 20% unseen-domain protected holdout (1,727 domains, 52,976 rows, seed 42); remaining domains split chronologically 70/15/15: `dev_train` 137,379 / `dev_val` 29,438 / `dev_temporal` 29,439.
- Dev funnel: 196,256 requests → 98,836 bidded → 36,928 wins → 3,360 clicks (9.10% CTR on wins). Shopping 5,675 wins/3,017 clicks (53.16%) vs Non-Shopping 31,253/343 (1.10%); 89.79% of clicks from 16.30% of requests.
- CTR labels exist only on served wins. Win-price target is `feedback_bid` on FIRST_PRICE participated rows (dev n=91,356; 99.76% threshold agreement with win rule); it is a noisy, participation-censored proxy.
- All model/feature/threshold choices use development splits only. No threshold or model was tuned on protected rows.

## Key findings

### Q1 — Dataset characteristics
- One-day US traffic, constant `country`/`screen_orientation`; 249,232 unique user IDs (no repeated-user panel). Inventory is long-tailed: top 10 dev domains = 28.5% of requests; 77.9% of URL-slot pairs occur once.
- Anomalies: 46.22% of dev rows have cookie age 0 despite positive stored history (similar win CTR 8.84% vs 9.36%); click counts capped at 10; near-uniform interest categories; viewability/session-depth `-1` sentinels on 6.46%/58.17%. Working hypothesis: synthetic/misjoined history — verify provenance.
- CTR labels are available only for wins; lost bids have no counterfactual click and are excluded.

### Q2 — CTR features and models
- Pre-bid feature set: parsed user history/interests, cookie-age transforms, request context, inventory, device, language, browser/OS families. Exclude bid, participation, win, feedback, click, IDs, raw time.
- Ablations (dev_temporal): combined LR α=30 AP 0.7043; minus Shopping + `interest_count` 0.4148; context-only 0.2350; user numerics only 0.1078. Shopping-only AP 0.5126 (within-Shopping AP 0.5561 equals prevalence — zero lift). `interest_count = sum(cat_*)` lets LR reconstruct a dropped Shopping flag; drop both to see true dependence.
- Model families: LR α=30 temporal AP 0.7043, CatBoost 0.7155, VW adapter 0.7012, LR+CatBoost blend 0.7247; all temporal ROC-AUC ~0.95. Blend best validation log loss 0.1543; overall calibration good (temporal ECE 0.009–0.016) but Shopping miscalibrated (blend Shopping ECE 0.0587).
- Dev-only challenger: per-segment recency-weighted isotonic + segment thresholds gives dev_temporal AP 0.7247, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268 (F1 0.615 vs 0.704 global); paired blend−LR AP +0.0205 [0.0065, 0.0385].
- Shopping provenance is unresolved/suspicious: temporal CTR 55.61% vs 1.03% (54×), higher in 24/24 hours, and ~48× even inside 535 mixed domains. Treat Shopping as provenance-risk until source lineage/as-of join is verified.

### Q3 — User-history features
- Parse `user_history` JSON into stored 30-day impressions/clicks, recency, activity/day, interest count, 12 category flags, log counts, raw/smoothed historical CTR (fixed prior (clicks+2)/(impressions+20)), zero-click flag. Notebook implements the parser live and compares against engineered columns.
- History numerics alone weak (AP 0.1078), but history/non-Shopping interests still add lift over context-only when Shopping is removed (dev AP 0.235→0.415, bootstrap +0.180 [0.144,0.216]; post-hoc protected 0.197→0.434, +0.234 [0.196,0.266]).

### Q4 — Win-rate bid thresholds
- Fit empirical quantiles of first-price `feedback_bid` with hierarchical fallback (URL-slot → URL → domain → global, min support 20); optional LightGBM quantile. Evaluate coverage vs target q, pinball loss, per-slot coverage, unseen-domain cold start.
- Dev temporal q80: hierarchical coverage 0.8001/pinball 1.594; LightGBM 0.7500/1.491 (undercovers). Domain support matters: unseen-domain coverage 0.439, 1–4 rows 0.568, 5–19 0.658. Support-shrunk hierarchy reaches 0.8008 dev temporal but unseen-domain 5-seed coverage still varies 0.735–0.856. LightGBM multi-q audit violates monotonicity on 4.5–9.5% of rows; empirical quantiles are monotone.
- Treat unseen/low-support inventory separately (buffer, lower nominal q, or no-bid); recalibrate on fresh cold-start data.

### Profit replay (corrected units)
- Fixed a 1000× CPM/USD unit error in `replay_profit`: per-row expected surplus is `win × (p_click × R − bid/1000)` USD; reported per 1,000 eligible rows as `1000 × mean(...)`. Original protected artifact stays hash-pinned untouched; corrected protected aggregates are separate.
- Corrected dev R=$1/1,000 rows: global q80 $42.47, hierarchy $42.00, LightGBM $40.51, fixed 1.0 $21.55, fixed 2.0 $33.73, value-aware grid $46.94. Corrected protected R=$1: global/hier $46.06 (ROI 18.69×), LightGBM $42.65, fixed 1.0 $22.43, fixed 2.0 $36.69.
- Break-even click value is only $0.0117–$0.0819/click; R=$1 profit is scenario evidence, not measured. Policy replay covers 14,744/29,439 temporal requests (50.08%, first-price participated rows) with selection/counterfactual caveats; no causal or profitability claim.

### Bonus — multi-bidder ecosystem
Design in `docs/bonus_ecosystem.md`: shared point-in-time feature service; specialist bidders (CTR/value/price/cold-start/no-bid); single arbiter enforcing one bid, dedupe, reserves, expected-surplus + pacing shadow price, separate first/second-price paths; atomic budget ledger/pacing; exploration controller with propensities, randomized/shadow traffic, IPS/SNIPS/DR OPE; decision/outcome logging; calibration/coverage/spend/drift/latency monitoring; version pinning/canary/kill switch/rollback. Design only.

## Evaluation integrity and held-out status

Three layers must not be conflated (full table in `REPORT.md` §1b):

| Layer | Fitted configuration / threshold selection | Result |
|---|---|---|
| Original frozen evaluation | Finalists refit train+val; raw probabilities; global thresholds selected on dev_val from train-fit selection models (blend 0.1105); scored once on protected | LR AP 0.6912/ECE 0.0054; blend 0.6889/0.0073, Shopping ECE 0.0617, Non-Shopping recall 0; Q4 0.7659/0.7398 |
| Development-only challenger | Selection-time train-fit blend predictions; segment recency-weighted isotonic fit dev_val; dev_val thresholds Shopping 0.3350, Non-Shopping 0.0465; dev_temporal only | AP 0.7247, ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268, F1 0.615 |
| Post-hoc protected revalidation (authorized) | Same method refit on train+val finalist predictions on dev_val; thresholds Shopping 0.3905, Non-Shopping 0.1616; spent protected scored separately | AP 0.6887, overall ECE 0.0105, Shopping ECE 0.0708, Non-Shopping recall 0.021; Q4 shrunk hierarchy collapses to global 0.7659 |

Thresholds differ because layer B selects from train-fit blend predictions while layer C refits the calibrator and selects thresholds from train+val-refit finalist predictions; both are chosen on dev_val only, not tuned on protected. Original frozen artifacts remain untouched.

**Held-out gates:** protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain **unmet** for honest dev-selected candidates; protected AP ≥0.70 / paired CI >0 over LR unmet; Non-Shopping recall >0 only via post-hoc dev segment policy (precision 0.044). Dev diagnostics show finite-sample noise floors (Shopping ECE mean ~0.029 at n=1,575; Q4 222-domain bootstrap SD 0.028). Fresh unseen-domain data required; no further protected tuning.

## Production recommendation

- **Preferred architecture:** LR over the blend — protected AP slightly higher (0.6912 vs 0.6889), ECE better (0.0054 vs 0.0073), AP difference unresolved, one model, lower complexity/drift; add blend only with fresh-data evidence.
- **Unverified full-feature configuration:** the frozen LR uses Shopping/user-history (unverified provenance) and viewability/session-depth (unverified pre-bid timing). It is **not** production-verified.
- **Conservative baseline:** LR on verified request-time fields only (request-table context + cookie-age transforms; excludes user history, viewability/session-depth, outcomes) reaches dev_temporal AP 0.2032 / ROC-AUC 0.7101 / ECE 0.0148 / F1 0.2839 (`results/verified_prebid_baseline.json`). Use this until provenance/timing is verified; the gap vs combined AP 0.7043 quantifies reliance on unverified inputs.
- **Latency caveat:** local benchmark numbers are **batch throughput** on 2,000 rows, not single-request production latency or SLA. LR ~32.7k rows/s (0.85 MB), CatBoost ~20.2k (13.8 MB), VW subprocess adapter ~2.65k (0.47 MB), LightGBM price ~15.6k (4.75 MB), hierarchical price ~109.5k (0.073 MB). Benchmark request-level latency in the target serving stack.

## Limitations and readiness verdict

One-day single-table sample; no revenue/fees/creative/budgets/propensities/repeated-user panel. CTR labels only on wins; `feedback_bid` censored proxy; Shopping provenance and viewability/session-depth timing unverified; potential synthetic/misjoined history; single split/seed for finalists; dev_temporal reused; local benchmark not production latency. Early full-file aggregate exposure disclosed (`docs/stages/03_data_discovery.md` §0).

**Verdict:** ready for submission as an honest offline research package with corrected profit accounting, reconciled evaluation layers, live notebook core implementations, verified tests/gates and explicit limitations. Not production-ready; no unqualified profit, win-rate or latency claims. Make the repository private/sanitize company-derived files before sharing.
