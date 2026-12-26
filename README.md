# Arpeely RTB Assignment

Offline research on click prediction, win-price estimation, and simulated bidding profit for the Arpeely Senior Data Scientist home assignment (`data/data_assignment_v2.csv`, 249,232 requests, one UTC day 2021-02-01).

![Arpeely RTB workflow overview](Arpeely-RTB.gif)

> **Repository visibility / company data:** `https://github.com/nadavkal/arpeely-assignment` is currently **PUBLIC**. Raw `data/` is gitignored, but tracked files include the company assignment PDF plus company-derived aggregate results, prediction CSVs and model artifacts. Make the repository private or remove/sanitize company-derived files before submitting or sharing; do not redistribute raw data.

**Headline:** CTR is mainly a Shopping-interest signal with unverified provenance; win-price coverage is an inventory-support problem. Empirical quantiles hit the 80% target on supported inventory and fall back to global q80 on unseen domains. Corrected profit replay is a scenario model, not a production forecast.

**Held-out status:** protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain unmet for honest dev-selected candidates; protected AP ≥0.70 or paired CI >0 over LR is not met for valid dev-selected finalists. No further protected tuning. See [`SUMMARY.md`](SUMMARY.md) and `results/domain_shift_diagnostics.json`.

## Key results

- **Data:** 249,232 rows × 27 columns, 8,636 domains; dev splits 137,379 train / 29,438 val / 29,439 temporal; protected 20% unseen-domain holdout 52,976 rows (scored once from frozen artifacts).
- **CTR (Q1–Q3):** dev temporal AP ~0.70–0.73; frozen finalists LR 0.7143, CatBoost 0.7277, VW 0.7117, blend 0.7346. Dev segment-calibrated challenger AP 0.7247, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268 (thresholds 0.3350/0.0465); paired blend−LR AP +0.0205 [0.0065, 0.0385]. Protected LR AP 0.6912/ECE 0.0054; blend AP 0.6889/ECE 0.0073, Shopping ECE 0.0617, Non-Shopping recall 0.
- **Evaluation layers:** original frozen evaluation (train+val finalists, raw probabilities, dev_val train-fit global thresholds; single protected exposure) is separate from the development-only challenger (selection-time train-fit blend predictions, segment isotonic/thresholds fit on dev_val: 0.3350/0.0465) and the authorized post-hoc protected revalidation (same method refit on train+val finalist dev_val predictions: thresholds 0.3905/0.1616; protected AP 0.6887, ECE 0.0105, Shopping 0.0708, recall 0.021). Thresholds differ because calibrated base-model predictions changed; both were selected on dev_val only, not protected-tuned. Original frozen artifacts hash-pinned unchanged; no further protected evaluation.
- **Production framing:** preferred architecture is LR (protected AP 0.6912/ECE 0.0054 vs blend 0.6889/0.0073), but frozen full-feature LR uses provenance/timing-unverified features and is not production-verified. Conservative baseline on verified request-time fields only (excludes user history, viewability/session-depth, outcomes): dev_temporal AP 0.2032/AUC 0.7101/ECE 0.0148/F1 0.2839 (`results/verified_prebid_baseline.json`). Deploy that until unverified inputs are validated.
- **Shopping (Q2):** dev CTR 53.16% vs 1.10%; temporal 55.61% vs 1.03%; higher 24/24 hours and inside 535 mixed domains. Shopping-only AP 0.5126, within-Shopping AP 0.5561 equals prevalence (zero lift); +history 0.5579; +inventory 0.6605; both 0.6675; combined 0.7046; dropping Shopping+interest_count 0.4084. Provenance unresolved; treat as provenance-risk.
- **Feature selection (Q3):** `interest_count = sum(cat_*)`; dropping only `cat_shopping` leaves AP 0.7086 because LR reconstructs it; dropping both collapses to 0.4084. Inventory/device/timing matter; smoothing prior and explicit interactions no material gain; top-10 coefficient share 92.5%; early/late coefficient corr 0.953.
- **Evaluation (Q4):** warm val AP 0.6635, temporal 0.7046, cold unseen-domain 0.6556 (range 0.554–0.758). Refit raw temporal ECE 0.0050; stale pre-refit isotonic worsens to 0.0108. Dev_temporal reuse optimism disclosed.
- **Business objective:** raw expected clicks ~7–14% low; segment-calibrated blend 625.2 vs 596 observed, ECE 0.0063. Break-even click probability `bid/(1000R)` is far below F1 thresholds; optimize expected surplus/calibration, not F1 alone. No real revenue/fees/acquisition cost.
- **Pricing:** hierarchical q80 temporal coverage 0.8001/pinball 1.594; domain support unseen 0.439, 1–4 0.568, 5–19 0.658; slot unseen 0.761. Empirical quantiles monotone; multi-q LightGBM audit refit violates monotonicity on 4.5–9.5% of rows; both LightGBM fits undercover. No stable unseen-domain fix.
- **Policy replay:** covers 14,744/29,439 temporal requests (50.08%); historical wins 5,110; model/observed clicks on historical wins 0.9925. Counterfactual assumptions untestable without propensities; no causal/profitability claim. Proposed propensity-logged shadow/randomized online tests.
- **Production benchmark (local batch throughput, no deployment):** batch throughput on 2,000 dev rows, **not** single-request production latency/SLA: LR CTR ~32.7k rows/s (0.85 MB), CatBoost ~20.2k (13.8 MB), VW subprocess adapter ~2.65k (0.47 MB), LightGBM price ~15.6k (4.75 MB), hierarchical price ~109.5k (0.073 MB). VW needs in-process/daemon scorer before latency measurement.
- **Bonus ecosystem:** design only in [`docs/bonus_ecosystem.md`](docs/bonus_ecosystem.md): arbiter, pacing/budgets, exploration/OPE/propensity logging, monitoring, rollback, failure modes.
- **Verification gate:** `scripts/verify_business_semantics.py` — parameterized CLI (`--results-dir`, `--output`, `--revenue-scenario`, `--max-breakeven`, `--max-summary-net-per-1000`, `--summary-profit-key`, repeatable `--audit-file`); bounds derived from revenue/click identities; reusable plugin improvements in [`docs/mdlc_missed_error_review.md`](docs/mdlc_missed_error_review.md). Internal process records kept separate in `MDLC_ASSESSMENT.md` and `docs/`.

## Corrected profit replay

`src/arpeely/price.py::replay_profit` had a 1000× CPM/USD unit error: per-row gross and spend were multiplied by 1,000 before `/n × 1000` scaling. Correct per-row surplus is `win × (p_click × R − bid/1000)` USD. Original protected artifact is untouched and hash-pinned (`sha256 7a5e7e19…`); corrected protected aggregates are separate.

- **Dev R=$1/1,000 rows** from preserved predictions (`scripts/correct_dev_profit.py`; original aggregate kept in `results/legacy/profit_simulation_original_units.csv`): global q80 $42.47, hierarchy $42.00, LightGBM $40.51, fixed 1.0 $21.55, fixed 2.0 $33.73, value-aware grid $46.94.
- **Protected R=$1/1,000 rows** from frozen aggregates (`scripts/correct_protected_profit.py`): global/hier $46.06 (ROI 18.69×), LightGBM $42.65 (15.31×), fixed 1.0 $22.43 (56.18×), fixed 2.0 $36.69 (31.08×).
- Break-even click value at R=$1 is $0.0117–$0.0819; R=$1 profit is scenario evidence, not measured profit.
- `scripts/run_price_and_profit.py` refuses to overwrite preserved development artifacts unless `ARPEELY_ALLOW_HISTORY_OVERWRITE=1`; use `scripts/correct_dev_profit.py` for the deterministic correction.

## Deliverables

| Deliverable | Path |
|---|---|
| Executable notebook (44 cells; core code live + labelled saved results; standalone embedded snapshot: 23 tables, 4 figures) | [`Arpeely_Home_Assignment.ipynb`](Arpeely_Home_Assignment.ipynb) |
| Technical report | [`REPORT.md`](REPORT.md) |
| Standalone HTML report | [`REPORT.html`](REPORT.html) |
| Concise summary | [`SUMMARY.md`](SUMMARY.md) |
| Bonus ecosystem design | [`docs/bonus_ecosystem.md`](docs/bonus_ecosystem.md) |
| Reproducible code | `src/arpeely/`, `scripts/` |
| Conservative baseline artifact | `results/verified_prebid_baseline.json` |
| Single-source summary JSON | [`results/assignment_summary.json`](results/assignment_summary.json) |
| Tests + business-semantics gate | `tests/test_data_pipeline.py`, `scripts/verify_business_semantics.py`, `results/pytest_output.txt` |
| Frozen finalists + hashes | `models/final_*`, `models/finalists_meta.json`, `results/finalists_hash_verification.txt` |
| Internal process/audit records (separate) | `MDLC_ASSESSMENT.md`, `docs/remediation_issue_log.md`, `docs/mdlc_missed_error_review.md`, `docs/final-pipeline.md` |

![Arpeely RTB pipeline: from auction data to the final evaluation](figures/final-pipeline.png)

![Corrected dev profit replay and break-even economics](figures/profit_economics.png)

## Verification

- `python -m pytest tests/test_data_pipeline.py -q` → **19 passed** (`results/pytest_output.txt`).
- `python scripts/check_summary_reconciliation.py` → reconciled **23 embedded tables and 4 figures** to `results/assignment_summary.json`.
- `python scripts/verify_business_semantics.py` → **pass** (`results/business_semantics_check.json`; `protected_rows_loaded: false`; parameterized overrides + failure mode tested).
- Isolated standalone notebook execution: **44 cells, 0 errors** (rebuilt notebook runs live dev cells in repo and skips them cleanly outside repo).
- Protected artifact hashes: **10/10 unchanged**; original protected profit SHA-256 `7a5e7e19afa2cb84ebab80e1499b5f4dea938c1ba5772ea2730a830247b4e8c5`.
- Verification records and audit history are kept in `MDLC_ASSESSMENT.md` and `docs/`.

## Reproducibility

Environment `.venv` (Python 3.12; pandas, numpy, matplotlib, scikit-learn, nbformat, nbclient, Joblib, CatBoost, LightGBM, Vowpal Wabbit 9.11.9, MLflow 3.19.0, AIE-MDLC editable). Full run order is in [`REPORT.md`](REPORT.md) §10. Protected evaluation was executed once from frozen artifacts; do not rerun `scripts/evaluate_protected.py`. Notebook auto-locates the project root and falls back to the embedded summary snapshot when run outside the repo.

## Limitations and verdict

One-day single-table data; no revenue/fees/budgets/propensities/repeated-user panel; Shopping provenance and viewability/session_depth timing unverified; `feedback_bid` censored proxy; single split/seed for finalists; dev_temporal reused across trials; local benchmark not production SLA. **Submission readiness:** ready as an honest offline research package with corrected profit accounting, issue-by-issue evidence, reproducible notebook/HTML/report, tested code and explicit limitations. Not production-ready; no unqualified profit or win-rate claims.
