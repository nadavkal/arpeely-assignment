# Stage 5 — Data Preparation and Experimental Dataset Design (v2)

**Artifact:** `stage05-data-preparation` v2 (2026-12-26); supersedes v1 (review_id 10 `changes_requested`, reviewer `reviewer:ses_d4e6392c9ffejhICoWRcth2Ajx`).
**Owner / producer:** `human:nadav-macbook`; `agent:stage05-producer`.
**Evidence:** `src/arpeely/data.py` (sha256 in `results/split_domains.json`), `scripts/prepare_and_eda.py` (script sha256 in `results/data_integrity.json`), `results/split_meta.json`, `results/split_domains.json`, `results/feature_catalog.json`, `results/data_integrity.json`, `results/pytest_output.txt`, `tests/test_data_pipeline.py` (11 passed), `data/processed/protected_test.csv` (sha256 in split_meta).

## 1. Modeling observation

- Unit: one ad request row, sorted by UTC `time`; each row one opportunity; no repeated `user_id` panel (unique 249,232).
- Targets:
  - CTR: `conversion` (click) ∈ {0,1} on served rows (`bidded=1 and won_bid=1`); lost/non-bidded excluded (structural missing; lost-bid conversion=0 is not a click negative).
  - Win-price: `feedback_bid` (noisy threshold proxy) on FIRST_PRICE participated rows with observed feedback (`bidded=1, feedback_bid notna`); second-price handled separately.
  - Profit: no observed target; scenario replay only.
- Window 2021-02-01 UTC; prediction horizon same request before auction; labels after auction. Protected test = unseen-domain 20% holdout; dev = chronological 70/15/15 of remaining domains.

## 2. Cleaning objectively defective data

- No valid-routine row deletion. Structural missingness preserved: `bidded=0` outcomes missing; lost bids `conversion=0` structurally and excluded from CTR.
- Sentinels: `viewability=-1`/`session_depth=-1` → NaN + missing flags; categorical nulls → `MISSING`; 10 raw missing `domain` → `MISSING` sentinel (documented, 8,636 domains incl. sentinel); 2 dev bidded rows with missing `feedback_bid` excluded from threshold fitting.
- **Postal-code normalization (fixed v2):** raw CSV parses ZIP codes as floats (`"64131.0"`). `data.add_features` now strips trailing `.0` (`^([0-9]+)\.0$` → `\1`), so `"64131"` matches string serving input; missing stays `MISSING`. Regression test `test_feature_formulas_and_derivations` asserts no `^\d+\.0$` values remain.
- `past_30d_clicks` cap 10, zero-cookie-age anomaly kept as flags; documented Stage 4/7.
- **Duplicate/malformed audit (recorded):** `user_id` unique 249,232/249,232 (no duplicate keys); raw CSV parse succeeded (27 columns; row count matches); `time` monotonic after sort; JSON `user_history` parsed for every row (add_features would fail otherwise); 10 missing-domain rows and 2 missing-feedback bidded rows are the only raw nulls in those fields. No duplicate request signature audit exists beyond user_id uniqueness — flagged as residual (low).

## 3. Filtering by relevance and reliability

- Include all requests for request-level analysis/replay; CTR served-only; win-price first-price participated observed.
- Exclude constants (`country`, `screen_orientation`), `user_id`, raw `time` (splits/hour features only), post-outcome/action (`bidded`, `bid`, `won_bid`, `feedback_bid`, `conversion`), and unprefixed `top_categories`/split fields from predictors. `bid` used only for Q4 threshold diagnostics, never as CTR feature.

## 4. Source integration and identity

- Single CSV, no joins (external dataset search evaluation in Stage 3 §5). Entity hierarchy domain → url → ad_slot; `publisher_properties` separate attribute. `MISSING` domain is its own category; protected selection used all 8,636 domains incl. sentinel (seed 42, 1,727 protected).

## 5. Labels and targets

- `conversion` = click per assignment dictionary; `won_bid=1` served indicator; CTR = P(click | served, context, stored history), not causal.
- `feedback_bid`: first-price threshold proxy; won exposes second-highest bid, lost exposes winning bid; noisy (99.76% agreement) and selection-on-participation; R11/D-003.
- Profit formula (DEF-08): per 1,000 opportunities `win * (1000 * p_click * R - bid)`, R ∈ {$0.50, $1.00, $2.00}/click.

## 6. Temporal integrity

- Chronological dev splits preserve order within dev domains: dev_train ends 17:55:30 UTC, dev_val 17:55–20:44, dev_temporal 20:44–23:59; no future rows in training.
- Protected domains selected independently of time, spanning full day: domain cold-start test, not future-time test. Prep brief's chronological final-15% holdout treated exposed/exploratory inside dev_temporal, not independent confirmation.
- **Split-assignment persistence (v2):** `results/split_domains.json` stores protected_domains + dev_domains lists, seed, raw SHA-256, and `data.py` SHA-256; `split_meta.json` stores counts/time ranges/protected SHA; `data_integrity.json` stores raw SHA + prepare-script SHA. Row assignment is reconstructible: protected = rows with protected domain; dev order by time then 70/15/15 cuts. No row-level split CSV saved (low residual).

## 7. Experimental partitions

| Split | Rows | Wins | Use |
|---|---|---|---|
| dev_train | 137,379 | 24,708 (`feature_target_eda.n_train_wins`) | Fit, preprocessing fit |
| dev_val | 29,438 | 5,810 | Selection/threshold/calibration |
| dev_temporal | 29,439 | 6,410 | Chronological confirmation only |
| protected_test | 52,976 | not target-profiled (aggregate disclosure in Stage 3 §0) | Stage 11 after human approval |
| inner-dev cold-start | ~20% of domains present in dev_train first-price threshold rows (`run_price_and_profit.py` lines 127–132) | dev_train slice | Q4 cold-start validation, never protected |

- **Protected "not inspected" corrected:** no protected target-aware model/feature analysis; however aggregate label counts were derivable from earlier full-file aggregates (see `03_data_discovery.md` §0) and are disclosed. v2 pipeline computes target aggregates dev-only. Protected file saved at `data/processed/protected_test.csv`, SHA-256 `6429b189326835f7509b0b7153af21692d86ebff5112110749619c0a1bbbc96e` (`split_meta.json`); only `scripts/evaluate_protected.py` reads it for the original Stage 11 evaluation (not yet run at this stage); later user-authorized post-hoc revalidation reads it separately via `scripts/evaluate_protected_challenger.py` without overwriting Stage 11 artifacts.

## 8. Alternative formulations preserved

- CTR shared vs Shopping/Non-Shopping specialists; with/without Shopping (`minus_shopping`, `minus_all_interests`); raw UA optional; fixed vs calibrated probabilities; sensitivity minus availability-unverified viewability/session_depth (`results/ctr_sensitivity_unverified_timing.csv`).
- Win-price global/domain/url-slot/hierarchical empirical quantiles vs LightGBM quantile regression; second-price separate; cold-start fallback inner-dev.
- Profit fixed bids, quantile thresholds, value-aware grid; R sensitivity; main replay first-price.

## 9. Data repair vs learned preprocessing separation

- Deterministic repairs/derivations (`data.add_features`): JSON parse, sentinel flags, string normalization incl. postal, hour/cookie/history ratios with fixed constants — fit-free, row-independent.
- Learned preprocessing (imputers, scalers, encoders/vocabularies, LightGBM category state, class weights, quantile lookups, calibration/thresholds) fit only on dev_train (or train+val for final refit); never protected.

## 10. Production compatibility

- Explicit schema: numeric/categorical, missing sentinels, unseen policies (`OneHotEncoder(min_frequency=5, handle_unknown='infrequent_if_exist')`, CatBoost native categories, LightGBM unseen `-1`, VW hashing); `pipeline.align_serving_frame` adds missing columns/coerces types/flags unseen categories. Finalists serialized (Stage 10).
- **Known production gaps (expanded):**
  - `viewability`/`session_depth` pre-bid availability unverified (assignment description ambiguous) — non-deployable until owner confirms; sensitivity ablation run.
  - `user_history`/`top_categories` (Shopping) provenance/point-in-time availability unverified.
  - Stateful serving dependencies: per-request `user_history` JSON must be computed as-of request; session/user-history freshness/consistency not specified.
  - `postal_code` input type consistency: model categories now normalized to integer-looking strings; serving must send same format.
  - No revenue/fees/creative, repeated-user panel, propensity logs, budgets.

## 11. Pipeline implementation and test (v2 evidence)

- Implemented: `data.py` (features/splits), `ctr.py` (LR/CatBoost), `vw_adapter.py` (VW), `price.py` (Q4), `pipeline.py` (schema/align/serialization), scripts `prepare_and_eda.py`, `run_ctr_experiments.py`, `run_ctr_analysis.py`, `run_price_and_profit.py`, `fit_finalists.py`, `verify_finalists.py`.
- **Tests (executed 2026-12-26):** `.venv/bin/python -m pytest tests/test_data_pipeline.py -q` → **11 passed in 8.61s**; versions recorded in `results/pytest_output.txt` (Python 3.12.16, sklearn 1.10.0, catboost 1.2.10, lightgbm 4.7.0, mlflow 3.19.0). Coverage includes: schema/row counts/unique id/domain sentinel/duplicate key; deterministic domain-disjoint chronological splits + persisted split_domains; protected file existence/hash + raw sha; dev-only integrity keys; leakage exclusions across feature configs + price features; exact feature formulas + postal normalization + sentinels; CTR served-only label eligibility + first-price threshold rows (n=91,356); feature catalog completeness/metadata; unseen-category/missing-numeric/align pipeline; VW label/weight/leakage; Q4 quantiles/hierarchical fallback/LightGBM bundled state/profit formula; tracking smoke; LR lineage.
- Protected file regenerated in v2 `prepare_and_eda.py` run with same hash; script/raw/code hashes recorded in results.

## Revision log
- v1 (2026-12-26): initial; review_id 10 `changes_requested`: postal_code no-op; tests below exec 11; protected not-inspected overstated; production gaps incomplete; split assignments not persisted; provenance wording; no duplicate/malformed audit.
- v2 (2026-12-26): postal normalization + tests; expanded test suite (11 passed, output saved with versions); protected disclosure narrowed + aggregate exposure cross-reference; production availability/serving/postal gaps added; split_domains.json persisted with hashes; provenance references fixed; duplicate/malformed audit recorded; sensitivity ablation referenced.
