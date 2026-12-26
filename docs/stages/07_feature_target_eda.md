# Stage 7 — Feature and Target Exploratory Data Analysis (v2)

**Artifact:** `stage07-feature-target-eda` v2 (2026-12-26); supersedes v1 (review_id 7 `changes_requested`, reviewer `reviewer:ses_d4e63700effeDuQ1uCeYAxypvK`).
**Owner / producer:** `human:nadav-macbook`; `agent:stage07-producer`.
**Status:** revised; development splits only, protected test not target-profiled (aggregate-exposure disclosure in `03_data_discovery.md` §0). **Evidence:** `results/feature_target_eda.json`, `results/eda_summary.json`, `results/ctr_uncertainty_bootstrap.json` (Stage 10), `results/ctr_feature_set_best.csv`, `results/ctr_model_comparison.csv`, `results/ctr_calibration_results.csv`, `results/win_price_quantile_results.csv`, `results/win_price_cold_start.csv`; `src/arpeely/eda.py`, `scripts/prepare_and_eda.py`.

## 1. Analyze the target first

- **CTR target (dev_train wins, n=24,708):** train CTR 8.86% (2,190 clicks; full dev 9.10%). Imbalance severe, driven by segment mixture: Shopping ~53% vs Non-Shopping ~1.1%. Accuracy misleading — use AP/log loss/Brier/calibration/F1 + segment metrics.
- **Win-price target:** `feedback_bid` is right-skewed continuous proxy. Exact first-price participated dev profile (`eda_summary.first_price_feedback_profile_dev`): **n=91,356, mean 3.54, min 0.01, p25 0.45, median 1.28, p75 2.80, p95 7.99, max 1,243.75** (CPM per assignment). All-auction dev summary (`numeric_summary_dev.feedback_bid`, n=98,834 incl. second-price): mean 4.90, median 1.39, p75 3.21, p95 15.0. v1 quoted a mixed first-price-like profile without subset definition; corrected here. Quantile modeling appropriate; pinball/coverage used.
- **Profit target:** not observed; simulated only. No profit field leakage.

## 2. Entity representation (record- vs entity-weighted, ESS)

- `user_id` unique per row (no repeated-user panel); entity structure is inventory hierarchy domain→url→ad_slot + publisher_properties. Dev: 6,909 domains, 34,851 URLs, 26,835 ad slots, 56,177 (url,ad_slot) pairs, 77.86% singleton pairs; 1,318 pairs ≥20 dev requests.
- **Weighting comparison (`eda_summary.entity_weighting_dev`, dev wins):** 1,261 domains have ≥1 win. Record-weighted CTR 9.10%; entity-weighted mean domain CTR 9.77%, median 0.0% (31.8% of domains have one win), p90 30.95%. **Effective sample size:** 53.8 effective domains request-weighted (1/Σp²), 62.3 click-weighted. **Click concentration:** top-10 domains 30.80% of clicks (v1 `concentration_dev.click_share_top10_domains`; now discussed), top-1 domain 7.17%. Conclusion: headline CTR is driven by few high-volume domains; entity-level means are unstable; domain-cluster bootstrap required.
- Shopping is user-history attribute, not inventory entity; extreme association warrants provenance skepticism.

## 3. Univariate analysis

- Weak numeric signals on dev_train wins (n=24,708): `viewability_clean` AUC 0.597, `session_depth_clean` 0.407 (missing among wins 63.58%), `hour_sin` 0.521, `hour_cos` 0.500; user-history numerics ~0.485–0.517 (hist_impressions 0.485, hist_clicks 0.498, hist_ctr_smooth 0.515, cookie_age 0.517).
- Strong categorical: Shopping multi-hot; inventory publisher_properties/domain; device brand/model missing 47.96% with CTR 6.69% vs 10.86% present; device (train wins) phone 10.75%, PC 6.69%, tablet 12.92%; auction second-price 11.15% vs first-price 8.40%.
- Categories near-uniform 15.72%–16.30% across 12 interests; 46.22% zero cookie age with stored history (note all dev rows have hist_impressions≥1, so "with history" is trivial; 46.22% zero-age rate is the anomaly); suggests synthetic/generation artifacts or one-day cohort quirk.

## 4. Multivariate analysis

- Shopping dominates: 89.79% of dev clicks from 16.30% of requests; Shopping wins 5,675 vs 31,253; CTR 53.16% vs 1.10%; consistent across 24/24 hours, all major device types and both auction types (Stage 04 §4). Removing Shopping features (`minus_shopping`) drops temporal AP 0.7043→0.4148 (Stage 8/10 confirm).
- Inventory×device/context interactions: CatBoost slightly better temporal AP (0.7155 vs LR 0.7043) suggests non-linearities (hypothesis based on model-performance inference, not direct interaction test; tree model may capture inventory/context interactions). LR top coefficients: cat_shopping +1.506, viewability_clean +0.651, publisher_properties/domain ±0.4–0.6.
- Auction type affects CTR and win mechanics; Q4 separates first/second price.

## 5. Feature–target relationships

- Signal concentrated in Shopping, viewability, session-depth missingness, inventory IDs, device/browser/auction type; linear+tree blend best val log loss 0.1543 / temporal AP 0.7247; raw temporal ECE 0.009–0.016; isotonic reduces to 0.006–0.008.
- Q4: hierarchical q80 pinball 1.594 vs global 2.137 and fixed bids 2.21–2.68; LightGBM pinball 1.491 but temporal coverage 0.750 (undercovers); cold-start inner-dev unseen domains coverage 0.667 empirical / 0.699 LightGBM.
- Temporal reliability (Stage 10 addendum): domain-cluster bootstrap temporal blend AP 95% CI [0.668, 0.790] (v2 evidence; planned in Stage 7, computed in Stage 10); single chronological split unchanged.

## 6. Missingness as signal

- `device_brand`/`device_model` missing 47.96%, CTR 6.69% vs 10.86%. `viewability` missing 6.46% clean values; `session_depth` missing 58.17% clean (63.58% among dev_train wins). Explicit missing flags + train-median imputation retained. `feedback_bid` missing 49.64% dev (structural for non-bidded); outcomes same structural pattern; never impute as CTR negatives.

## 7. Temporal stability

- Chronological splits: dev_train ends 17:55 UTC, dev_val 17:55–20:44, dev_temporal 20:44–23:59. Dev wins volume peaks early UTC (hour 0: 2,444 wins), lowest 05–12 UTC (hour 8: 299 wins), rises again 13–23 UTC (hour 16: 1,924; hour 23: 1,983). Hourly CTR ~6–11% (hour 8: 11.04%; hour 12: 8.00%); Shopping > Non-Shopping all 24 hours. Volume/composition differ across splits; report temporal confirmation + domain-cluster bootstrap (computed Stage 10), not naive point claims.
- No future leakage: train fit before temporal; selection on dev_val only. Non-Shopping temporal has only 56 clicks → high uncertainty.

## 8. Populations and robustness

- Primary slices: Shopping vs Non-Shopping, device type, auction type, domain-size/frequency, unseen-domain inner-dev cold-start. Cluster bootstrap by domain now in `results/ctr_uncertainty_bootstrap.json` (Stage 10) and Stage 11 planned.
- Caveats: historical participation/winning selects observable clicks; Non-Shopping low positives; Shopping provenance suspect; protected test is unseen-domain cold-start not i.i.d.; single split/seed risk noted.

## 9. Statistical safeguards

- Pre-registered metric families (AP/AUC/log loss/Brier/ECE/F1/coverage/pinball); thresholds on dev_val only; shuffled-label negative control (AUC 0.4495, AP 0.08; chance-level given prevalence 0.089–0.093); domain-cluster bootstrap computed in Stage 10 (`ctr_uncertainty_bootstrap.json`; planned as of Stage 7); no protected peeking; multiple comparisons acknowledged exploratory with validation selection + temporal confirmation.
- Non-Shopping underpowered; report CIs, avoid significance claims. Bootstrap applied vs planned clarified: planned in Stage 7, applied Stage 10/11.

## 10. Improvement opportunities

- Q4: calibrate LightGBM quantile (undercovers ~0.75; conformal/quantile recentering on dev_val); hierarchical shrinkage for sparse slots; segment-specific price models; value-aware shading.
- CTR: calibrate per segment; Shopping provenance/ablation; test cold-start domains (protected Stage 11); cost-sensitive rare-segment thresholds; richer interactions; fairness slices.
- Future data: revenue/creative/fee logs, randomized propensities for causal/profit validation.

## 11. Prioritized findings (severity, certainty, evidence type, action)

| ID | Finding | Severity | Certainty | Evidence type | Recommended action |
|---|---|---|---|---|---|
| P-01 | Shopping CTR dominance (53.16% vs 1.10%; 89.79% clicks from 16.30% requests) | high | high descriptive / low provenance | observational dev funnel + slices | report separately; ablate Shopping; provenance audit; no-Shopping fallback |
| P-02 | Removing Shopping collapses temporal AP 0.704→0.415 | high | high | model ablation (`ctr_feature_set_best.csv`) | quantify feature-availability risk before production |
| P-03 | Inventory concentration: ESS 53.8 domains; top10 30.8% clicks; 77.9% singleton URL-slots | high | high | entity analysis + cardinality | hierarchical fallback; domain-cluster bootstrap; unseen policies |
| P-04 | Non-Shopping rare positives (343 dev / 56 temporal clicks) | high | high | count/power analysis | separate slice metrics + CIs; no significance overclaim; cost-sensitive threshold |
| P-05 | `feedback_bid` noisy censored proxy (99.76% agreement) | high | high | data-integrity check | restrict Q4 main; proxy caveat; coverage/pinball; protected recheck |
| P-06 | viewability/session_depth availability ambiguous | medium-high | low-medium | assignment text/metadata | sensitivity ablation; non-deployable until confirmed |
| P-07 | Missingness informative (device 47.96%, CTR 6.69 vs 10.86) | medium | medium-high | univariate missingness table | explicit flags + train imputation |
| P-08 | Generation anomalies (46.22% zero age; clicks cap 10; near-uniform categories) | medium | medium | integrity checks | keep flags; avoid over-interpretation; provenance audit |
| P-09 | LightGBM quantile undercoverage (0.750 vs 0.80); cold-start coverage 0.667–0.699 | medium | high | Q4 quantile results + cold-start | calibration/conformal shift before primary use; hierarchical preferred for coverage |
| P-10 | Model selection margins small (blend vs CatBoost Δ val LL 0.0037 (blend vs LR 0.0016); bootstrap CI overlaps) | medium | medium | bootstrap (`ctr_uncertainty_bootstrap.json`) | pragmatic selection; report CIs; protected test decisive |

## 12. Execution 11 — independent verification status

- **Internal rechecks performed by producer (v2):** recomputed dev_train CTR 2,190/24,708=8.86%; matched Shopping/segment counts against `eda_summary.json`; verified first-price profile n=91,356 from `first_price_feedback_profile_dev`; verified entity-weighted/ESS values; verified filter code paths (`eda.run_eda` dev filter line 40; `feature_target_eda` dev_train filter line 327) and reran `prepare_and_eda.py` + 11 tests.
- **Independent verification:** review_id 7 `changes_requested` (v1 feedback_bid mismatch, missing prioritization table) fixed in v2; v2 re-review passed with minor wording/line-ref notes fixed in v2.1 (`reviewer:ses_d4e533565ffejkmGLvqRjGCTjg`). Protected test remains unprofiled for targets; aggregate disclosure cross-referenced.

## Revision log
- v1 (2026-12-26): initial; review_id 7 `changes_requested`: feedback_bid profile mismatch; missing severity/confidence/evidence-type prioritization; entity representation lacked record-vs-entity weighting/ESS; temporal/hour-cos wording; bootstrap planned-vs-applied; exec 11 not documented.
- v2 (2026-12-26): exact first-price target profile + all-auction distinction; prioritized findings table; entity weighting/ESS/top-10 click share; corrected temporal wording and hour_cos 0.500; bootstrap status clarified (planned Stage 7, computed Stage 10); cohort/interaction caveats; exec 11 internal recheck documented.
