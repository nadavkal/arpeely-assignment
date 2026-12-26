# Stage 4 — Adaptive Raw-Data EDA (v2)

**Artifact:** `stage04-eda` v2 (2026-12-26); supersedes v1 (review_id 9 `changes_requested`, reviewer `reviewer:ses_d4e6392ceffemu7EKWRT9PC3r2`).
**Owner / producer:** `human:nadav-macbook`; `agent:stage04-producer`.
**Status:** revised for independent verification. Scope: development splits only for target-aware EDA; the protected 20% domain holdout is not target-profiled (aggregate-exposure disclosure in `03_data_discovery.md` §0). **Evidence:** `results/eda_summary.json`, `results/feature_target_eda.json`, `results/feature_catalog.json`, `results/split_domains.json`, `results/data_integrity.json` (raw sha), `results/split_meta.json` (protected sha), figures `figures/q1_overview.png`, `figures/q1_shopping.png`; `scripts/prepare_and_eda.py`, `src/arpeely/eda.py`.

## Phase 1 — Questions and investigation plan

1. Populations, funnel, label availability, structural missingness.
2. Is the Shopping vs Non-Shopping CTR gap real/consistent across hours/devices/auctions, or a generation artifact?
3. Which fields have data-quality anomalies (cookie age zero, capped history, uniform categories, sentinels, high-cardinality IDs)?
4. How stable are volume/CTR over time, devices, auction types, domains?
5. What is feasible for CTR, win-price (Q4), expected-profit simulation?
6. Is there leakage or post-outcome information in candidate features? Is cutoff availability of fields established?

## Phase 2 — Sampling, cutoff availability, reproducibility

- Deterministic protected 20% domain holdout + chronological dev splits (70/15/15 of remaining domains), seed 42. Raw SHA-256 in `results/data_integrity.json`; protected-file SHA-256 in `results/split_meta.json`; domain membership + code/raw hashes in `results/split_domains.json`. Neither hash recomputed by reviewer (read-only tool).
- Code-path verification: `eda.run_eda` filters `dev = df[df["split"] != "protected_test"]` (line 38); `eda.feature_target_eda` uses `tr = df[df["split"] == "dev_train"]` (line 263) — target univariate diagnostics on dev_train only. No target-aware EDA on protected rows. EDA exhaustive on dev (196,256 requests), not subsampled.
- **Split history:** the prep brief's chronological final-15% holdout was already explored, so it is treated as exposed/exploratory (inside dev_temporal) and NOT independent confirmation. The fresh independent boundary is the random 20% unseen-domain protected holdout (target-independent seed 42), sealed until Stage 11 human approval.
- **Cutoff-availability ticket (created Stage 4, routed Stage 1/3/6):** `viewability` = "an estimate of the likelihood that this slot will be viewable by the user" (assignment) — plausibly pre-bid estimate; `session_depth` = "total number of impressions served to this user in the browsing session, plus 1" — ambiguous whether current/future-inclusive; `user_history`/`top_categories` provenance unverified. No owner/metadata confirms request-time availability. **Action:** both viewability/session_depth marked availability-unverified; Stage 6 records non-deployable candidates; Stage 8 runs sensitivity ablation excluding all four derived features (`results/ctr_sensitivity_unverified_timing.csv`). If post-bid, their signal must be removed from deployment.

## Phase 3 — Univariate and field-level investigation (denominators explicit)

- **Funnel (all dev, n=196,256 requests):** 98,836 bidded (50.36%); 36,928 wins (37.36% of bidded); 3,360 clicks (9.10% of wins); clicks/request 1.71%.
- **Auction type (all dev):** FIRST_PRICE 178,562 requests (90.98%), 91,358 bidded, 30,082 wins, 2,572 clicks, CTR 8.55%; SECOND_PRICE 17,694 requests (9.02%), 7,478 bidded, 6,846 wins, 788 clicks, CTR 11.51%. Second-price wins 91.5% of bids vs 32.9% first-price.
- **Numeric user history (all dev):** `past_30d_impressions` median 42, mean 50.2, max 380; `past_30d_clicks` median 1, mean 1.88, max 10; `last_seen_days_ago` 0–30; `interest_count` 1–3.
- **Univariate AUC (dev_train wins, n=24,708, CTR 8.86%):** `viewability_clean` 0.597 (positive); `session_depth_clean` 0.407 (negative; missing among wins 63.58%); `hour_sin` 0.521, `hour_cos` 0.500; user-history numerics ~0.49–0.52. Context numeric signals are weak individually.
- **Categorical CTR (all dev wins, n=36,928):** device HIGHEND_PHONE 10.75%, PERSONAL_COMPUTER 6.69%, TABLET 12.92% (train wins device table in `feature_target_eda.categorical_ctr`); missing `device_brand`/`device_model` rate 47.96% with CTR 6.69% missing vs 10.86% present (dev_train wins) — missingness is a signal.
- **Target (all dev wins):** CTR 9.10%; Shopping 53.16% vs Non-Shopping 1.10%.

## Phase 4 — Multivariate and relational analysis

- **Shopping dominance (dev):** Shopping-present 5,675 wins / 3,017 clicks / 53.16% CTR; absent 31,253 / 343 / 1.10% CTR. 89.79% of dev clicks from 16.30% of dev requests. Participation 33.28% vs 53.69%; win given bid 53.32% vs 35.44%.
- **Within-cohort checks:** Shopping CTR > Non-Shopping in 24/24 hours; by device: HIGHEND_PHONE 58.84% vs 1.26%, PERSONAL_COMPUTER 46.67% vs 0.95%, TABLET 61.76% vs 1.25% (GAME_CONSOLE has 0 shopping wins); by auction: FIRST_PRICE 51.61% vs 1.01%, SECOND_PRICE 59.01% vs 1.49% (`eda_summary.shopping_by_device_dev`, `shopping_by_auction_dev`). Gap is robust across cohorts; provenance remains unverified.
- **Inventory concentration (dev):** 6,909 dev domains; top 10 domains 28.50% of requests; 47.85% of domains singletons. URL 34,851 distinct, 72.73% singletons. Ad slot 26,835 distinct, 68.70% singletons. `(url, ad_slot)` 56,177 pairs, 77.86% singletons, 1,318 pairs ≥20 requests. Top 10 domains = 30.80% of clicks (`concentration_dev.click_share_top10_domains`).
- **Entity vs record weighting (`entity_weighting_dev`):** 1,261 domains have ≥1 win; record-weighted CTR 9.10%; entity-weighted mean domain CTR 9.77% (median 0.0%; 31.8% of domains have a single win); effective number of domains 53.8 request-weighted, 62.3 click-weighted; top-1 domain 7.17% of clicks. Conclusion: headline CTR is dominated by a few high-volume domains; both views reported.
- **Hourly volume/CTR (dev wins):** volume peaks early UTC (hour 0: 2,444 wins) and is lowest around 05–09 UTC (hour 8: 299 wins), rising again 13–23 UTC (hour 16: 1,924; hour 23: 1,983); hourly CTR roughly 6%–11% (hour 8: 11.04%, hour 12: 8.00%). Time-of-day composition differs across chronological splits.

## Phase 5 — Target-aware feasibility

- CTR feasible on served rows; Non-Shopping positives sparse (343 dev clicks; 56 dev_temporal) → precision/recall uncertainty large; Shopping/combined better supported.
- Win-price Q4 feasible on first-price participated threshold rows: dev first-price bidded with observed `feedback_bid` n=91,356 (train 62,653 / val 13,959 / temporal 14,744; `win_price_quantile_results.csv`); profile in `first_price_feedback_profile_dev` (median 1.28, p75 2.80, mean 3.54, max 1243.75). Coverage/pinball estimable; selection/censoring caveat. Raw full-file count not reported to avoid protected aggregate disclosure.
- Expected-profit only scenario simulation; no observed revenue/fees/budget fields.

## Phase 6 — Hidden subpopulations and temporal stability

- Shopping vs Non-Shopping is strongest split; device, auction type, domain size also differentiate. Temporal: dev_train ends 17:55 UTC, dev_val 17:55–20:44, dev_temporal 20:44–23:59; volume profiles differ, so domain-cluster bootstrap and validation→temporal confirmation used. Cold-start tested via inner-dev unseen-domain holdout (never protected).

## Phase 7 — Data quality, anomaly, bias, leakage

- **Anomalies (dev):** `cookie_age_seconds=0` in 46.22% rows; `hist_impressions >= 1` for ALL dev rows (zero rows with hist_impressions=0), so "100% of zero-age rows have stored history" is trivially true; contrast is the 46.22% zero-age rate itself plus capped `past_30d_clicks=10`, near-uniform category prevalence 15.7%–16.3%, 10 raw missing domains, 2 dev bidded missing `feedback_bid`, constants `country`/`screen_orientation`. (Note: `cookie_history_contradiction` feature = zero-age AND history>0, which equals `cookie_age_zero` given hist_impressions min 1 — redundant; documented, not harmful.)
- **Structural zeros:** non-bidded missing feedback/won/conversion; lost bids conversion=0 100% — never CTR negatives.
- **Leakage checks:** outcome/action fields excluded; user_id unique; first-price `bid>=feedback_bid` agrees with win 99.76%; `cat_shopping` dominant and provenance-flagged; high-cardinality obfuscated inventory IDs need unseen policies.
- **Bias:** historical policy selects bidding/winning; CTR conditional on serving is not causal propensity; selection caveat applies to profit simulation.

## Phase 8 — Hypotheses, statistical safeguards

- H-001 Shopping gap confirmed descriptively (robust across hour/device/auction); provenance open. H-002 user-history numeric weak (AUC ~0.5) supported. H-006 anomalies confirmed descriptively.
- Safeguards: seed-controlled split; no protected peeking; domain-cluster bootstrap planned/applied in Stage 10/11 evaluation (not yet computed in Stage 4 — §9 corrected); descriptive differences treated as hypotheses pending model experiments.

## Phase 9 — Evidence synthesis and Stage 5 boundary

- Supports separate CTR and win-price tracks joined by scenario profit simulation; Shopping/Non-Shopping evaluated separately with/without Shopping; cold-start/sparsity handled explicitly. Recommended Stage 5: fix split definitions, explicit missing/sentinel indicators, exclude IDs/outcomes, separate auction types, safe high-cardinality encoding, reproducible pipelines. Figures: `figures/q1_overview.png`, `figures/q1_shopping.png`.

## Phase 10 — Deliverable matrices

### Findings ledger
| ID | Finding | Effect (evidence) | Supporting analysis | Alternative explanation | Confidence | Reproduction | Decision relevance |
|---|---|---|---|---|---|---|---|
| F-01 | Shopping extreme CTR gap | 53.16% vs 1.10%; 89.79% clicks from 16.30% requests | shopping_diagnostic_dev; 24/24 hrs; device/auction strata | synthetic/leakage artifact; historical serving | high (descriptive), low (provenance) | `eda_summary.json` | must evaluate separately + ablate (Stage 8) |
| F-02 | User-history numerics weak alone | AUC ~0.49–0.52 | feature_target_eda numeric table | nonlinear use in trees; interactions | medium | `feature_target_eda.json` | context+interests baseline |
| F-03 | Inventory concentration | 6,909 domains; ESS 53.8; top10 30.8% clicks | concentration_dev, entity_weighting_dev | domain IDs may encode hidden publisher policy | high | `eda_summary.json` | min-frequency, cold-start, domain bootstrap |
| F-04 | Missingness informative | device missing 47.96% CTR 6.69% vs 10.86% | missingness_signal | missing tied to device class mixture | medium | `feature_target_eda.json` | missing flags |
| F-05 | Structural missingness/labels | 100% non-bidded missing outcomes; lost bid conversion=0 | funnel_dev, integrity_checks_dev | none | high | `eda_summary.json` | served-only CTR label |
| F-06 | Generation anomalies | 46.22% zero cookie age; clicks capped 10; uniform categories | integrity_checks_dev | legitimate one-day cohort? | medium | `eda_summary.json` | keep flags, don't silently clean |
| F-07 | Proxy agreement | first-price bid>=feedback matches win 99.76% | integrity_checks_dev | feedback is exact threshold minus ties/floors | high | `eda_summary.json` | Q4 proxy caveat |
| F-08 | Availability unverified | viewability/session_depth descriptions ambiguous | assignment text | fields are pre-bid exchange estimates | low-medium | ticket | sensitivity ablation; deployment gate |

### Prioritized data decision matrix
| Scope | Evidence | Impact | Action | Severity | Confidence | Dependencies | Owner |
|---|---|---|---|---|---|---|---|
| Shopping provenance | F-01, F-06 | High | Keep feature conditionally; ablate; segment metrics; production provenance audit | high | medium | Stage 6/8/10 | agent:stage06+ / human |
| viewability/session_depth timing | F-08 | High if post-bid | Sensitivity ablation; mark non-deployable until confirmed | high | low-medium | Stage 6/8 | agent:stage08 / business |
| CTR label definition | F-05 | High | Train CTR only on `won_bid==1`; never impute lost/non-bidded clicks | high | high | Stage 5/9 pipeline | agent:stage05 |
| Win-price target proxy | F-07 | High | Restrict Q4 main to FIRST_PRICE+bidded+observed; coverage/pinball + proxy caveat | high | high | Stage 8/10 | agent:stage08 |
| Domain sparsity/cold-start | F-03 | High | Hierarchical fallback + unseen-category policy + inner-dev cold-start | high | high | Stage 8/9 | agent:stage09 |
| Missing/sentinel handling | F-04, F-06 | Medium | Explicit missing flags + train-only imputation; no sentinel-as-zero | medium | high | Stage 5/9 | agent:stage05 |
| Anomaly features | F-06 | Medium | Keep flags, report redundancy; no row deletion | medium | medium | Stage 6/7 | agent:stage06 |
| Protected aggregate exposure | §0 of Stage 3 | Medium | v2 dev-only aggregates; disclosure; Stage 11 human approval | medium | high | Stage 11 gate | human |

### Gap / remediation tickets
| Ticket | Source/issue | Affected decision | Severity | Owner | Required evidence | Proposed resolution | Revalidation condition |
|---|---|---|---|---|---|---|---|
| T-01 | viewability/session_depth pre-bid availability unclear | CTR deployment features | high | business/Stage 6 | field-provenance doc from exchange/owner | mark unverified; ablation; exclude from serving until confirmed | owner confirms request-time availability or ablation shows negligible loss |
| T-02 | user_history/top_categories provenance | Shopping dependence/CTR validity | high | business/Stage 7 | data dictionary + point-in-time pipeline | ablation + segment reporting; fallback no-Shopping model | provenance confirmed or no-Shopping model accepted |
| T-03 | 46.22% cookie age zero, capped clicks, uniform categories | user feature reliability | medium | Stage 7/10 | generation/source explanation | retain flags; avoid over-interpretation; sensitivity | source confirmed or flags shown no material impact |
| T-04 | No revenue/fee/propensity logs | profit evaluation | high | Stage 10/11 + business | logging + authorization | scenario simulation with caveats; future logging table | logging live + shadow/AB validation |
| T-05 | feedback_bid noisy proxy/floors | Q4 coverage interpretation | medium-high | Stage 10/11 | exchange bid-landscape spec | proxy agreement check; coverage/pinball; protected recheck | exchange ground truth available |
| T-06 | Protected aggregate counts seen in v1 | test isolation | medium | human/Stage 11 | v2 dev-only script output | disclosed; sealed split; human approval gate | human accepts disclosure before Stage 11 |

## Revision log
- v1 (2026-12-26): initial; review_id 9 `changes_requested`: availability ticket missing; deliverable matrices missing; filter citation; mixed denominators; untraceable raw count; hash reference; minor wording/hygiene; zero-age contrast; split history; Shopping×device/auction.
- v2 (2026-12-26): added availability ticket + sensitivity routing; added findings ledger, decision matrix, gap tickets; fixed filter citation and denominators; replaced untraceable count with dev n=91,356; corrected hash refs; fixed code hygiene (`device_ctr_dev`, removed dead expression, Timestamp check); clarified zero-age contrast; added split history; added cohort checks; corrected bootstrap planned-vs-applied.
