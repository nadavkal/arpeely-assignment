# Arpeely RTB Home Assignment — Technical Report

**Prepared:** independent submission package for the Arpeely Senior Data Scientist home assignment (Q1–Q4 + bonus).
**Deliverables:** `Arpeely_Home_Assignment.ipynb` (single executable notebook with core implementations), this report, `SUMMARY.md` (concise exercise summary), `REPORT.html`, `docs/bonus_ecosystem.md`, reproducible code in `src/arpeely/` and `scripts/`, results in `results/`, figures in `figures/`. Internal process/audit records are kept separate in `MDLC_ASSESSMENT.md` and `docs/`.

**Data-sharing notice:** the GitHub repository `github.com/nadavkal/arpeely-assignment` is currently public and contains company-provided assignment files plus company-derived aggregate results/predictions. Before sharing or submitting, make the repository private or remove/sanitize company-derived artifacts; see §9.

**Headline:** On this one-day sample, CTR is mainly a Shopping-interest signal (with unverified provenance), while Q4 is an inventory-support problem: empirical quantiles hit the coverage target on supported inventory and collapse to the global threshold on unseen domains. The corrected profit replay is a scenario model of that trade-off, not a production forecast.

## 1. Executive summary

- **Data:** 249,232 ad requests (one UTC day, 2021-02-01), 27 columns, 8,636 domains including missing-domain sentinel; dev split only: 98,836 bidded, 36,928 wins, 3,360 clicks (protected 20% unseen-domain holdout scored once from frozen artifacts; earlier full-file aggregate exposure disclosed in `docs/stages/03_data_discovery.md` §0). Outcomes exist only for bidded/won rows; lost bids have structural zero clicks and are never treated as CTR negatives.
- **CTR (Q1–Q3):** development temporal confirmation ROC-AUC ~0.95, AP ~0.70–0.73. Logistic regression, CatBoost and a project-specific Vowpal Wabbit adapter were run. LR+CatBoost blend had best validation log loss (0.1543) and temporal AP (0.7247). Calibration is good overall (temporal ECE 0.009–0.016) but Shopping is miscalibrated (blend Shopping ECE 0.0587). **Dev-only challenger:** per-segment recency-weighted isotonic calibration fit on dev_val plus a Non-Shopping threshold achieves dev_temporal AP 0.7247, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268 (overall F1 0.615 vs 0.704 global); paired blend−LR AP difference +0.0205, domain-bootstrap 95% CI [0.0065, 0.0385].
- **Model choice and production framing:** prefer the **LR architecture** over the blend (protected AP 0.6912 vs 0.6889, ECE 0.0054 vs 0.0073, AP difference unresolved, one model, lower latency/drift surface). However, the frozen LR's **full-feature configuration is not production-verified**: it depends on Shopping/user-history features with unverified provenance and viewability/session-depth fields with unverified pre-bid timing. A **conservative baseline** using only verified request-time fields (request-table context + cookie-age transforms; excludes user-history-derived features, viewability/session-depth and all outcome/ID fields) reaches dev_temporal AP 0.2032, ROC-AUC 0.7101, ECE 0.0148, F1 0.2839 (`results/verified_prebid_baseline.json`). The large gap vs combined AP 0.7043 shows most lift depends on provenance/timing-unverified inputs. Deploy the LR architecture only after those inputs are verified; until then use the conservative baseline. Add the blend only with fresh-data evidence.
- **Local benchmark scope:** numbers below are **batch throughput** on 2,000 rows (rows/second), not single-request production latency or an SLA. Frozen protected calibration/threshold results unchanged (blend Shopping ECE 0.0617, Non-Shopping recall 0).
- **Shopping (Q2):** extreme disparity (dev CTR 53.16% vs 1.10%; 89.8% of clicks from 16.3% of requests; higher in 24/24 hours; ~48× even inside 535 mixed domains). Provenance is unverified and the pattern is suspicious for leakage/outcome-correlated generation; ablating Shopping+interest_count drops combined LR temporal AP 0.7046→0.4084. Shopping-only LR reaches AP 0.5126 but its within-Shopping AP 0.5561 equals prevalence 0.5561 (zero lift); adding history/inventory improves (0.5579/0.6605; both 0.6675). No-Shopping ablation still gives positive lift from history/non-Shopping interests over context-only (AP 0.235→0.415, bootstrap +0.180 [0.144, 0.216]).
- **Feature selection (Q3):** found linear identity `interest_count = sum(cat_*)`: dropping only `cat_shopping` leaves AP 0.7086 because LR reconstructs it; dropping both drops AP to 0.4084. Inventory IDs/device-geo-browser/timing matter; cookie/history/other-interest single-group drops are near-neutral; smoothing prior and explicit Shopping interactions do not materially improve temporal AP/log loss. Top-10 coefficient share 92.5%, early/late coefficient correlation 0.953, unseen temporal categories concentrated in postal_code (21.0%), ad_slot (12.2%) and url (10.4%).
- **Evaluation (Q4):** warm near-future val AP 0.6635, temporal AP 0.7046, cold unseen-domain AP 0.6556 (range 0.554–0.758); dev_temporal reused across trials (selection optimism). Refit train+val raw temporal ECE 0.0050/AP 0.7143; applying a stale pre-refit isotonic calibrator worsens ECE to 0.0108.
- **Business/value (Q5):** raw models under-predict temporal clicks by ~7–14% (LR 551.8 expected vs 596 observed, ECE 0.0092; segment-calibrated 625.2, ECE 0.0063). Break-even click probability for fixed bid b CPM is `b/(1000R)` ($2 CPM at R=$1 → 0.002), far below F1 thresholds (~0.11–0.335); judge bids by expected surplus and calibration, not F1 alone.
- **Q4 win-price:** hierarchical empirical quantile (slot→url→domain→global, min support 20) hits temporal q=0.8 coverage 0.8001/pinball 1.594 vs global 0.8150/2.137 and LightGBM 0.7500/1.491 (undercovers). Dev challenger support-shrunk hierarchy (min_support 5, k=5) temporal coverage 0.8008/pinball 1.456, supported per-slot coverage 0.797/gap 0.082; unseen-domain cold-start remains unstable. Support bins: domain unseen coverage 0.439 (n=57), 1–4 0.568, 5–19 0.658; slot unseen 0.761. Empirical quantiles monotone; the multi-q LightGBM audit refit violates monotonicity on 4.5–9.5% of rows. Frozen protected coverage 0.7659 hierarchical/global and 0.7398 LightGBM.
- **Corrected expected-profit simulation:** fixed a 1000× CPM/USD unit error in `replay_profit`. Corrected dev R=$1/click per 1,000 eligible rows from preserved predictions (`scripts/correct_dev_profit.py`, original aggregate kept in `results/legacy/profit_simulation_original_units.csv`): global_q80 $42.47 (ROI 16.32×), hierarchy $42.00 (12.20×), LightGBM $40.51 (12.94×), fixed_1.0 $21.55 (50.25×), fixed_2.0 $33.73 (26.74×), value-aware grid $46.94 (23.42×). Corrected protected R=$1: global/hier $46.06 (gross $48.66, spend $2.60, win 0.766, ROI 18.69×), LightGBM $42.65 (15.31×), fixed_1.0 $22.43 (56.18×), fixed_2.0 $36.69 (31.08×). Original protected artifact preserved and hash-pinned; corrected aggregates in `protected_profit_simulation_corrected.csv`. Break-even click value $0.0117–$0.0819; scenario evidence only.
- **Policy replay audit:** replay uses only 14,744/29,439 temporal requests (50.08%, first-price participated threshold rows); temporal bidded share 54.8%. Model expected clicks match observed on historical wins (ratio 0.9925), but candidate-bid counterfactuals assume no bid effect on CTR, valid threshold proxy and no participation selection bias. No causal/profitability claim; propose propensity-logged shadow/randomized online exploration.
- **Production benchmark (local batch throughput, no deployment):** batch throughput rows/s on 2,000 dev rows, **not** per-request serving latency: LR CTR ~32.7k rows/s (0.85 MB), CatBoost ~20.2k rows/s (13.8 MB), VW CLI-subprocess adapter ~2.65k rows/s (0.47 MB), LightGBM price ~15.6k rows/s (4.75 MB), hierarchical price ~109.5k rows/s (0.073 MB). LR cheapest CTR retrain; hierarchy fastest price; VW needs in-process/daemon scorer before latency measurement.
- **Protected test (scored once from frozen artifacts):** 52,976 rows; 25,316 bidded; 9,634 wins; 1,008 clicks (10.46% CTR); frozen hashes 6/6, CatBoost trees 200. CTR: LR AUC 0.9477/AP 0.6912/LL 0.1481/ECE 0.0054; CatBoost 0.9434/0.6637/0.1495/0.0066; VW 0.9435/0.6688/0.1532/0.0090; blend 0.9470/0.6889/0.1480/0.0073; constant AP 0.1046; paired AP CIs cross 0. Shopping 1,575 wins/913 clicks (57.97% CTR; blend AP 0.7292, ECE 0.0617); Non-Shopping 8,059 wins/95 clicks (1.18%; blend AP 0.0282, ECE 0.0037); frozen global thresholds give Non-Shopping recall 0. Q4 hierarchical=global on unseen domains coverage 0.7659/pinball 2.1775; LightGBM 0.7398/1.9846. **Post-hoc authorized revalidation:** dev challenger did not transfer (protected blend AP 0.6887, overall ECE 0.0105, Shopping ECE 0.0708, Non-Shopping recall 0.021); Q3 no-Shopping lift transferred (AP 0.197→0.434, bootstrap +0.234 [0.196, 0.266]); Q4 shrunk hierarchy still collapsed to global (0.7659). Original artifacts unchanged. **Held-out gates:** protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain formally unmet for honest dev-selected candidates; dev diagnostics give finite-sample Shopping ECE floor mean ~0.029 at n=1,575 and Q4 222-domain coverage SD ~0.028; fresh unseen-domain data required.

## 1b. Evaluation integrity: three distinct evaluation layers

The original frozen evaluation, development-only challenger, and authorized post-hoc protected revalidation are separate. No threshold or model was tuned on protected rows, and no further protected evaluation is performed.

| Layer | Fitted models / inputs | Calibration and threshold selection | Scope reported | Result |
|---|---|---|---|---|
| **A. Original frozen evaluation** | Finalists refit on `dev_train+dev_val`; raw blend probabilities; Q4 frozen train+val models | No calibrator; global thresholds selected on `dev_val` using train-fit selection models (blend threshold 0.1105), transferred unchanged | Unseen-domain protected holdout, scored once from frozen artifacts; artifacts hash-pinned | LR AP 0.6912 / ECE 0.0054; blend AP 0.6889 / ECE 0.0073; blend Shopping ECE 0.0617; Non-Shopping recall 0; Q4 coverage 0.7659 / 0.7398 |
| **B. Development-only challenger** | Selection-time train-fit LR/CatBoost blend predictions saved in `results/ctr_predictions_val.csv` / `ctr_predictions_temporal.csv` | Per-segment recency-weighted isotonic calibration fit on `dev_val`; thresholds selected on calibrated `dev_val`: Shopping (global max-F1) **0.3350**, Non-Shopping **0.0465** | `dev_temporal` only (protected rows never loaded) | AP 0.7247, ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268, F1 0.615 |
| **C. Post-hoc protected revalidation (authorized)** | Frozen train+val-refit finalist predictions on `dev_val` (different score distribution from layer B) | Same method, refit on **finalist** `dev_val` predictions: segment isotonic calibrator refit; thresholds selected on calibrated finalist `dev_val`: Shopping **0.3905**, Non-Shopping **0.1616** | Spent protected holdout scored separately; original frozen files untouched | AP 0.6887, overall ECE 0.0105, Shopping ECE 0.0708, Non-Shopping recall 0.021; Q4 shrunk hierarchy still collapses to global 0.7659 |

**Why the challenger thresholds differ (0.3350/0.0465 vs 0.3905/0.1616):** layer B selects thresholds from train-fit blend predictions, whereas layer C refits the same segment isotonic calibrator on train+val-refit finalist predictions; the changed base-model calibration shifts the isotonic mapping and calibrated probability scale, so max-F1 operating thresholds change even though both are chosen entirely on `dev_val`. Layer C was configured from development data before touching protected rows; it was not tuned on protected results. Layer A remains the original frozen evaluation; layer C is a separate diagnostic revalidation on an already-spent holdout (`results/protected_challenger_metrics.json`, `scripts/evaluate_protected_challenger.py`).

## 2. Data and EDA (Q1/Q3)

Raw integrity SHA-256 `7a435eaebbc957385e0bc2b9f0198f7215cfb3c837098bb313b5ea05e408c43c`; 249,232 rows × 27 cols; 249,232 unique user IDs; 8,635 non-null domains + 10 missing sentinel = 8,636. `country=US`, `screen_orientation=UNKNOWN_ORIENTATION` constant; 2 bidded rows missing `feedback_bid`.

Dev funnel (196,256 requests): 98,836 bidded (50.36%) → 36,928 wins (37.36% of bidded) → 3,360 clicks (9.10% CTR given win). Auction: FIRST_PRICE 178,562 requests/30,082 wins/CTR 8.55%; SECOND_PRICE 17,694/6,846/11.51% (separate mechanics).

Anomalies: 46.22% dev cookie_age_seconds=0 with positive history; contradiction flag similar CTR (8.84% vs 9.36%); past_30d_clicks capped at 10 (0.94% wins); category prevalences near uniform 15.7–16.3%; device brand/model missing 47.96% with lower CTR (6.69% vs 10.86%); viewability -1 sentinel 6.46%, session_depth -1 58.17%; first-price `bid >= feedback_bid` agrees with win 99.76%.

Inventory concentration: 6,909 dev domains (top10 28.5% requests), 34,851 URLs, 26,835 slots; 56,177 url-slot pairs (77.9% singletons; 1,318 with ≥20 requests). Splits: deterministic 20% unseen-domain protected holdout (1,727 domains, 52,976 rows, seed 42), remaining domains chronological 70/15/15: dev_train 137,379 (24,708 wins), dev_val 29,438 (5,810), dev_temporal 29,439 (6,410).

## 3. Q1 — CTR prediction

Pre-bid features: parsed user history (impressions, clicks, raw/smoothed CTR with fixed prior, recency, activity, interest count, 12 category flags), cookie-age transforms/contradiction flag, cleaned viewability/session depth with flags, hour sin/cos, wifi, geo presence flags, browser/OS families, inventory categoricals, device/language/geo/auction type. Excluded: bid, won_bid, feedback_bid, conversion, bidded, user_id, raw time, top_categories, constants.

Feature-set ablation (dev_val selection; dev_temporal confirmation 6,410 wins/596 clicks):

| Feature set | val log loss | temporal AP | temporal AUC | temporal F1 |
|---|---|---|---|---|
| combined + raw UA (α=10) | 0.1552 | 0.7196 | 0.9498 | 0.7050 |
| combined (α=30) | 0.1559 | 0.7043 | 0.9471 | 0.7033 |
| minus Shopping (α=5, also drops interest_count) | 0.2457 | 0.4148 | 0.8334 | 0.4245 |
| context only (α=5) | 0.2967 | 0.2350 | 0.7287 | 0.2972 |
| minus all interests (α=5) | 0.2967 | 0.2342 | 0.7273 | 0.2936 |
| user numeric only (α=5) | 0.3203 | 0.1078 | 0.5389 | 0.1693 |

Model families (combined; threshold selected on dev_val by F1):

| Model | val log loss | val AP | temporal AUC | temporal AP | temporal log loss | temporal ECE | temporal F1 |
|---|---|---|---|---|---|---|---|
| Logistic regression (α=30) | 0.1559 | 0.6625 | 0.9471 | 0.7043 | 0.1410 | 0.0092 | 0.7033 |
| CatBoost (depth 6, lr .05, 200 trees) | 0.1580 | 0.6907 | 0.9496 | 0.7155 | 0.1427 | 0.0113 | 0.7018 |
| VW FTRL adapter | 0.1614 | 0.6571 | 0.9494 | 0.7012 | 0.1442 | 0.0159 | 0.7019 |
| Blend LR+CatBoost | 0.1543 | 0.6940 | 0.9505 | 0.7247 | 0.1393 | 0.0105 | 0.7041 |

Frozen finalists temporal: LR AUC 0.9491/AP 0.7143/LL 0.1378/F1 0.7018; CatBoost 0.9515/0.7277/0.1350/0.7270; VW 0.9516/0.7117/0.1374/0.7198; blend 0.9521/0.7346/0.1348/0.7036. Q4 frozen temporal (n=14,744): hierarchical q80 coverage 0.8043/pinball 1.5315; LightGBM 0.7808/1.4892. Uncertainty: temporal domain-bootstrap blend AP 0.7269 [0.6684, 0.7896]; CatBoost 0.7175 [0.6597, 0.7868]; paired blend−CatBoost AP +0.0094 [−0.0018, +0.0204]. Rolling-origin CatBoost mean LL 0.1317; blend 0.1326; LR α10 0.1350. Backward elimination exploratory best val LL 0.15384 vs 0.15573 baseline; finalists remain pre-registered combined config.

VW adapter: `src/arpeely/vw_adapter.py`; namespaces u/i/c/d/t, train-fitted scaling/median imputation, `--hash all` bit 22, interactions via `-q`/`--cubic`, FTRL α0.02 β0.5, L2 0.0001, 10 passes, no interactions best on val, class importance weights + prior correction.

Calibration: raw temporal ECE 0.009–0.016; isotonic on dev_val reduces ECE to 0.006–0.008. Dev challenger segment isotonic (4h recency weights) + Shopping global threshold 0.3350 and Non-Shopping 0.0465 achieves dev_temporal AP 0.7247, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping ECE 0.0057, recall 0.268 (15 TP/256 FP/41 FN), overall F1 0.615. Post-hoc protected revalidation refits the same method on finalist `dev_val` predictions, yielding thresholds 0.3905/0.1616, and did not reproduce the gain on protected (overall ECE 0.0105, Shopping 0.0708, recall 0.021); configurations and threshold differences are reconciled in §1b. Error analysis blend temporal thr 0.1105: TP 539/FP 396/FN 57/TN 5,418; Shopping recall 99.8%, Non-Shopping 0. Negative control shuffled labels temporal AUC 0.4495/AP 0.0800.

## 4. Q2 — Shopping vs Non-Shopping and segmentation

- Dev wins Shopping 5,675 wins/3,017 clicks (53.16%) vs absent 31,253/343 (1.10%); 24/24 hours; requests 16.30%, clicks 89.79%; participation 33.3% vs 53.7%, win-given-bid 53.3% vs 35.4%.
- Shopping audit: temporal CTR 55.61% vs 1.03% (54.0×); 535 mixed domains share Shopping CTR 53.18% vs 1.11%; hourly ratio 31.8–148.5×. Provenance unverified; treat as provenance-risk feature.
- Ablation: `combined_minus_shopping` AP 0.4084 (also drops interest_count) vs combined 0.7046; dropping only `cat_shopping` leaves AP 0.7086 due to `interest_count = sum(cat_*)` linear reconstruction. Ablation models: shopping_only AP 0.5126/Shopping AP 0.5561/ECE 0.0402; shopping+history 0.5579; shopping+inventory 0.6605; both 0.6675; history_only 0.1068; inventory_only 0.1763; context_only 0.1559. History+non-Shopping interests still lift no-Shopping temporal AP 0.235→0.415 (bootstrap +0.180 [0.144, 0.216]).
- Shared vs specialist: Shopping shared blend AP 0.7674/F1 0.7093 vs separate CatBoost 0.7396/0.6951; Non-Shopping shared CatBoost AP 0.0517/F1 0.1183 vs specialists 0.016–0.022/0.029–0.035. Keep shared + segment calibration/slices.
- Class weighting Non-Shopping LR weights 1/3/10/30/91: temporal F1 peaks w=3 (0.0782 vs 0.0354; AP ~0.0248 vs 0.0222); no CatBoost/VW gain; finalists unweighted/raw.

## 5. Q3 — User data / feature hypotheses

User-history JSON features; numeric history alone weak (AP 0.1078); multi-hot interests + inventory/context dominate. EDA anomalies raise synthetic/misjoined history concern; flags retained. Missingness informative (device brand/model 47.96% missing, lower CTR). Recommended future: repeated-user panel, recency/decay weighting, point-in-time category validation, propensity logging. Feature-selection audit details in §1/issues; smoothing grid changes AP ≤0.0009; explicit interactions no gain; top-10 coefficient share 92.5%; unseen categories high for postal_code/ad_slot/url.

## 6. Q4 — Bid to win X% for every url/ad_slot

Target `feedback_bid` on FIRST_PRICE + bidded=1 + observed rows (dev train 62,653/val 13,959/temporal 14,744); noisy censored threshold proxy (99.75–99.76% agreement), selected on participation; second-price reported separately (temporal 1,390 threshold rows, 1,300 wins, 170 clicks).

Temporal q=0.8:

| Method | coverage | gap | pinball | mean bid |
|---|---|---|---|---|
| fixed 1.0 | 0.4375 | -0.3625 | 2.4564 | 1.00 |
| fixed 2.0 | 0.6550 | -0.1450 | 2.2114 | 2.00 |
| fixed 5.0 | 0.8983 | +0.0983 | 2.2350 | 5.00 |
| global q80 | 0.8150 | +0.0150 | 2.1366 | 3.40 |
| domain q80 | 0.8005 | +0.0005 | 1.6185 | 4.73 |
| url_slot q80 | 0.8007 | +0.0007 | 1.6352 | 4.51 |
| hierarchical q80 | 0.8001 | +0.0001 | 1.5940 | 4.75 |
| LightGBM quantile q80 | 0.7500 | -0.0500 | 1.4910 | 4.58 |

Support/cold-start diagnostics: hierarchical temporal coverage by domain support unseen 0.439 (n=57, pinball 39.74), 1–4 0.568, 5–19 0.658, 20–99 0.848, 100+ 0.805; by slot support unseen 0.761, 1–4 0.788, 5–19 0.819, 20–99 0.821, 100+ 0.800. Per-slot coverage spread large (SD 0.38–0.40 for low-support/unseen; 7–66 slots within 0.05 per bucket). Quantile monotonicity: empirical methods 0 violations; the LightGBM audit refit has 4.55%/9.49%/8.42% violations for q0.5→0.7/0.7→0.8/0.8→0.9 (max $43.19; q80 coverage 0.754/pinball 1.405), while the canonical single-q fit has q80 coverage 0.750/pinball 1.491. Shrinkage grid 18 configs val coverage 0.775–0.789, temporal 0.796–0.805; inner-dev unseen 5-seed ranges global 0.735–0.856, LightGBM 0.729–0.851, conformal 0.722–0.890. Dev challenger min_support 5, k=5: temporal 0.8008/pinball 1.456, supported per-slot 0.797/gap 0.082. No stable cold-start fix; treat unseen/low-support inventory separately (buffer/lower q/no-bid) and recalibrate on fresh data.

## 7. Expected-profit simulation and decision framework

Correct formula: per-row expected surplus `win × (p_click × R − bid/1000)` USD; report `1000 × mean(...)` per 1,000 eligible rows. Earlier code 1000× too large; corrected and protected aggregates deterministically rescaled. R scenarios $0.50/$1/$2. At R=$1:

- dev from preserved predictions: fixed_0.5 $11.42 (ROI 85.23×), fixed_1.0 $21.55 (50.25×), fixed_2.0 $33.73 (26.74×), global_q80 $42.47 (16.32×), domain_q80 $41.69 (12.20×), hierarchy $42.00 (12.20×), LightGBM $40.51 (12.94×), value-aware grid $46.94 (23.42×).
- protected corrected: global/hier $46.06 (18.69×), LightGBM $42.65 (15.31×), fixed_1.0 $22.43 (56.18×), fixed_2.0 $36.69 (31.08×).
- break-even click value $0.0117–$0.0819 across dev policies; economics depend on R; no observed revenue/fees/budgets. Policy replay audit shows selection bias/counterfactual assumptions; only 50.1% of temporal requests replayed. Recommend propensity-logged controlled online tests.

## 8. Bonus — multi-bidder ecosystem design

Full design in `docs/bonus_ecosystem.md`: shared point-in-time versioned feature service; specialist bidders (CTR/value/win-price/cold-start/no-bid) returning calibrated candidate bids; single router/arbiter enforcing one eligible bid per auction, dedupe, reserve/floor checks, expected-surplus objective with pacing shadow price and separate first/second-price paths; budget ledger with atomic reservations and probabilistic throttling; exploration controller with stratified randomized/shadow policies, propensity logging, IPS/SNIPS/doubly robust OPE, overlap/ESS checks, switchback for interference; decision/outcome logging schema; monitoring (calibration by segment/support, coverage, spend/ROI, latency, drift, propensity balance); rollback (version pinning, canary ramp, guardrail alerts, kill switch, replayable logs). Design only, no empirical claim.

## 9. Limitations, remediation and submission readiness

- Scientific noting and corrections: profit replay units fixed and verified; Shopping provenance, feature collinearity, calibration transfer, pricing cold-start, policy-replay selection bias and partial verification limits documented in `docs/remediation_issue_log.md` (internal process/MDLC records kept separate in `MDLC_ASSESSMENT.md` and `docs/mdlc_missed_error_review.md`).
- One-day single-table data; no repeated-user panel, creative/advertiser, revenue/cost/fees, budgets, or randomized propensities. CTR labels only on served wins. `feedback_bid` noisy/censored proxy. Shopping provenance/leakage unresolved; viewability/session_depth pre-bid availability unverified; user_history availability assumed with unverified provenance. Data anomalies may be synthetic/misjoined history. Protected test is unseen-domain cold-start, not i.i.d. Single split/seed for finalists; dev_temporal reused across trials (mild optimism).
- **Held-out gate closure (2026-12-26):** protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain UNMET for honest dev-selected candidates; protected AP ≥0.70 or paired CI >0 over LR not met for valid dev-selected finalists; Non-Shopping recall >0 only via post-hoc dev-segment threshold with precision 0.044 (2 TP/43 FP). Fresh unseen-domain data required; further protected tuning stopped.
- **Repository visibility / company data:** remote `https://github.com/nadavkal/arpeely-assignment` is **PUBLIC**. Raw `data/` is gitignored, but tracked files include the company assignment PDF, company-derived aggregates, prediction CSVs and model artifacts. Before sharing the submission, switch the repository to private or remove/sanitize company-derived files; do not redistribute the raw dataset or company data.
- **Submission readiness:** ready as an honest offline submission package with corrected profit accounting, reconciled evaluation layers, reproducible notebook/HTML/report, tested code and explicit limitations. Not production-ready; no unqualified profit or win-rate claims.

## 10. Reproducibility

Environment `.venv` (Python 3.12; pandas, numpy, matplotlib, scikit-learn, nbformat, nbclient, Joblib, CatBoost, LightGBM, Vowpal Wabbit 9.11.9, MLflow 3.19.0, AIE-MDLC editable). Run order:
1. `python scripts/prepare_and_eda.py`
2. `python scripts/run_ctr_experiments.py`
3. `python scripts/run_ctr_analysis.py`
4. `python scripts/run_price_and_profit.py` (refuses to overwrite preserved development artifacts unless `ARPEELY_ALLOW_HISTORY_OVERWRITE=1`; use `scripts/correct_dev_profit.py` for the deterministic correction)
5. `python scripts/fit_finalists.py`
6. `python scripts/verify_finalists.py`
7. `python scripts/run_challenger_experiments.py`
8. `python scripts/extended_shopping_feature_audit.py`
9. `python scripts/extended_evaluation_policy_audit.py`
10. `python scripts/extended_pricing_audit.py`
11. `python scripts/business_value_audit.py`
12. `python scripts/production_benchmark.py`
13. `python scripts/verified_prebid_baseline.py` (dev-only verified request-time LR baseline)
14. `python scripts/correct_dev_profit.py` (deterministic scaling of preserved dev aggregates; no refit)
15. `python scripts/correct_protected_profit.py` (deterministic from saved protected aggregates; does not rescore protected rows)
16. `python scripts/make_business_figure.py`
17. `python scripts/build_assignment_summary.py`
18. `python scripts/build_notebook.py`
19. `python scripts/verify_business_semantics.py`
20. `python scripts/check_summary_reconciliation.py`
Protected evaluation was executed once from frozen artifacts (do not rerun): `python scripts/evaluate_protected.py`. Post-hoc protected revalidation was a separate authorized run (do not rerun): `python scripts/evaluate_protected_challenger.py`. Notebook auto-locates project root, contains core implementations live (split assignment/funnel, user-history parser, LR pipeline and feature-set selection, empirical quantile/hierarchical fallback/metrics, corrected profit replay), and labels saved-result cells; §8 displays saved frozen evaluation summaries without rescoring protected rows; the embedded standalone snapshot includes 23 tables/4 figures and works outside the repo when only the notebook is present (44 cells, 0 errors standalone). Tests: `python -m pytest tests/test_data_pipeline.py -q` (results in `results/pytest_output.txt`). Protected artifact hashes pinned in `results/protected_artifact_hashes.json`; post-hoc revalidation `results/protected_challenger_metrics.json`; domain-shift diagnostics `results/domain_shift_diagnostics.json`. Tracking: `.mdlc/mlflow/mlruns`.
