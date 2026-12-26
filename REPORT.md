# Arpeely RTB Home Assignment — Technical Report

**Author:** independent ML research project (AIE-MDLC Stages 1–11; Stages 12–15 out of scope)
**Deliverables:** `Arpeely_Home_Assignment.ipynb` (executable notebook), this report, `SUMMARY.md` (concise summary), `MDLC_ASSESSMENT.md`, reproducible code in `src/arpeely/` and `scripts/`, results in `results/`, figures in `figures/`, frozen finalists in `models/`.

**Headline:** On this one-day sample, CTR is mainly a Shopping-interest signal, while Q4 is an inventory-support problem: empirical quantiles hit the coverage target on supported inventory and collapse to the global threshold on unseen domains. The profit replay is a scenario model of that trade-off, not a production forecast.

## 1. Executive summary

- **Data:** 249,232 ad requests (one UTC day, 2021-02-01), 27 columns, 8,636 domains including missing-domain sentinel; dev split only: 98,836 bidded, 36,928 wins, 3,360 clicks (protected 20% unseen-domain holdout sealed until Stage 11 human approval; earlier full-file aggregate exposure disclosed in `docs/stages/03_data_discovery.md` §0). Structural missingness: outcomes exist only for bidded/won rows; lost bids have structural zero clicks, never treated as CTR negatives.
- **CTR (Q1–Q3):** strong predictive performance on development temporal confirmation (ROC-AUC ~0.95, AP ~0.70–0.73). Logistic regression, CatBoost, and a project-specific Vowpal Wabbit adapter (namespaces, hashing, FTRL, L2, interactions grid, class weights) were run. LR+CatBoost blend had best validation log loss (0.1543) and best temporal AP (0.7247). Calibration is already good overall (temporal ECE 0.009–0.016) but Shopping is miscalibrated (blend Shopping ECE 0.0587). **Dev-only challenger:** per-segment recency-weighted isotonic calibration fit on dev_val plus a Non-Shopping threshold achieves dev_temporal AP 0.7247, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268 (overall F1 0.615 vs 0.704 global). The paired blend−LR AP difference is +0.0205 with domain-bootstrap 95% CI [0.0065, 0.0385]. **Model choice:** start with LR as the baseline—protected AP is slightly higher (0.6912 vs 0.6889), ECE is better (0.0054 vs 0.0073), the AP difference is unresolved, and one model has lower latency and less drift surface; add the blend only if fresh data shows a stable log-loss or calibration gain. Frozen protected calibration/threshold results are unchanged (blend Shopping ECE 0.0617, Non-Shopping recall 0).
- **Shopping vs Non-Shopping:** extreme disparity (dev CTR 53.16% vs 1.10%; 89.8% of clicks from 16.3% of requests; consistent across all 24 hours). Provenance is unverified; a Shopping-only LR already reaches temporal AP 0.513, and ablating Shopping drops the combined LR temporal AP to 0.415. Yet in that no-Shopping ablation, user-history plus non-Shopping interest features add positive lift over context-only (temporal AP 0.235→0.415, paired bootstrap lift +0.180 [0.144, 0.216]). Dedicated specialists did **not** beat shared models on the rare Non-Shopping segment; shared CatBoost had Non-Shopping AP 0.0517 vs 0.016–0.022 for specialists.
- **Class weighting:** helps LR Non-Shopping F1 at selected threshold (weight 3: 0.078 vs 0.035) but not AP/ranking; no material CatBoost/VW gain. Calibrated unweighted probabilities preferred for finalists.
- **Q4 win-price:** hierarchical empirical quantile (slot→url→domain→global, min support 20) hits temporal target coverage at q=0.8 (0.8001) with pinball 1.594 vs global 2.137 and fixed bids 2.21–2.68. **Dev-only challenger:** support-shrunk hierarchy (min_support 5, k=5, selected on dev_val) reaches temporal pooled coverage 0.8008 (gap +0.0008) with pinball 1.456; per-URL-slot: 133 supported slots, coverage 0.797, mean absolute gap 0.082, 52 slots within 0.05, sparse rows coverage 0.804. LightGBM quantile has lower pinball (1.495) but undercovers (0.750); cold-start inner-dev unseen domains remain unstable (5-seed global mean 0.797 range 0.735–0.856; LightGBM conformal mean 0.805 range 0.722–0.890). Frozen protected coverage remains 0.7659 hierarchical/global and 0.7398 LightGBM.
- **Expected-profit simulation:** scenario replay joining CTR × bid/win coverage on dev temporal first-price rows; at R=$1/click hierarchical q80 simulated net surplus 41,997 per 1,000 requests (win 80.0%, ROI 12.2× gross/cost), value-aware LightGBM q-grid 46,940 (win 72.4%). Values are explicitly simulated under assumptions, not measured profit.
- **Protected test (Stage 11, scored once after human approval id 1):** 20% unseen-domain holdout (52,976 rows; 25,316 bidded; 9,634 wins; 1,008 clicks; 10.46% CTR), frozen finalists hashes 6/6, CatBoost `tree_count_=200`, thresholds unchanged. CTR: LR AUC 0.9477/AP 0.6912/LL 0.1481/ECE 0.0054; CatBoost 0.9434/0.6637/0.1495/0.0066; VW 0.9435/0.6688/0.1532/0.0090; blend 0.9470/0.6889/0.1480/0.0073; constant baseline AP 0.1046. Paired domain-bootstrap AP CIs all cross 0 (no winner promoted). Shopping wins 1,575/clicks 913 (57.97% CTR; blend AP 0.7292, ECE 0.0617) vs Non-Shopping wins 8,059/clicks 95 (1.18% CTR; blend AP 0.0282, ECE 0.0037) — frozen global thresholds give Non-Shopping recall 0 (95 FN). Q4: hierarchical equals global on unseen domains (no lookup hit; coverage 0.7659, gap −0.0341, pinball 2.1775); LightGBM coverage 0.7398/gap −0.0602/pinball 1.9846 — both undercover target 0.80. Supported slots (193): global/hier coverage 0.8014 per-slot gap 0.206; LightGBM 0.7626/gap 0.221. Simulated R=$1 profit: global/hier net 46,059.90/1,000 rows (win 77%, ROI 18.69×); LightGBM 42,645.17 (win 74%, ROI 15.31×); fixed 1.0 22,432.59 (ROI 56.18×); fixed 2.0 36,689.31 (ROI 31.08×). **Assessment: offline analysis complete; production use requires fresh-data validation** (cold-start price recalibration, segment calibration/threshold policy, Shopping provenance audit, shadow/online validation). Full: `docs/stages/11_evaluation.md`. **Post-hoc protected revalidation (user-authorized):** dev challenger calibration did not transfer (blend overall ECE 0.0105, Shopping ECE 0.0708, AP 0.6887; Non-Shopping recall 0.021 via segment threshold); Q3 no-Shopping lift transferred positively (protected AP 0.197→0.434, bootstrap +0.234 [0.196, 0.266]); Q4 shrunk hierarchy still collapsed to global (coverage 0.7659). Original Stage 11 artifacts remain unchanged and hash-pinned.

## 2. Data and EDA (Q1/Q3)

Raw integrity: SHA-256 `7a435eaebbc957385e0bc2b9f0198f7215cfb3c837098bb313b5ea05e408c43c`; 249,232 rows × 27 columns; 249,232 unique `user_id`; 8,635 non-null domains + 10 missing mapped to `MISSING` sentinel = 8,636 domains. `country=US` and `screen_orientation=UNKNOWN_ORIENTATION` constant. 2 bidded rows have missing `feedback_bid`.

Development funnel (196,256 requests): 98,836 bidded (50.36%) → 36,928 wins (37.36% of bidded) → 3,360 clicks (9.10% CTR given win). By auction: FIRST_PRICE 178,562 requests, 30,082 wins, CTR 8.55%; SECOND_PRICE 17,694 requests, 6,846 wins, CTR 11.51% (separate win mechanics).

Anomalies/quality: 46.22% of dev rows have `cookie_age_seconds=0`, all with positive stored history; on dev wins the contradiction flag has similar CTR (8.84% vs 9.36%), so it is a provenance warning rather than the Shopping gap driver; `past_30d_clicks` capped at 10 (0.94% of wins at cap); category prevalences near-uniform 15.7%–16.3%; missing `device_brand/model` 47.96% and associated with lower CTR (6.69% vs 10.86%); viewability -1 sentinel 6.46%, session_depth -1 sentinel 58.17% clean missing. First-price `bid >= feedback_bid` agrees with `won_bid==1` 99.76% — threshold proxy is noisy.

Inventory concentration: 6,909 dev domains (top 10 = 28.5% requests), 34,851 URLs, 26,835 slots; (url, ad_slot) 56,177 pairs, 77.9% singletons, 1,318 pairs with ≥20 requests. Cold-start/sparse handling essential.

Splits: deterministic 20% unseen-domain protected holdout (1,727 domains, 52,976 rows, seed 42) sealed before tuning; remaining domains chronological 70/15/15: dev_train 137,379 (24,708 wins), dev_val 29,438 (5,810 wins), dev_temporal 29,439 (6,410 wins). Prep brief's chronological final-15% holdout is treated as exposed/exploratory and not as independent confirmation.

## 3. Q1 — CTR prediction

**Features:** pre-bid only — parsed user history (impressions, clicks, raw/smoothed CTR with fixed prior, recency, activity, interest count, 12 category multi-hot), cookie-age transforms + contradiction flag, viewability/session-depth clean values + missing flags, hour sin/cos, wifi, geo presence flags, browser/OS families from UA, inventory categoricals (domain/url/ad_slot/publisher_properties), device/language/geo/auction type. Excluded: `bid`, `won_bid`, `feedback_bid`, `conversion`, `bidded`, `user_id`, raw time, constants. Raw UA tested as optional only.

**Feature-set ablation (LR best by dev_val; dev_temporal confirmation, 6,410 wins / 596 clicks):**

| Feature set | val log loss | temporal AP | temporal AUC | temporal F1 |
|---|---|---|---|---|
| combined + raw UA (α=10) | 0.1552 | 0.7196 | 0.9498 | 0.7050 |
| combined (α=30) | 0.1559 | 0.7043 | 0.9471 | 0.7033 |
| minus Shopping (α=5) | 0.2457 | 0.4148 | 0.8334 | 0.4245 |
| context only (α=5) | 0.2967 | 0.2350 | 0.7287 | 0.2972 |
| minus all interests (α=5) | 0.2967 | 0.2342 | 0.7273 | 0.2936 |
| user numeric only (α=5) | 0.3203 | 0.1078 | 0.5389 | 0.1693 |

User-history numerics alone are weak; context dominates; Shopping presence drives most ranking; raw UA adds negligible value and was not selected.

**Model families on combined features (threshold selected on dev_val by F1):**

| Model | val log loss | val AP | temporal AUC | temporal AP | temporal log loss | temporal ECE | temporal F1 |
|---|---|---|---|---|---|---|---|
| Logistic regression (α=30) | 0.1559 | 0.6625 | 0.9471 | 0.7043 | 0.1410 | 0.0092 | 0.7033 |
| CatBoost (depth 6, lr .05; selected best iter 200, frozen at 200 trees) | 0.1580 | 0.6907 | 0.9496 | 0.7155 | 0.1427 | 0.0113 | 0.7018 |
| Vowpal Wabbit FTRL adapter | 0.1614 | 0.6571 | 0.9494 | 0.7012 | 0.1442 | 0.0159 | 0.7019 |
| Blend LR+CatBoost | 0.1543 | 0.6940 | 0.9505 | 0.7247 | 0.1393 | 0.0105 | 0.7041 |

**Frozen finalist temporal verification** (refit on dev_train+dev_val, untuned, scored on dev_temporal; `results/finalists_verification.md`, hashes 6/6 match `models/finalists_meta.json`): LR ROC-AUC 0.9491 / AP 0.7143 / LL 0.1378 / F1 0.7018; CatBoost 0.9515 / 0.7277 / 0.1350 / 0.7270 (200 trees); VW 0.9516 / 0.7117 / 0.1374 / 0.7198; blend 0.9521 / 0.7346 / 0.1348 / 0.7036. Q4 frozen temporal (n=14,744): hierarchical q80 coverage 0.8043 / pinball 1.5315; LightGBM q80 coverage 0.7808 / pinball 1.4892. Uncertainty: temporal domain-bootstrap blend AP 0.7269 [0.6684, 0.7896], CatBoost 0.7175 [0.6597, 0.7868]; paired blend−CatBoost AP +0.0094 [−0.0018, +0.0204], LL −0.0031 [−0.0081, +0.0009] — margins noise-scale, pragmatic tie-break toward blend. Rolling-origin folds (3 expanding): CatBoost best mean LL 0.1317; blend 0.1326; LR α10 0.1350. Group-level backward elimination (exploratory only): best checkpoint val LL 0.15384 vs baseline 0.15573, cookie removal rejected 3× (patience 3), no recovery readd improved; finalists remain pre-registered combined config.

**Vowpal Wabbit adapter:** `src/arpeely/vw_adapter.py`; feature namespaces `u` (user numerics), `i` (interest multi-hot), `c` (context numerics), `d` (inventory categoricals), `t` (device/geo/lang/browser/OS/auction), train-fitted numeric scaling/median imputation, `--hash all` bit precision 22, interactions via `-q`/`--cubic`, `--ftrl --ftrl_alpha --ftrl_beta`, L1/L2, multi-pass, {-1,+1} logistic labels with positive-class importance weights and prior correction. Tuning: FTRL α0.02 β0.5, L2 0.0001, 10 passes, no interactions best on val (earlier defaults produced poor calibration/log loss 0.64–1.78; fixed and documented). VW remains a diverse competitive family but not best alone.

**Calibration:** raw temporal ECE 0.009–0.016; isotonic fit on dev_val reduces ECE to 0.006–0.008 and slight log-loss gain (blend 0.1393→0.1374) with F1 stable. Thresholds chosen on dev_val only. The dev-only challenger (`scripts/run_challenger_experiments.py`) fits per-segment isotonic calibration on dev_val with 4-hour recency weights toward the end of validation, then sets Shopping at the global max-F1 threshold (0.3350) and Non-Shopping at its own max-F1 threshold (0.0465). On dev_temporal this gives AP 0.7247, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping ECE 0.0057, and Non-Shopping recall 0.268 (15 TP / 256 FP / 41 FN), at the cost of lower overall F1 (0.615 vs 0.704 global). This is development-only evidence. Post-hoc protected revalidation (user-authorized, separate from frozen Stage 11 artifacts) did not reproduce the calibration gain: overall ECE 0.0105, Shopping ECE 0.0708, AP 0.6887, Non-Shopping recall 0.021 (2 TP / 43 FP / 93 FN); see `results/protected_challenger_metrics.json`.

**Error analysis (blend, temporal threshold 0.1105):** TP 539, FP 396, FN 57, TN 5,418, F1 0.704. Shopping: TP 539/FP 396/FN 1, recall 99.8%, precision 57.6%; Non-Shopping: TP 0/FN 56, threshold never fires (0 recall) — operating threshold for rare segment needs separate cost-sensitive policy, not a single global threshold.

**Negative control:** shuffled train labels (seed 42) → temporal AUC 0.4495, AP 0.0800 (chance), confirming no target leakage.

## 4. Q2 — Shopping vs Non-Shopping and segmentation

- Dev wins Shopping-present 5,675 wins / 3,017 clicks (53.16% CTR); absent 31,253 wins / 343 clicks (1.10%). Shopping exceeds Non-Shopping in 24/24 hours. Requests 16.30% Shopping; clicks 89.79% from Shopping. Participation 33.3% vs 53.7%; win-given-bid 53.3% vs 35.4%.
- **Ablation:** removing Shopping features drops temporal AP from 0.7043 to 0.4148 — the model leans heavily on a feature whose production availability/provenance is unverified. However, user-history and non-Shopping interest features still provide positive marginal lift in the no-Shopping ablation: minus_shopping temporal AP 0.4151 / AUC 0.833 vs context-only LR 0.2350 / AUC 0.729 (paired domain-bootstrap AP lift +0.180, 95% CI [0.144, 0.216]). The full no-user-history fallback (context-only LR) reaches temporal AP 0.235 / AUC 0.729. Recommendation: confirm point-in-time provenance and run a no-Shopping fallback model; if feature unavailable, performance estimate must use the ablation model.
- **Shared vs specialist:** Shopping shared blend AP 0.7674/F1 0.7093 vs separate CatBoost AP 0.7396/F1 0.6951; Non-Shopping shared CatBoost AP 0.0517/F1 0.1183 vs separate LR/CatBoost/VW AP 0.016–0.022/F1 0.029–0.035. Specialists overfit the 343 Non-Shopping dev clicks and do not improve temporal performance; keep shared model (with segment features) and report slices.
- **Class weighting:** Non-Shopping LR weights 1/3/10/30/91: temporal F1 peaks at w=3 (0.0782 vs 0.0354 unweighted; precision 0.0569, recall 0.125) but AP ~0.0248 vs 0.0222; CatBoost/VW weighted no gain. Use cost-sensitive threshold/segment policy rather than weighted probabilities; calibration prior correction verified.

## 5. Q3 — User data / feature hypotheses

- User-history JSON yields stored-history features; numeric history alone is weak (temporal AP 0.108), and even combined context-only AP is 0.235. Multi-hot interest identity plus inventory/device/context interaction is what drives CTR.
- Data-quality anomalies (46% zero cookie age with history; clicks capped 10; near-uniform categories; 100% unique user IDs) raise synthetic/generation concerns. Working hypothesis: synthetic or misjoined profile history rather than organic cookie behavior; verify source lineage and the as-of join. These flags are kept explicitly (`cookie_history_contradiction`, `hist_clicks_zero`) rather than deleted.
- Missingness is informative: device brand/model missing 48% with lower CTR; viewability/session depth sentinels retained as missing flags + imputed medians fit on train.
- Recommended future user features: repeated-user panel history, recency/decay weighting, point-in-time category validation, propensity logging.

## 6. Q4 — Bid to win X% for every url/ad_slot

**Target and limitation:** `feedback_bid` on FIRST_PRICE + `bidded=1` + observed rows (dev train 62,653 / val 13,959 / temporal 14,744). It is a noisy threshold proxy (first-price won exposes second-highest bid, lost exposes winning bid; 99.76% agreement with win rule) and selected on participation; second-price handled separately. Main replay restricted to first-price.

**Methods:** global quantile; domain quantile (min support 20); URL-slot quantile; hierarchical fallback slot→url→domain→global; LightGBM quantile regression (300 trees, 50 leaves 31, q grid) with same pre-bid features + inventory hierarchy.

**Temporal results at q=0.8 (dev_temporal):**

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

q grid results in `results/win_price_quantile_results.csv`: hierarchical coverage gap ≤0.03 across q 0.5–0.9; LightGBM consistently undercovers by ~0.04–0.06.

**Per-URL-slot (q=0.8, temporal):** 133 URL-slots with ≥20 temporal rows; hierarchical supported coverage 0.795, mean abs per-slot gap 0.085, sparse rows 7,920 coverage 0.805. Global supported coverage 0.846 but per-slot gap 0.145; LightGBM supported coverage 0.733, sparse 0.765. Sparse/unseen slots use hierarchical fallback and are reported separately.

**Cold-start inner-dev unseen domains (20% dev_train domains held out; never protected):** empirical methods fall back to global quantile and undercover (0.667 at q=0.8, pinball 1.733); LightGBM 0.699 / pinball 1.485. A five-seed dev-only check (fit 60% of dev_train domains, calibrate on 20%, test on 20% unseen) gave mean test coverage 0.797 (range 0.735–0.856) for global q80, 0.795 (0.730–0.853) for support-shrunk device quantiles, and 0.821 (0.732–0.917) for a calibration multiplier with worse pinball (1.682 vs 1.654). No simple freeze-time fix is stable. Operationally, treat unseen or low-support inventory as a separate policy: use a conservative buffer or lower nominal quantile, or decline to bid when support is insufficient; recalibrate on fresh cold-start data with online coverage monitoring.

**Dev challenger price model:** fit a support-shrunk hierarchy on dev_train (domain→url→slot shrinkage toward parent/global, grid over min_support {5,10,20} and k {0,2,5,10,20,50}); select on dev_val by minimum pinball among configs with |coverage−0.8|≤0.02. Selected min_support 5, k=5: dev_val coverage 0.7819/pinball 1.453; dev_temporal coverage 0.8008 (gap +0.0008), pinball 1.456, mean bid 5.32; per-slot temporal metrics above. On unseen inner-dev domains no local lookup matches, so it reduces to global q80; the 5-seed global/LightGBM/conformal check still shows unstable coverage. Protected revalidation of the shrunk hierarchy still collapsed to global on unseen domains: coverage 0.7659, pinball 2.1775, unchanged from frozen Stage 11.

**Second-price:** separate global quantile results (temporal n=1,390 threshold rows) in results; q80 coverage 0.8748, pinball 8.501; not mixed into first-price replay.

## 7. Expected-profit simulation (decision framework)

Simulation formula per 1,000 requests: `win × (1000 × p_click × R − bid)` with R per click in {$0.50, $1.00, $2.00}; deterministic replay on dev_temporal first-price threshold rows using frozen finalist probabilities (refit on dev_train+dev_val for verification; selection-time models for temporal). Not measured profit; assumes conditional CTR and win-price independence, observed threshold proxy, no fees/budgets; selection bias present.

At R=$1.00/click:
- fixed 1.0: win 43.7%, net 21,546/1000, ROI 50.3× gross/cost
- fixed 2.0: win 65.5%, net 33,727, ROI 26.7×
- global q80: win 81.5%, net 42,465, ROI 16.3×
- hierarchical q80: win 80.0%, net 41,997, ROI 12.2×
- LightGBM q80: win 75.0%, net 40,509, ROI 12.9×
- value-aware LightGBM q-grid: win 72.4%, net 46,940, ROI 23.4× (bid chosen per row using modeled coverage q and R; optimistic due q-as-win-prob approximation)

Sensitivity across R=$0.50/$1/$2 in `results/profit_simulation.csv`. Profit improvements are scenario-dependent and should be validated online with logged propensities and real click value.

## 8. Bonus — multi-bidder ecosystem design

Design only, no empirical claim. Components:
1. **Shared point-in-time context/feature layer** with versioned features, offline/online parity, missing/sentinel contracts.
2. **Specialist bidders** (CTR/shared + segment heads, value model, win-price quantile or win-probability model, second-price head) publishing calibrated probabilities, bids and uncertainty.
3. **Router/arbiter** enforcing one bid per auction, eligibility, budget/pacing, duplicate-bid suppression, fallback bids.
4. **Exploration controller** assigning randomized/shadow policies and logging propensities, so off-policy/IPS/DR evaluation and causal lift become possible.
5. **Bid optimizer** maximizing expected surplus with value-aware shading, budget constraints and risk controls.
6. **Feedback/learning loop** with delayed outcomes, calibration/drift monitors per segment/domain, challenger retraining, shadow→AB→staged rollout, human approval gates.
7. **Observability/audit**: MLflow model registry, decision logs, feature drift alerts, circuit breakers/rollback, data quality checks.
Failure modes: feedback loops, correlated duplicate bids, budget races, stale features, selection bias, silent calibration drift; guardrails: propensity logging, holdout control, monitoring, staged deployment, kill switch.

## 9. Limitations and hidden-assumption audit

- One-day single-table data; no repeated-user panel, creative/advertiser, revenue/cost/fees, floors/ties, budgets, or randomized propensities.
- CTR labels observed only on served wins; selection bias means P(click | served, x) is not causal/counterfactual; lost-bid counterfactual clicks unavailable.
- `feedback_bid` is a noisy, censored threshold proxy; coverage is simulational, not realized exchange win rate.
- Shopping provenance/leakage risk unresolved; model performance conditional on feature availability; ablation provided.
- Non-Shopping rare positives (343 dev clicks, 56 temporal) make subgroup estimates noisy; bootstrap by domain reported in protected/Stage 11; no unqualified significance claims.
- Data anomalies (zero cookie age, capped history, uniform categories) may be synthetic artifacts; no external data used.
- Protected test is unseen-domain cold-start, not i.i.d.; generalization may be harder than dev temporal.
- **Held-out gate closure (2026-12-26):** Protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain unmet for honest dev-selected candidates. Dev-only domain-holdout diagnostics (`scripts/domain_shift_diagnostics.py`, `results/domain_shift_diagnostics.json`) show mean Shopping ECE ≥0.050 on unseen dev domains and a finite-sample ECE floor at n=1,575 of mean 0.029 with P(ECE≤0.02)=6.5%–9.4% even for perfectly calibrated probabilities; 2,000 dev 222-domain resamples give Q4 coverage mean 0.7966/SD 0.0280, placing protected 0.7659 at the 14.8th percentile. Further protected tuning stopped; fresh unseen-domain data is required to claim these gates.

## 10. Reproducibility

Environment: `.venv` (Python 3.12; scikit-learn, CatBoost, LightGBM, Vowpal Wabbit 9.11.9, MLflow 3.19.0, AIE-MDLC editable). Run order:
1. `python scripts/prepare_and_eda.py`
2. `python scripts/run_ctr_experiments.py`
3. `python scripts/run_ctr_analysis.py`
4. `python scripts/run_price_and_profit.py`
5. `python scripts/fit_finalists.py`
6. `python scripts/verify_finalists.py`
7. `python scripts/run_challenger_experiments.py` (development-only challenger)
8. `python scripts/build_assignment_summary.py` (single-source summary JSON)
9. `python scripts/build_notebook.py`
10. Stage 11 (already executed once under human approval id 1; do not rerun): `python scripts/evaluate_protected.py`
The notebook auto-locates the project root from `src/arpeely/` and `data/`, runs development checks, and displays saved Stage 11 summaries without rescoring protected rows. It embeds a standalone summary snapshot (metrics, 14 tables, 3 figures) that works without repo files; live cells skip cleanly in an isolated directory. Summary metrics reconcile through `results/assignment_summary.json` and `scripts/check_summary_reconciliation.py`. Tests: `python -m pytest tests/test_data_pipeline.py -q` (18 passed; `results/pytest_output.txt`). Protected artifact hashes are pinned in `results/protected_artifact_hashes.json`; post-hoc revalidation is in `results/protected_challenger_metrics.json`; domain-shift diagnostics are in `results/domain_shift_diagnostics.json` (`python scripts/domain_shift_diagnostics.py`).
Tracking: `.mdlc/mlflow/mlruns` (experiments `arpeely-ctr`, `arpeely-ctr-analysis`, `arpeely-price-profit`, `arpeely-finalists`, `arpeely-protected`).
