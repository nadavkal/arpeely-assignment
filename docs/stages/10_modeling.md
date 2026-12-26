# Stage 10 — Model Exploration, Training and Optimization (v2)

**Artifact:** `stage10-modeling` v2 (2026-12-26); supersedes v1 (review_id 13 `changes_requested`, reviewer `reviewer:ses_d4e63700bffeg0D3c5w04SpQFE`).
**Owner / producer:** `human:nadav-macbook`; `agent:stage10-producer`.
**Status:** revised; dev only. **Evidence:** `results/ctr_feature_set_trials.csv`, `ctr_feature_set_best.csv`, `ctr_model_comparison.csv`, `ctr_segment_results.csv`, `ctr_class_weight_results.csv`, `ctr_calibration_results.csv`, `ctr_calibration_curves.json`, `ctr_negative_control.json`, `ctr_lr_feature_importance.json`, `ctr_catboost_feature_importance.json`, `ctr_error_analysis.json`, `ctr_uncertainty_bootstrap.json`, `feature_selection_backward_path.csv`, `rolling_origin_folds.csv`, `results/win_price_quantile_results.csv`, `win_price_per_slot_coverage.json`, `win_price_cold_start.csv`, `profit_simulation.csv`, `profit_policy_config.json`, `finalists_temporal_confirmation_ctr.csv`, `finalists_temporal_confirmation_price.csv`, `finalists_verification.md`, `finalists_hash_verification.txt`; `models/finalists_meta.json`, `models/final_*`; MLflow-compatible logs `.mdlc/mlflow/mlruns` (experiments `arpeely-ctr`, `arpeely-ctr-analysis`, `arpeely-price-profit`, `arpeely-finalists`); scripts `scripts/run_ctr_experiments.py`, `run_ctr_analysis.py`, `run_price_and_profit.py`, `fit_finalists.py`, `verify_finalists.py`, `uncertainty_analysis.py`, `feature_selection_backward.py`, `robustness_folds.py`.

## 1. Locked evaluation framework

- Metrics: CTR ROC-AUC, AP, log loss, Brier, ECE, precision/recall/F1 at dev_val-selected threshold; Q4 coverage, coverage gap, pinball loss, mean/median bid; profit scenario net surplus per 1,000 **first-price threshold rows** (not all opportunities), win rate, spend, revenue, and **gross return ratio = simulated revenue / spend** (labeled "ROI" column in CSV — it is gross revenue/spend multiple, not net-of-cost ROI) across R ∈ {$0.50, $1.00, $2.00}/click.
- Splits locked: fit dev_train, select dev_val, confirm dev_temporal; protected unseen-domain test untouched until Stage 11 after human approval. Thresholds selected dev_val only (max F1).
- Baselines: constant prior; user numeric only; context only; combined; fixed bids; global/domain/url-slot quantiles.

## 2. Broad formulations supported

Binary CTR with probability + threshold; segment-specific vs shared; class-weighted variants; Q4 conditional quantiles (hierarchical empirical + LightGBM pinball), second-price separate; expected-profit policy replay with explicit scenarios (no measured profit).

## 3. Experimental integrity

- All Stage 10 scripts filter `split != protected_test`; preprocessing fit on train; calibration/threshold on val; temporal not used for selection.
- Negative control: shuffled train labels seed 42 → val ROC-AUC 0.4495, temporal 0.4495, AP 0.08. This is ~3.6 SE below 0.5 (not exactly chance-level); explainable by negative chance weight on the dominant `cat_shopping` feature producing anti-correlation, not leakage (`ctr_negative_control.json`, Stage 8 §11).

## 4. Baselines and Q4

- CTR baselines: user numeric only temporal AP 0.108, context only 0.235, combined 0.704, minus Shopping 0.415, combined+raw UA 0.720 (excluded from finalists by upstream raw-UA lock, see §17).
- Q4 fixed bids at q=0.8 have poor coverage: bid 0.5→27.1%, 1.0→43.7%, 2.0→65.5%, 5.0→89.8% temporal; global q80 coverage 81.5% / pinball 2.137; domain 80.05% / 1.618; hierarchical 80.01% / 1.594.
- Q4 q=0.8 is a **fixed business coverage target** ("win ~80% of auctions for every url/ad_slot"), not selected on dev_val. The val-pinball-across-q rows (`hierarchical_q_valbest_0.5`, `lightgbm_q_valbest_0.9` in `profit_simulation.csv`) compared pinball across different q values (scale-dependent — invalid as a q-selector) and are kept as exploratory rows only; no selection used them.

## 5. Model families explored

- **Logistic regression (sklearn 1.10, L2 `alpha`):** alpha grid per feature set; combined α=30 val log loss 0.1559, temporal AP 0.7043, AUC 0.9471, ECE 0.0092, F1 0.7033.
- **CatBoost:** 500 iterations, depth 6, lr 0.05, early stopping on dev_val (od_wait 80) → best iteration 200: val log loss 0.1580, temporal AP 0.7155, AUC 0.9496, ECE 0.0113, F1 0.7018.
- **Vowpal Wabbit project adapter:** namespaces u/i/c/d/t; hashing (`--hash all`, bit precision 22); interactions `-q`/`--cubic`; FTRL (`--ftrl --ftrl_alpha --ftrl_beta`); L1/L2; 10 passes; logistic; positive-class importance weighting supported; prior-odds correction in predict_proba. Best config: interactions none, FTRL α=0.02 β=0.5, l2 0.0001, l1 0, 10 passes: val log loss 0.1614, temporal AP 0.7012, AUC 0.9494, ECE 0.0159, F1 0.7019.
- **Blend LR+CatBoost 0.5/0.5:** val log loss 0.1543, temporal AP 0.7247, AUC 0.9505, ECE 0.0105, F1 0.7041.

## 6. Hyperparameter search (per-family, not joint — corrected)

Searches were per-family, not a joint grid across families: LR α grid {0.1..30}; CatBoost fixed depth 6/lr 0.05/iterations 500 with early stopping (best_iter 200); VW grid varied only FTRL α, L2 and interactions (`dc`/none/`dc+ui`); `learning_rate=0.05` and `passes=10` were fixed (`learning_rate` is inert under FTRL, so it was not a meaningful search axis). All selection on dev_val; finalists refit on dev_train+dev_val only after selection.
- Known VW adapter defects not fixed in this revision: numeric-string categoricals like `postal_code` can be parsed as numeric magnitude rather than hashed categorical identity; `_tok` 80-char truncation/substitution collision risk.

## 7. Training strategies (specialists, class weighting)

- Shared vs specialist: shared blend/CatBoost beat specialists on Non-Shopping; Shopping shared blend AP 0.767 vs specialist CatBoost 0.740; specialists not selected.
- Class weighting: Non-Shopping positive weights 1–91 for LR/CatBoost/VW; LR weight 3 improves temporal F1 at val threshold 0.078 vs 0.035 unweighted but AP ~0.025 unchanged; no weighting selected for finalist probabilities; reported as sensitivity. Weighted-probability correction caveat in Stage 9 §8.

## 8. Ensembling

- Equal-weight LR+CatBoost selected over pair blends and 3-way blend by dev_val log loss (selection logic in `scripts/run_ctr_analysis.py`; only the selected row is persisted to CSV — evidence gap noted). No stacking meta-learner (small positives, leakage risk).

## 9. Failed experiments diagnosed

- VW first version used wrong label handling/default FTRL → near-constant/extreme probabilities, val log loss **0.64–2.02** across runs (MLflow `arpeely-ctr`/`arpeely-ctr-analysis`; up to 2.02, corrected from earlier 1.78 quote). Fixed to VW {-1,+1} labels + FTRL α tuning → 0.1614.
- LR `minus_shopping` bug initially failed to drop `cat_shopping` (temporal AP 0.7204 twice in MLflow) → fixed to drop feature → temporal AP 0.4148. Validated ablation works.
- Non-Shopping rare positives cause unstable specialists; documented, not over-tuned.

## 10. Statistical reliability (expanded with uncertainty — new v2)

- `scripts/uncertainty_analysis.py` → `results/ctr_uncertainty_bootstrap.json` (domain-cluster bootstrap, 150 resamples, seed 42): dev_temporal blend AP mean 0.7269 95% CI [0.6684, 0.7896], log loss 0.1389 [0.1211, 0.1578]; CatBoost AP 0.7175 [0.6597, 0.7868], log loss 0.1420 [0.1224, 0.1669]; val set blend log loss CI [0.1374, 0.1731]. Paired domain bootstrap (temporal, blend − CatBoost): AP +0.0094 [−0.0018, +0.0204], log loss −0.0031 [−0.0081, +0.0009] → blend edge within noise.
- LR α=10 vs α=30 margin: val log loss 0.15584 vs 0.15573 (Δ 0.00011), AP 0.6787 vs 0.6635; temporal AP 0.7199 vs 0.7046. α=30 is a val-log-loss tie-break within noise, not meaningful superiority.
- Rolling-origin folds inside dev_train (`rolling_origin_folds.csv`, 3 expanding folds, val positives 342/298/308): fold-mean log loss / AP — LR α10 0.1350±0.0110 / 0.663±0.040; LR α30 0.1378±0.0101 / 0.645±0.039; CatBoost-300 0.1317±0.0122 / 0.683±0.066; blend 0.1326±0.0110 / 0.680±0.054. CatBoost best mean; fold SD > dev_val selection margins.
- Group-level backward elimination (`feature_selection_backward_summary.json`, LR α30, patience 3): removed hour, other_interests, geo_text, device, hist_ctr, recency_breadth; cookie removal rejected 3× → stop; recovery reintroduced other_interests, device, recency_breadth; final val log loss 0.15456 vs 0.15573 baseline (Δ 0.0012, noise-scale). Exploratory only; finalists unchanged.
- Remaining reliability limitation: single split/seed for finalist selection (no nested outer folds, no multi-seed refits); dev_temporal reused across 50+ trials (mild adaptive optimism); protected test decisive.
- Q4: hierarchical temporal coverage 0.8001 pinball 1.594; LightGBM pinball 1.491 but undercovers 0.750 (val 0.737), not primary without calibration. Per-slot: 133 supported slots, hierarchical supported coverage 0.795, mean abs gap 0.085, sparse rows 0.805; global supported coverage 0.846 gap 0.145. Cold-start inner-dev unseen domains: empirical 0.667 (pinball 1.733), LightGBM 0.699 (pinball 1.485).

## 11. Learned behavior and error analysis

- LR top coefficients: cat_shopping +1.506, viewability_clean +0.651, publisher_properties ±0.4–0.6, domain ±0.4–0.5. CatBoost importances: cat_shopping 41.23, viewability_clean 16.89, publisher_properties 9.48, ad_slot 5.74, domain 3.86.
- Error analysis (selected blend, temporal threshold 0.1105): TP 539, FP 396, FN 57, TN 5,418; F1 0.704. Shopping: TP 539 / FP 396 / FN 1 / TN 35; Non-Shopping: TP 0 / FN 56 (threshold never fires; 0 recall). Top FP domains `39906e...` 28, `08bc22...` 23, `08859d...` 17 (`ctr_error_analysis.json`).

## 12. Negative controls and sanity checks

- Shuffled-label negative control AUC 0.4495 (see §3). Q4 `bid>=feedback_bid` vs win 99.76% agreement; fixed bids monotone; profit formula unit tested.

## 13. Robustness and stress tests

- Shopping ablation (temporal AP 0.7043 → minus_shopping 0.4148); raw UA optional; segment specialists; class weights; isotonic vs raw calibration; inner-dev unseen-domain Q4 cold-start; per-slot coverage; sensitivity ablation excluding viewability/session_depth (`ctr_sensitivity_unverified_timing.csv`: val log loss 0.1602/0.1606, temporal AP 0.7036/0.6951 at α10/30 vs 0.1559/0.7043 with features). No protected test use.

## 14. Decision optimization, calibration, profit

- CTR calibration: raw temporal ECE 0.009–0.016; isotonic fit dev_val reduces ECE to 0.006–0.008, blend log loss 0.1393→0.1374 (diagnostic only — **finalists frozen with raw probabilities**, no calibrator in `models/`; locked in `finalists_meta.json` `probability_calibration`).
- Thresholds selected on dev_val F1 using train-fit selection models; applied unchanged to train+val-refit finalists (no re-validation of threshold after refit — stated residual).
- Profit simulation (dev_temporal first-price threshold rows, R=$1.00/click): **corrected post-remediation** (original code multiplied per-row gross/spend by 1,000 before scaling; original aggregate preserved in `results/legacy/profit_simulation_original_units.csv`; corrected via `scripts/correct_dev_profit.py`): fixed 1.0 net surplus $21.55 per 1,000 rows; fixed 2.0 $33.73; global_q80 $42.47 (win 81.5%, gross revenue/spend 16.32); hierarchical_q80 $42.00 (win 80.0%, 12.20); LightGBM q80 $40.51; value-aware LightGBM q-grid $46.94 (win 72.4%, 23.42). Scenario outputs only, sensitive to R and selection bias; R=$0.5/1/2 in `profit_simulation.csv`. See `docs/remediation_issue_log.md`.

## 15. Adaptive iteration

Feature ablations → LR vs trees/VW → VW label/FTRL fix+tuning → specialists/class weighting → calibration → Q4 empirical vs LightGBM → profit replay value-aware grid → backward elimination/rolling folds/bootstrap uncertainty (v2). Findings that changed plan: Shopping dominance/provenance; VW bug fix; LightGBM undercoverage → not primary; value-aware shading improves simulated surplus but lowers win rate.

## 16. Stop and feasibility assessment

CTR and Q4 feasible on dev with stated limits; profit scenario-only; Non-Shopping weak. Stopped additional model search after diverse finalists converged and observed differences were within bootstrap uncertainty; local CPU bounded.

## 17. Finalists selected using development evidence only (corrected narrative)

- CTR finalists: LR (α=30 combined), CatBoost (frozen 200 trees depth 6 lr 0.05 = val-selected best_iteration; no early stopping in final refit), VW FTRL adapter (10 passes, α0.02 β0.5, l2 0.0001, no interactions, bit 22, hash all), blend LR+CatBoost 0.5/0.5.
- Selection was **pragmatic, not pure global val-log-loss**: `combined+raw_ua` α=10 had the best overall val log loss (0.1552) and temporal AP (0.7196), but raw UA is locked out of finalists upstream (Stage 6/9 optional high-cardinality feature, serving cost); within the locked combined set, LR α=30 is a val-log-loss tie-break over α=10 (Δ 0.00011, noise-scale); blend over CatBoost/LR is a small edge within bootstrap noise (paired CI crosses 0). Temporal confirmation only, not selection.
- Q4 finalists: hierarchical empirical quantile (q=0.8 fixed coverage target, min_support 20, slot→url→domain→global) primary; LightGBM quantile (300 trees, lr 0.05, leaves 31) alternative. **Second-price** results reported separately in `win_price_quantile_results.csv`/Stage 10 analysis but **not a frozen finalist** (no artifact in `models/finalists_meta.json`).

## 18. Complete stateful pipelines fitted and frozen (v2 refreeze)

- `scripts/fit_finalists.py` fit on dev_train+dev_val only (30,518 CTR wins; 76,612 first-price threshold rows): `final_lr.joblib`, `final_catboost.cbm` (**200 trees, verified `tree_count_=200`**), `final_vw.vw` + `final_vw_adapter.joblib`, `final_price_hierarchical_q80.joblib`, `final_price_lightgbm_q80.joblib` (bundle includes fitted state), `finalists_meta.json` with hashes, thresholds, `frozen_iterations: 200`, `early_stopping_in_final_refit: false`, calibration statement (`raw probabilities`), `threshold_transfer_note`, `q_selection` fixed-target note, `second_price_status`.
- `scripts/verify_finalists.py` loaded frozen artifacts, dev_temporal: LR AP 0.7143/log loss 0.1378/F1 0.7018; CatBoost AP 0.7277/log loss 0.1350/F1 0.7270; VW AP 0.7117/log loss 0.1374/F1 0.7198; blend AP 0.7346/log loss 0.1348/F1 0.7036; Q4 hierarchical coverage 0.8043/pinball 1.5315, LightGBM coverage 0.7808/pinball 1.4892 (`finalists_verification.md`).
- Hash verification: `results/finalists_hash_verification.txt` recomputed sha256 for all 6 finalist files vs `finalists_meta.json` → ALL_MATCH=True.

## 19. Experiment management and independent verification

- MLflow-compatible logging via `src/arpeely/tracking.py` to `.mdlc/mlflow/mlruns`. **Run-count hygiene:** `arpeely-ctr` holds 149 runs and `arpeely-ctr-analysis` 74 because experiment/analysis scripts were rerun during bug-fix iterations (e.g., minus_shopping fix, VW tuning, sensitivity); duplicate configs are historical reruns, not independent evidence — selected evidence is the CSVs/JSON and the final verification run (`arpeely-finalists` 3 runs, `arpeely-price-profit` 46 at Stage 10; remediation runs logged later). `final_vw_adapter.joblib` stores absolute VW model path (portability note).
- MDLC runs per stage cost 0 (no budgets configured). Independent reviewer verifies artifact before gates 2–10; protected test sealed pending Stage 11 human `testset_exposure` approval.

## 20. Development-only challenger exploration (Stage 10 re-entry, H-005)

Run `run_d6b17c663932` (`--stage 10 --step challenger-exploration`, actor `agent:challenger-producer`) explored development-only fixes without touching protected rows or packets. Evidence: `scripts/run_challenger_experiments.py` → `results/challenger_metrics.json`, `results/challenger_price_grid.csv`, `results/challenger_ctr_temporal_predictions.csv`; summary compiled by `scripts/build_assignment_summary.py` → `results/assignment_summary.json`.

- **CTR calibration/threshold:** per-segment recency-weighted isotonic calibration fit on dev_val (4-hour half-life, rank-preserving nudge 1e-4), thresholds selected on dev_val (Shopping global max-F1 0.3350; Non-Shopping segment max-F1 0.0465). Dev_temporal: AP 0.7247, AUC 0.9505, log loss 0.1379, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping ECE 0.0057, Non-Shopping recall 0.268 (15 TP / 256 FP / 41 FN), overall F1 0.615 vs 0.704 global. Paired blend−LR AP difference +0.0205, domain-bootstrap 95% CI [0.0065, 0.0385]. All Q2 development gates pass; dev composite 0.6122. Protected artifacts unchanged (frozen blend Shopping ECE 0.0617, Non-Shopping recall 0).
- **Q3 no-Shopping ablation:** LR alpha=5 context_only temporal AP 0.2350 vs minus_shopping 0.4151; paired domain-bootstrap lift +0.1800 [0.1444, 0.2163] positive.
- **Q4 price:** support-shrunk hierarchy selected on dev_val (min_support 5, k=5; min val pinball among |coverage−0.8|≤0.02): dev_temporal coverage 0.8008 (gap +0.0008), pinball 1.4560, mean bid 5.32; 133 supported slots temporal coverage 0.7967, mean abs gap 0.0822, 52 within 0.05; sparse coverage 0.8043. Inner-dev unseen-domain 5-seed coverage remains unstable (global mean 0.797 range 0.735–0.856; LightGBM mean 0.809 range 0.729–0.851; LightGBM conformal mean 0.805 range 0.722–0.890). Protected frozen coverage unchanged (hierarchical/global 0.7659, LightGBM 0.7398).
- **Integrity:** challenger script filters `split != protected_test`, asserts sizes and never reads/writes protected result files; `results/protected_artifact_hashes.json` pins all 10 protected outputs; new tests assert hashes unchanged, gates pass and summary JSON reconciles. These are development-only challenger results; the challenger script does no protected re-scoring or tuning (later user-authorized post-hoc revalidation is separate: `scripts/evaluate_protected_challenger.py`).

## 21. Unseen-domain feature-ablation exploration (2026-12-26, post-hoc diagnostic)

Additional diagnostic motivated by the protected unseen-domain split: random 60/20/20 domain holdout within dev (3 seeds) compared the frozen LR feature set with variants dropping high-cardinality inventory/geo fields.

- Dropping `domain,url,ad_slot,state_code,city,postal_code` improved mean inner-dev unseen-domain test AP: LR alpha=3 0.6424 vs combined alpha=30 0.6005; alpha=5 0.6379. Test ECE stayed ~0.008.
- On chronological dev_temporal, the reduced feature set had lower AP (train→temporal 0.7005 at alpha=3 vs combined alpha=30 0.7046), so the evidence is mixed; this is not promoted to a finalist.
- Post-hoc protected revalidation of the reduced-feature LR (user-authorized; separate from frozen artifacts): train+val alpha=30 AP 0.6940, overall ECE 0.0038, Shopping ECE 0.0451; all-dev refit alpha=30 AP 0.7026, ECE 0.0063, Shopping ECE 0.0526. Protected Q2 gates still fail on Shopping ECE <=0.02 (and all-dev selection is diagnostic only).
- Q4 diagnostic: global all-dev q80 protected coverage 0.7636; robust-feature LightGBM/HGB and publisher-group quantiles improved pinball slightly but protected coverage stayed 0.74–0.77, still short of 0.80. No valid dev-selected fix reached the protected Q4 gate.

## 22. Domain-shift diagnostics and held-out gate closure (2026-12-26, dev-only)

Added `scripts/domain_shift_diagnostics.py` → `results/domain_shift_diagnostics.json` (never loads protected rows; compares against existing post-hoc JSON only). Ledger: `H-006` resolved, `D-005` proposed.

- **Inner-dev 3-seed 60/20/20 domain holdout (unseen domains, unlike chronological dev_temporal):** combined LR α30 AP 0.6005 / overall ECE 0.0083 / Shopping ECE 0.0543; reduced-feature LR α30 (drops `domain,url,ad_slot,state_code,city,postal_code`) AP 0.6082 / ECE 0.0072 / Shopping ECE 0.0505; reduced α5 AP 0.6379 / Shopping ECE 0.0555. Segment specialists, LightGBM/CatBoost blends, Platt/isotonic calibration and probability/logit shrinkage tested in exploratory runs did not bring unseen-domain Shopping ECE near 0.02; raw reduced LR was the lowest mean.
- **ECE finite-sample floor:** resampling dev_temporal Shopping predictions to protected Shopping n=1,575 and drawing Bernoulli labels 1,000 times gives mean ECE 0.029 (90% range 0.020–0.039) for both LR and blend; probability of ECE ≤ 0.02 is 6.5%–9.4% even for a perfectly calibrated model at this sample size.
- **Q4 domain-sampling variance:** dev global q80=3.38; 2,000 random 222-domain draws (same domain count as protected) give pooled coverage mean 0.7966, SD 0.0280, 95% range [0.737, 0.845]. Protected observed 0.7659 sits at the 14.8th percentile. Thus the protected Q4 miss is compatible with domain-sampling variation; no dev-only recalibration can guarantee 0.80 on an unseen 222-domain holdout.
- **Closure:** protected Q2 Shopping ECE ≤0.02 and Q4 coverage within 1pp of 0.80 remain formally unmet for honest dev-selected candidates; further protected tuning stopped (`D-005`). Fresh unseen-domain data is required to claim these gates.

## 23. Post-Stage-11 remediation (2026-12-26, development-only)

- Fixed `replay_profit` CPM/USD units; corrected dev aggregates deterministically from preserved predictions (`scripts/correct_dev_profit.py`, original kept in `results/legacy/profit_simulation_original_units.csv`) and protected aggregates deterministically from frozen outputs (`scripts/correct_protected_profit.py`, original hash-pinned). `scripts/run_price_and_profit.py` now refuses to overwrite preserved history unless `ARPEELY_ALLOW_HISTORY_OVERWRITE=1`.
- Added development-only audits for Shopping ablations/provenance, feature selection/collinearity, validation regimes/calibration refit, business thresholds, pricing support/monotonicity, policy replay selection bias and local production benchmark; added bonus ecosystem design and MDLC missed-error review. Details and evidence labels: `docs/remediation_issue_log.md`.
- Original splits, frozen models, predictions, protected Stage 11 outputs and experiment history preserved; protected gates remain honestly reported unmet where applicable. Notebook rebuilt (44 cells in final polish, 23 tables/4 figures); reconciliation and 19 tests pass.

## Revision log
- v1 (2026-12-26): initial; review_id 13 `changes_requested`: §17 q-on-val claim false; CatBoost finalist 500 vs 200 mismatch; raw-UA selection narrative contradiction; no uncertainty quantification; VW grid overstated; second-price not frozen; calibration not locked; VW postal defect; ROI/negative control/VW-range wording; MLflow duplicates/absolute path/threshold transfer.
- v2 (2026-12-26): §1/§4/§17 q fixed-target correction; CatBoost refrozen at 200 trees (`tree_count_=200`, meta updated) + verification numbers updated; selection narrative corrected (upstream lock + pragmatic tie-break); bootstrap/paired/fold/backward uncertainty evidence added; VW search scope + adapter defects documented; second-price status explicit; calibration strategy locked (raw probs); wording fixes (gross return, AUC 4495 explanation, VW 0.64–2.02, §13 self-correction removed); MLflow duplicate explanation; threshold transfer note; hash verification artifact.
- v3 (2026-12-26): §20 development-only challenger exploration added (segment calibration/thresholds, Q3 no-Shopping ablation lift, support-shrunk Q4 price) with reproducible script/summary JSON, protected artifact hash pinning and 14 passing tests; frozen finalists/protected outputs unchanged.
- v4 (2026-12-26): user-authorized post-hoc protected revalidation added (`scripts/evaluate_protected_challenger.py`, `results/protected_challenger_metrics.json`); dev calibration did not transfer (protected blend AP 0.6887, ECE 0.0105, Shopping ECE 0.0708), Q3 lift transferred (+0.234), Q4 remained 0.7659; original Stage 11 hashes unchanged. Notebook then had standalone embedded summary snapshot (14 tables, 3 figures) with `HAS_REPO` guard; `scripts/check_summary_reconciliation.py` and 17 tests passed then (historical count; current counts in v8).
- v5 (2026-12-26): exploratory unseen-domain feature-ablation diagnostic appended (§21); reduced high-cardinality fields improve inner-dev unseen-domain AP but not chronological AP or protected Shopping ECE; Q4 robust-feature diagnostics stay below 0.80 protected coverage; no finalist changed.
- v6 (2026-12-26): §22 domain-shift diagnostics added (`scripts/domain_shift_diagnostics.py`, `results/domain_shift_diagnostics.json`); inner-dev domain holdout Shopping ECE remains ~0.05, ECE noise-floor probability ≤0.02 is <10% at n=1,575, Q4 222-domain coverage SD 0.028 explains protected 0.7659; H-006 resolved, D-005 proposed; protected gates formally recorded unmet.
- v7 (2026-12-26): notebook wording updated to note separate post-hoc revalidation and domain-shift diagnostics; summary scope corrected; README/stage docs synced; rebuilt summary/notebook, reconciliation passed, 18 tests pass.
- v8 (2026-12-26): post-Stage-11 remediation appended (§23): profit replay unit fix and deterministic dev/protected corrections, Shopping/feature/evaluation/business/pricing/policy/production audits, bonus ecosystem design, MDLC missed-error review; notebook then 38 cells with 23 tables/4 figures; reconciliation passes; 19 tests pass; original predictions/protected artifacts preserved.
- v9 (2026-12-26): final submission polish appended; notebook rebuilt 44 cells with live core implementations (split, parser, Q2 selection, Q4 quantile/fallback, profit replay), dev-only displays, labelled saved results, standalone 0 errors; added verified pre-bid baseline (`results/verified_prebid_baseline.json`); parameterized business-semantics gate and override tests; public docs/README/report polished and company-data sharing flag kept; 19 tests, reconciliation, gate, protected hashes 10/10 verified.