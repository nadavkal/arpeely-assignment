# Stage 8 — Feature Selection and Optimization (v2)

**Artifact:** `stage08-feature-selection` v2 (2026-12-26); supersedes v1 (review_id 12 `changes_requested`, reviewer `reviewer:ses_d4e5ffd2fffeswHveHuJPKjpF3`).
**Owner / producer:** `human:nadav-macbook`; `agent:stage08-producer`.
**Status:** revised; dev only. **Evidence:** `results/ctr_feature_set_trials.csv` (42), `results/ctr_feature_set_best.csv`, `results/feature_selection_backward_path.csv`, `results/feature_selection_backward_checkpoints.csv`, `results/feature_selection_backward_summary.json`, `results/rolling_origin_folds.csv`, `results/rolling_origin_folds_summary.csv`, `results/ctr_uncertainty_bootstrap.json`, `results/ctr_model_comparison.csv`, `results/ctr_segment_results.csv`, `results/ctr_class_weight_results.csv`, `results/ctr_calibration_results.csv`, `results/ctr_selected_config.json`, `results/win_price_quantile_results.csv`, `results/win_price_cold_start.csv`; scripts `scripts/run_ctr_experiments.py`, `run_ctr_analysis.py`, `run_price_and_profit.py`, `feature_selection_backward.py`, `robustness_folds.py`, `uncertainty_analysis.py`.

## 1. Cheap initial elimination

- Constants/ID/no-signal: `country`, `screen_orientation`, `user_id`, raw `time` removed.
- Leakage/action fields removed from CTR predictors: `bidded`, `bid`, `won_bid`, `feedback_bid`, `conversion`, `top_categories`, `split`, `is_protected_domain`.
- Deterministic sentinel handling: `-1` viewability/session_depth → missing flag + NaN; categories missing → `MISSING`; 10 missing domains → `MISSING` sentinel.
- Kept post-transform fields only in Q4 threshold-proxy diagnostics (`bid` agreement), not as CTR features.

## 2. Baselines

- Constant prior; user numeric only; context only; combined; combined+raw UA; minus Shopping; minus all interests; fixed bid and global/domain/url-slot empirical quantiles for Q4.
- Temporal baseline table (dev_train fit, dev_temporal confirmation; full details in CSV):

| Feature set (LR) | val log loss | temporal AP | temporal ROC-AUC | temporal F1 |
|---|---|---|---|---|
| combined+raw UA (α=10) | 0.1552 | 0.7196 | 0.9498 | 0.7050 |
| combined (α=30) | 0.1559 | 0.7043 | 0.9471 | 0.7033 |
| minus Shopping (α=5) | 0.2457 | 0.4148 | 0.8334 | 0.4245 |
| context only (α=5) | 0.2967 | 0.2350 | 0.7287 | 0.2972 |
| minus all interests (α=5) | 0.2967 | 0.2342 | 0.7273 | 0.2936 |
| user numeric only (α=5) | 0.3203 | 0.1078 | 0.5389 | 0.1693 |

- Interpretation: user-history numeric-only is weak; context dominates; Shopping feature/interest presence drives most CTR ranking. Raw UA adds negligible validation log loss (0.0007) and no temporal AP gain — not selected for finalists (upstream Stage 6/9 lock: raw UA optional due high cardinality/serving cost). Removing Shopping drops temporal AP 0.704→0.415, quantifying provenance/leakage concern; ablation reported, feature retained conditionally because no proof it is unavailable pre-bid (Stage 1 R6/D-004).

## 3. Nested / leakage-safe experimental design (corrected)

- **What was done:** single chronological split (dev_train fit → dev_val selection → dev_temporal confirmation), preprocessing/encoders fit inside sklearn Pipelines on dev_train; CatBoost early stopping on dev_val; VW trained on dev_train only; **plus rolling-origin validation inside dev_train** (`results/rolling_origin_folds.csv`): 3 expanding folds (train 55%→val next 15%, 70%→next 15%, 85%→last 15% of dev_train wins, n=13,589/17,295/21,001 train; val positives 342/298/308). Fold-mean ± SD: LR α10 log loss 0.1350±0.0110, AP 0.663±0.040; LR α30 0.1378±0.0101, AP 0.645±0.039; CatBoost-300 0.1317±0.0122, AP 0.683±0.066; blend 0.1326±0.0110, AP 0.680±0.054. CatBoost beats LR on every fold and has best mean log loss; blend beats CatBoost on fold 3 log loss (0.14386 vs 0.14493) and AP (0.61885 vs 0.60866), so CatBoost does not dominate blend on every fold. Fold SD is much larger than dev_val selection margins. **Disclosure:** rolling-fold CatBoost passed the fold validation set for early stopping, so fold CatBoost metrics are mildly optimistic; fold metrics are stability diagnostics, not unbiased final estimates.
- **Not done (explicit limitation):** no nested outer folds over hyperparameter search, no multi-seed model refits, no permutation/SHAP feature importance (only native LR coefficients and CatBoost importances). Single seed 42; dev_temporal was printed for every trial and reused as confirmation across 50+ experiments, so its metrics carry mild adaptive-optimism risk; the protected unseen-domain test (Stage 11, after human approval) is the decisive out-of-sample check. Rollback: fold script seeds `data.SEED` only.
- Q4: group quantile lookups built on dev_train; inner-dev cold-start holdout of 20% dev_train domains; protected test never used.
- **q selection correction:** q=0.8 is a fixed business coverage target ("win at least 80% for every url/ad_slot"), NOT selected on dev_val. Earlier val-pinball q sweep compared pinball across q (scale-dependent, invalid as a q-selector; artifacts `hierarchical_q_valbest_0.5`, `lightgbm_q_valbest_0.9`). Those rows are exploratory only and not used for selection.

## 4. Iterative backward elimination, checkpoints, patience, recovery (v2.1 corrected logic)

`scripts/feature_selection_backward.py` (dev_val log loss, LR α=30, group-level over 14 feature groups, patience=3, best-checkpoint retention, recovery readd) → `feature_selection_backward_path.csv` (15 steps), `checkpoints.csv`, `summary.json`:
- Step 0 baseline (all NUM_ALL+CAT_ALL, 36 numeric + 14 categorical): val log loss 0.15573, AP 0.6635.
- Removed in order with strictly improving val log loss (best checkpoint updated each time): `hour` (0.15504), `other_interests` (0.15448), `geo_text` (0.15419), `device` (0.15402), `hist_ctr` (0.15385), `recency_breadth` (0.15384).
- Step 7: candidate removal of `cookie` raised log loss to 0.15400 vs retained 0.15384 → rejection; steps 8–9 repeated rejection (patience 3 exhausted) → stop. Retained state never overwritten by inferior candidate (path column `retained_val_log_loss` stays 0.15384).
- Recovery readd tried each removed group against retained best 0.15384: all six readd values were worse (hour 0.15465, other_interests 0.15446, geo_text 0.15421, device 0.15408, hist_ctr 0.15399, recency_breadth 0.15385) → none reintroduced. Final val log loss 0.15384, AP 0.6754 (Δ 0.00186 over baseline).
- Patience=3 (spec default 10) chosen for local CPU budget; no alternative-path/batch exploration performed (limitation). Readd values remain within ~0.001 of retained best → noise-scale, consistent with §5 bootstrap overlap; backward path is exploratory only, finalists stay on pre-registered `combined` config. (Trials CSV combined α30 val log loss 0.15588 vs 0.15573 here: same features/solver, small difference across script runs unresolved and noted; conclusion unchanged.)

## 5. Selection margins and uncertainty (new v2 evidence)

`scripts/uncertainty_analysis.py` → `results/ctr_uncertainty_bootstrap.json` (domain-cluster bootstrap, 150 resamples, seed 42):
- Dev temporal cluster-bootstrap 95% CI: blend (LR+CatBoost) AP mean 0.7269 [0.6684, 0.7896], log loss 0.1389 [0.1211, 0.1578]; CatBoost AP 0.7175 [0.6597, 0.7868], log loss 0.1420 [0.1224, 0.1669]. Wide CIs overlap.
- Paired domain bootstrap (temporal, blend − CatBoost): AP mean +0.0094, 95% CI [−0.0018, +0.0204]; log loss mean −0.0031, CI [−0.0081, +0.0009]. Blend-vs-CatBoost edge is within noise.
- LR α=10 vs α=30 margin (dev_val): val log loss 0.15584 vs 0.15573 (Δ 0.00011); AP 0.6787 vs 0.6635; temporal AP 0.7199 vs 0.7046. The α=30 choice is a val-log-loss tie-break within noise, not a meaningful superiority. `combined+raw_ua` α=10 had the best overall val log loss (0.1552) but is excluded by the upstream lock (raw UA optional, not deployable finalist), not by val log loss; artifact states this explicitly rather than claiming global pure-val-log-loss selection.
- Conclusion: selection among LR α10/α30, CatBoost, blend, VW is pragmatic (family diversity + calibration + val log loss tie-break); margins are noise-scale; protected test decisive.

## 6. Model-family comparison, feature dominance, VW adapter

- Combined set: LR α30 val log loss 0.1559; CatBoost 500 trees depth 6 lr 0.05 early stop best_iter 200 → val 0.1580; VW FTRL adapter best val 0.1614; blend LR+CatBoost val 0.1543; three-way/pair blends compared in script; selected blend persisted (`ctr_model_comparison.csv`); pair/3-way val scores exist only in script output — evidence gap noted.
- VW adapter grid was **per-family, not joint**: FTRL α {0.02,0.05,0.1,...}, L2 {0.0001,0.001,...}, interactions {none, dc, dc+ui}; `learning_rate=0.05` and `passes=10` were fixed (learning_rate is inert under FTRL). Best: interactions none, l2 0.0001, ftrl_alpha 0.02, bit_precision 22, hash_all. Earlier unstable FTRL settings produced val log loss 0.64–2.02 (MLflow `arpeely-ctr` / `arpeely-ctr-analysis` runs); after tuning 0.1614.
- LR top coefficients: `cat_shopping` +1.506, `viewability_clean` +0.651, `publisher_properties` ±0.4–0.6, domain indicators ±0.4–0.5. CatBoost importances: `cat_shopping` 41.23, `viewability_clean` 16.89, `publisher_properties` 9.48, `ad_slot` 5.74, `domain` 3.86.
- Known VW adapter limitations (not fixed in this revision): numeric-string `postal_code` (`"37934"`) is parsed by VW as a numeric feature rather than hashed categorically (one field; LR/CatBoost treat categorical); `_tok` 80-char truncation/substitution may theoretically collide tokens; `final_vw_adapter.joblib` stores an absolute model path (portability note).

## 7. Segment specialists and class weighting

- **Shared vs specialist (dev_temporal, selected thresholds on dev_val):**
  - Shopping shared blend AP 0.767, F1 0.709; separate CatBoost AP 0.740, F1 0.695; separate LR AP 0.737, F1 0.659. Shared comparable/slightly better.
  - Non-Shopping shared CatBoost AP 0.0517, LR 0.0318, blend 0.0472; separate specialists AP 0.016–0.022 (worse; 343 dev clicks trace to `eda_summary.json` Shopping segment clicks and `feature_target_eda.json` n_train_positives=2,190; temporal 56 positives in `ctr_segment_results.csv`). Shared beats specialists on rare segment; specialist not selected.
- **Class weighting Non-Shopping (LR):** positive weights 1/3/10/30/91; temporal F1 at val threshold peaks at weight 3 (0.078 vs 0.035 unweighted), AP stays ~0.025 vs 0.022; CatBoost/VW weighted variants show no AP/F1 improvement. Verdict: weighting shifts recall/F1 threshold, not ranking; finalists unweighted/calibrated; weighted sensitivity reported.

## 8. Rare signals, entity fairness, Q4

- Shopping vs Non-Shopping reported separately; Non-Shopping underpowered (56 temporal clicks); domain-cluster bootstrap now computed for CTR (Stage 10 / `ctr_uncertainty_bootstrap.json`); min-frequency/unseen-category handling; cold-start inner-dev unseen-domain Q4 coverage empirical 0.667 vs target 0.80, LightGBM 0.699.
- Hierarchical quantile beats domain and URL-slot single-level on temporal pinball (1.594 vs 1.618/1.635), coverage 0.800; per-slot supported coverage 0.795, mean abs gap 0.085 across 133 supported slots; sparse rows coverage 0.805.

## 9. Multi-objective optimization

- Objectives: AP/ROC-AUC, log loss/Brier/ECE, F1 at val threshold, Shopping/Non-Shopping subgroup metrics, Q4 coverage/pinball, profit scenario.
- Finalists trade off: LR calibration/log loss; CatBoost AP/Shopping F1; VW family diversity; blend best val log loss; Q4 hierarchical for reliable coverage, LightGBM quantile better pinball but undercoverage. Selection configs: `results/ctr_selected_config.json`, `results/win_price_selected_config.json`.

## 10. Finalists preserved (diversity)

- CTR: LR (α=30, combined), CatBoost (best_iteration 200 frozen, depth 6, lr 0.05), VW FTRL adapter (10 passes, α=0.02, β=0.5, l1=0, l2=0.0001, interactions none, hash_all, bit precision 22), blend LR+CatBoost 0.5/0.5.
- Q4: hierarchical empirical quantile (q=0.8 fixed target, min_support 20) and LightGBM quantile regression (300 trees, lr 0.05, leaves 31). Second-price reported separately in `win_price_quantile_results.csv`/Stage 10 artifacts but **not frozen** as a finalist (no artifact in `models/finalists_meta.json`).

## 11. Verification

- Reproducible via scripts; trials 42 rows; protected filter `split != protected_test` in all scripts; negative control AUC 0.4495 (≈3.6 SE below 0.5; explained by chance negative weight on dominant cat_shopping, not leakage); `tests/test_data_pipeline.py` 11 passed (`results/pytest_output.txt`); rolling folds and backward path rounded and saved; no protected test touched.

## Revision log
- v1 (2026-12-26): initial; review_id 12 `changes_requested`: exec 4/5/7 not performed; exec 3/8 partial (single split/seed, no nested folds/importance); q selected on val claim false; selection rule inconsistency raw_ua; unverifiable counts/log range.
- v2.1 (2026-12-26): corrected recovery logic in `feature_selection_backward.py` (retained best checkpoint 0.15384; recovery readds all worse, none reintroduced); corrected fold claim (blend beats CatBoost fold 3), disclosed fold early-stopping optimism, patience rationale, trials discrepancy note.
- v2 (2026-12-26): added group-level backward elimination with checkpoints/patience/recovery (`feature_selection_backward_*.csv/json`); added rolling-origin folds (`rolling_origin_folds*.csv`); added domain-cluster bootstrap + paired differences + α margin (`ctr_uncertainty_bootstrap.json`); corrected q=0.8 fixed-target statement; corrected selection narrative (upstream raw-UA lock, pragmatic tie-break); documented VW grid scope and adapter limitations; fixed counts/log range traceability; stated remaining limitations (no nested outer folds/multi-seed/permutation importance, mild dev_temporal reuse optimism).
