# Stage 9 — Automated Feature Preprocessing and Pipeline Construction (v2)

**Artifact:** `stage09-preprocessing` v2 (2026-12-26); supersedes v1 (review_id 11 `changes_requested`, reviewer `reviewer:ses_d4e63700cffeD8GcKezGX3LoOO`).
**Owner / producer:** `human:nadav-macbook`; `agent:stage09-producer`.
**Status:** revised; dev only. **Evidence:** `src/arpeely/pipeline.py` (schema + ColumnTransformer + `align_serving_frame`), `src/arpeely/ctr.py`, `src/arpeely/vw_adapter.py`, `src/arpeely/price.py`, `tests/test_data_pipeline.py`, `results/pytest_output.txt` (11 passed + versions), `results/finalists_hash_verification.txt`, `models/finalists_meta.json`, `results/feature_catalog.json`.

## 1. Semantic types before transforms

| Semantic type | Columns | Transform | Out-of-sample policy |
|---|---|---|---|
| numeric_user | NUM_USER (14 history/cookie derived) | median impute + StandardScaler (LR/VW); raw numeric (trees) | unseen/missing numeric → train median (fit inside Pipeline) |
| numeric_context | NUM_CONTEXT (viewability/session_depth clean + missing flags, hour sin/cos, wifi, geo flags) | median impute + StandardScaler | unseen/NaN → train median; availability-unverified block sensitive-ablated |
| binary_interests | CAT_INTERESTS (12 multi-hot) | passthrough binary (LR) / numeric (trees/VW) | unknown treated 0/not present |
| categorical_context | domain, url, ad_slot, publisher_properties, language, device type/brand/model, geo, browser/os, auction_type | OneHotEncoder(min_frequency=5, handle_unknown='infrequent_if_exist') for LR; native categoricals for CatBoost; integer vocabularies for LightGBM; hashed namespaces for VW | LR: unseen → infrequent bucket if infrequent categories exist; if no category was infrequent at fit, sklearn handle_unknown='infrequent_if_exist' raises on unseen → **serving must use `align_serving_frame`/vocab guard**; CatBoost native unseen; LightGBM unseen → -1 (treated as **missing**, not a separate learned bucket); VW hash collision |
| categorical_raw_optional | user_agent | same one-hot policy if enabled | unseen policy as above; not in finalist set |
| outcome_or_id_excluded | bid, won_bid, feedback_bid, conversion, bidded, user_id, raw time, country, screen_orientation, top_categories, split, is_protected_domain | drop | never used |

- **Lineage fix (v2):** `results/feature_catalog.json` per-feature `lineage` corrected for numeric context (`raw.time` for hour sin/cos, `raw.is_wifi`, `raw.postal_code`, `raw.city`, `raw.state_code`, `raw.viewability`, `raw.session_depth`); test checks catalog metadata wrapper + completeness.

## 2. Empty, invalid, missing values

- Numeric: `-1` sentinels → NaN + explicit missing flags in `data.add_features`; NaN imputed by train medians inside Pipeline; VW adapter fits train medians/means/stds, fills missing, clips scaled values to [-6, 6].
- Categorical: missing/NaN → explicit `MISSING`; 10 missing raw domains included as sentinel category (one of 8,636 domains; protected split included it).
- No target-dependent imputation/encoding; no valid-row drop.
- **Serving schema/OOD alignment (new v2):** `pipeline.align_serving_frame(frame, num_cols, cat_cols, vocab)` adds missing columns (numeric → NaN, categorical → `MISSING`), coerces numeric types, fills categorical nulls, and returns a report `{missing_columns, missing_numeric_cells, unseen_categories}` for OOD/serving monitoring. Tested in `test_pipeline_unseen_categories_missing_and_align`.

## 3. Candidate numerical treatments

Raw numeric; log transforms (`hist_impressions_log`, `hist_clicks_log`, `cookie_age_log`); ratios (`hist_ctr_raw`, `hist_ctr_smooth` fixed prior 0.10, `activity_per_day`); binary flags (`hist_clicks_zero`, `cookie_age_zero`, `cookie_history_contradiction`, `*_missing`); cyclical sin/cos. Scaling train-fit for linear/VW; trees raw scale.

## 4. Outliers and unusual values

- `feedback_bid` right-skewed (first-price dev max 1,243.75); Q4 uses pinball/quantiles, no arbitrary winsorization (would distort coverage). CTR numeric scaled; VW clipped [-6,6]; capped/bounded values kept; anomaly flags retained; no row deletion.

## 5. Categorical encoding

- LR: `OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist")`, train-only fit. Note: infrequent bucket exists only when training had infrequent categories; otherwise unseen at serving raises → pre-serve check via `align_serving_frame` report.
- CatBoost: raw string categoricals, ordered target statistics/boosting, unseen handled natively.
- LightGBM Q4: deterministic train vocabulary; unseen encoded -1 and **treated as missing** (categorical missing handling), not a separate bucket.
- VW: hashed namespaces `--hash all`, bit precision 22; `_tok` sanitizes/replaces non-safe chars and truncates to 80 chars (theoretical token-collision risk; empty-after-sanitize can yield an empty token; documented residual, not fixed this revision). Categorical features are emitted as `name=value` tokens; numeric-string identities such as `postal_code=37934` can be parsed by VW as numeric magnitude rather than a categorical identity (LR/CatBoost treat it categorically). One field; known minor adapter defect documented in Stage 10 §6, not fixed in this revision (would require VW reruns).

## 6. Free text vs categorical strings

No free text (`user_agent` parsed to browser/os families; raw UA optional categorical only). No text model.

## 7. Specialized representations

Multi-hot interests; cyclical time; Q4 hierarchical inventory group lookups (slot→url→domain→global); LightGBM quantile frame with bundled category state; VW hashed interaction spaces; isotonic calibration on dev_val for KPI comparison only (finalists frozen with raw probabilities, per `finalists_meta.json`).

## 8. Targets handled separately

- CTR binary `conversion` on served wins only.
- **Class weighting + probability correction (consistency note):** LR/CatBoost use `class_weight`/`class_weights` positive weights; VW uses importance weights; `ctr.prior_correct(p, weight)` implements `p / (w - (w-1)p)`. In the experiment scripts, weighted predictions are used for threshold/F1 sensitivity and `prior_correct` is applied where flagged; the weighting results are reported as sensitivity only, and **finalists are unweighted**, so no weighted-probability inconsistency affects finalist calibration. Residual: weighted probability correction was not applied identically across LR/CatBoost/VW sensitivity tables (VW adapts via weight + correction in predict_proba; LR/CatBoost evaluate weighted probabilities at threshold), so cross-family weighted comparisons are indicative, not exact — documented.
- Q4 target `feedback_bid` quantile loss (`objective="quantile", alpha=q`), q=0.8 fixed coverage target; second-price separated; no target encoding in CTR features.

## 9. Out-of-sample policies per semantic type

Every encoder/scaler/imputer/vocabulary/median/threshold/calibration/quantile lookup fit on train (or dev_val for threshold/calibration); never protected test. Unseen categorical/native/-1/hash; missing numeric train median; sparse URL slots hierarchical fallback; inner-dev unseen-domain cold-start evaluated. Finalists saved as complete stateful pipelines (`final_*.joblib/.cbm/.vw`); LightGBM quantile bundle now includes fitted `state` (category vocab, medians, q) and `predict_lightgbm_quantile` defaults to bundle state (fixed v2; `tests::test_price_quantiles_lightgbm_state_and_profit`).

## 10. Pipeline construction and serialization

- `pipeline.build_pipeline(alpha=...)` → sklearn `Pipeline([ColumnTransformer(num impute+scale, cat OneHotEncoder min_frequency=5), LogisticRegression])`.
- `ctr.make_lr_pipeline`, `ctr.fit_catboost`, `price.lightgbm_quantile_model`, `VWCTRAdapter.fit` implement stateful fit/predict.
- Serialization: joblib for sklearn/LightGBM/hierarchical/VW adapter; CatBoost `.cbm`; VW model file `final_vw.vw`; `final_vw_adapter.joblib` retains scalers/vocab and model path (absolute path — portability note; Stage 11 environment same path).
- **sklearn `alpha` evidence (v2):** environment has sklearn 1.10.0 (`results/pytest_output.txt`: python 3.12.16, sklearn 1.10.0, catboost 1.2.10, lightgbm 4.7.0, mlflow 3.19.0). In sklearn 1.10, `LogisticRegression(alpha=...)` is the documented L2 parameter (`C` deprecated; α=1/C); pipeline construction and all LR experiments succeed — reviewer concern from older sklearn does not apply. `test_price_quantiles_lightgbm_state_and_profit` and `test_pipeline_unseen_categories_missing_and_align` pass.

## 11. Representation size and cost

LR sparse one-hot hundreds–thousands of columns (min_frequency=5); combined 50 raw columns; 42 trials ~1 min dev CPU; CatBoost 200-500 iters ~seconds; VW 10 passes seconds/config; LightGBM 5 q-values fast on 62k rows. Local only.

## 12. Leakage and state consistency

- Fit only on train; thresholds/calibration only dev_val; protected path never read before Stage 11.
- **Protected-isolation evidence:** `scripts/prepare_and_eda.py` splits first and computes target aggregates dev-only; `eda.run_eda` filters `split != "protected_test"` (line 40); `eda.feature_target_eda` uses `dev_train` wins only (line 327); `scripts/run_ctr_experiments.py:67` filters protected; `price.fp_threshold_rows` filters protected; `scripts/run_price_and_profit.py:87,165` filter protected; `tests/test_data_pipeline.py` asserts split counts/disjointness/protected hash; no `results/protected_*` files and `scripts/evaluate_protected.py` unrun at Stage 09 time (original Stage 11 evaluation later ran `evaluate_protected.py` once; separate post-hoc revalidation used `evaluate_protected_challenger.py`). Earlier aggregate-only protected derivability disclosed in `03_data_discovery.md` §0.
- Negative-control shuffled labels AUC 0.4495 (`ctr_negative_control.json`).
- **Validation evidence (v2):** `.venv/bin/python -m pytest tests/test_data_pipeline.py -q` executed 2026-12-26 after final edits → 11 passed (`results/pytest_output.txt`); `scripts/verify_finalists.py` rerun after CatBoost refreeze → temporal LR AP 0.7143 / CatBoost 0.7277 / VW 0.7117 / blend 0.7346; Q4 hierarchical coverage 0.8043 pinball 1.5315, LightGBM 0.7808 / 1.4892. **Artifact hashes:** `results/finalists_hash_verification.txt` recomputes sha256 for all 6 finalist files vs `models/finalists_meta.json` → ALL_MATCH=True (6/6).
- Known residual risks: historical serving selection, Shopping provenance, `feedback_bid` censoring, viewability/session_depth availability unverified (ablated), VW token/postal/absolute-path notes.

## 13. Pipeline validation

- `tests/test_data_pipeline.py`: 11 tests pass — schema/row counts/unique id/domain sentinel; deterministic domain-disjoint chronological splits + split_domains persistence; protected file existence/hash + raw sha; dev-only integrity keys; leakage exclusions across configs + price features; exact feature formulas + postal normalization + sentinels; CTR served-only labels + first-price thresholds (n=91,356); feature catalog metadata/completeness; unseen categories/missing numeric/align_serving_frame; VW label/weight/leakage; Q4 quantiles/hierarchical fallback/LightGBM bundled state/profit formula; tracking smoke; LR lineage.
- End-to-end scripts run from raw CSV + `.venv`; results and hashes saved.

## Revision log
- v1 (2026-12-26): initial; review_id 11 `changes_requested`: sklearn alpha validity; LightGBM state not serialized; serving schema/OOD missing; VW token/empty-token risk; OOS wording (infrequent only if exists; LightGBM -1 missing not bucket); lineage wrong; weighted probability consistency; validation evidence not saved; artifact hash verification missing; protected isolation citations.
- v2 (2026-12-26): alpha evidence + pytest output with versions; LightGBM bundle state fixed + test; align_serving_frame added + test; VW token/postal risk documented; OOS wording corrected; lineage fixed; weighted correction residual documented; hash verification file ALL_MATCH=True; validation metrics updated after CatBoost 200-tree freeze; protected isolation citations; 11 tests passing.
