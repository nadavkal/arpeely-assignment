# MDLC Assessment — Arpeely RTB Project (Stages 1–11)

**Store:** `.mdlc/mdlc.sqlite3`; **MLflow-compatible logs:** `.mdlc/mlflow/mlruns` (experiments `arpeely-ctr`, `arpeely-ctr-analysis`, `arpeely-price-profit`, `arpeely-finalists`, `arpeely-tests`).
**Scope:** user instructed MDLC Stages 1–11 only; Stages 12–15 not run. Core plugin not modified. All MDLC runs cost 0 (no budgets configured; `budget_limit=0`).

## Stage status

| Stage | Artifact | Independent review history | Gate |
|---|---|---|---|
| 1 Business discovery | `docs/stages/01_business.md` v4 | 4 rounds; final pass (review_id 4, `ses_d4e6b67ddffeY13OjfvHnajYNT`) | **passed** |
| 2 Literature | `02_literature.md` v2 | v1 `changes_requested` (id 5); v2 pass (id 14, `ses_d4e568f17ffeRnSUK9fMOgcGEB`) with minor metadata notes | **passed** |
| 3 Data discovery | `03_data_discovery.md` v2.2 | v1 `changes_requested` (id 8); v2 `changes_requested` (id 16); v2.2 pass (`ses_d4e4fe7bfffeGp0lZdmkrJYeiy`) | **passed** |
| 4 EDA | `04_eda.md` v2 | v1 `changes_requested` (id 9); v2 pass (`ses_d4e568f10ffe64iZ1q3I4wNJh9`) | **passed** |
| 5 Data preparation | `05_data_preparation.md` v2.1 | v1 `changes_requested` (id 10); v2 pass + v2.1 confirm (`ses_d4e53356effe4N1kf6gyr5W7lu`) | **passed** |
| 6 Features | `06_features.md` v2.1 | v1 `changes_requested` (id 6); v2 pass + v2.1 confirm (`ses_d4e533566ffeqWPYTF84Mz7knh`) | **passed** |
| 7 Feature-target EDA | `07_feature_target_eda.md` v2.1 | v1 `changes_requested` (id 7); v2 pass + v2.1 confirm (`ses_d4e533565ffejkmGLvqRjGCTjg`) | **passed** |
| 8 Feature selection | `08_feature_selection.md` v2.1 | v1 `changes_requested` (id 12); v2 `changes_requested` (id 23); v2.1 pass (`ses_d4e4d2fcfffeLlI0uOPiRw0u5v`) | **passed** |
| 9 Preprocessing | `09_preprocessing.md` v2 | v1 `changes_requested` (id 11); v2 pass (`ses_d4e4fe7b4ffee1jbPp1o9y50Wv`) | **passed** |
| 10 Modeling | `10_modeling.md` v2 | v1 `changes_requested` (id 13); v2 pass (`ses_d4e4fe7b3ffeM1zyNFGjuPitNF`) | **passed** |
| 11 Final evaluation | `11_protocol.md` v1 frozen pre-exposure; `11_evaluation.md` v1; script run `run_9f0771f1ec29` | protocol pre-exposure review `changes_requested` (`ses_d4e4bb84fffeFvRs0DnAQpPLGi`, evaluator script gaps fixed before run); final adversarial review **pass** (`ses_d4e4775aeffecz7pj38kC54UXX`, minors fixed) | **passed** |

## Decisions and governance

- Rulebook v1–v4 in `01_business.md`; decisions `D-001`..`D-004` recorded `status: proposed` (expected net surplus objective; unseen-domain protected holdout vs prep chronological holdout; `feedback_bid` noisy threshold proxy/censored; Shopping conditional policy). Owner is project/candidate owner `human:nadav-macbook` (not Arpeely); no fabricated approvals.
- Human approval id 1: gate `testset_exposure`, decision approved, actor `human:nadav-macbook`, conditions: split design + early full-file disclosure accepted **with caveat** (residual limitation); `D-002` updated to approved. No Stage 12+ approvals.
- Protected testset designated (`protected_unseen_domains`, verified SHA-256 matches `results/split_meta.json`); protocol frozen before exposure. Original Stage 11 read `data/processed/protected_test.csv` once for frozen evaluation (`scripts/evaluate_protected.py`, `run_9f0771f1ec29`, `--uses-testset`, cost 0); later user-authorized post-hoc revalidation read it separately via `scripts/evaluate_protected_challenger.py` and wrote `results/protected_challenger_metrics.json` without overwriting pinned Stage 11 outputs. Post-hoc diagnostics also inspect protected results only for comparison; dev tuning never uses protected rows. Frozen hashes 6/6, `tree_count_=200`, testset SHA verified, ECE assertions true. Protected results: CTR LR/blend best (AP 0.6912/0.6889, LL 0.1481/0.1480, ECE 0.005–0.007), catalog over baseline AP 0.1046; Shopping segment ECE 0.042–0.067; Non-Shopping frozen-threshold recall 0 (95 clicks); price hierarchical==global on unseen domains coverage 0.7659/pinball 2.1775, LightGBM 0.7398/1.9846; simulated R=$1 net surplus corrected to $46.06 (global/hier) vs $42.65 (LightGBM) per 1,000 rows after the deterministic unit fix (original unscaled protected file hash-pinned; see `docs/remediation_issue_log.md`). Overall verdict **Conditionally accepted** (offline evidence only). Caveats: recorded `protected_integrity.json` `device_brand_missing_rate`=0.0 computed post-sentinel fill (invalid; doc discloses; script patched for future runs, not rerun); single-exposure claim rests on run id/code inspection.

## What independent review changed (evidence of gate value)

- Stage 3/4: caught protected aggregate exposure from v1 full-file target counts → pipeline now splits first, computes dev-only aggregates, full-file counts removed from docs, disclosure + split-stands pending human acceptance recorded.
- Stage 5/6/9: caught `postal_code` `.0` normalization no-op (fixed + test), inaccurate "not inspected" wording, missing serving/OOD alignment (`align_serving_frame`), LightGBM quantile state not serialized (fixed + test), missing validation/hash artifacts (`results/pytest_output.txt`, `results/finalists_hash_verification.txt` ALL_MATCH=True 6/6).
- Stage 8/10: caught q=0.8 claimed val-selected (corrected to fixed business target; invalid cross-q pinball selection documented), CatBoost finalist 500 vs 200 tree mismatch (refrozen at 200, `tree_count_=200`, meta updated), missing uncertainty quantification (bootstrap/paired/rolling folds/backward path added), backward recovery logic bug (fixed; retained best 0.15384, no recovery readd improves), overstated VW grid, unmanifested legacy blend model (moved to `models/legacy/`), selection-margin optimism disclosed.
- Stage 2: expanded KB contract fields, candidate records C-01..C-08, auditable search ledger, phase taxonomy, citation corrections, named drops, revision log.

## Post-hoc protected revalidation (user-authorized)

After the original Stage 11 outputs were locked (hashes pinned in `results/protected_artifact_hashes.json`), the user explicitly authorized revalidating the development challenger on the spent protected holdout for this exercise. Original protected files were not overwritten. New evidence is `results/protected_challenger_metrics.json` (script `scripts/evaluate_protected_challenger.py`):

- Dev segment calibration did not transfer: protected blend AP 0.6887, overall ECE 0.0105, Shopping ECE 0.0708, Non-Shopping recall 0.021 (2 TP / 43 FP / 93 FN); frozen LR remains AP 0.6912 / ECE 0.0054 / Shopping ECE 0.0423.
- Q3 no-Shopping lift transferred: protected AP 0.197 → 0.434, bootstrap +0.234 [0.196, 0.266].
- Q4 support-shrunk hierarchy still collapsed to global on unseen domains: coverage 0.7659, pinball 2.1775.
- Separate post-hoc all-dev model diagnostics (not a dev-selected finalist) showed protected AP 0.7028 for an LR+CatBoost blend, but model/blend choices used protected observations; treat as diagnostic only.
- Domain-shift/noise diagnostics (`scripts/domain_shift_diagnostics.py`, `results/domain_shift_diagnostics.json`, `H-006` resolved, `D-005` proposed): inner-dev 3-seed domain holdout gives unseen-domain Shopping ECE ≥0.050 across configs; resampling dev_temporal Shopping predictions to n=1,575 gives mean ECE 0.029 and P(ECE≤0.02) 6.5%–9.4% even for perfectly calibrated probabilities; 2,000 dev 222-domain draws give Q4 q80 coverage mean 0.7966, SD 0.0280, with protected 0.7659 at the 14.8th percentile. Protected Q2 Shopping ECE≤0.02 and Q4 coverage 0.80 are formally recorded as unmet for dev-selected candidates; no further protected tuning.
- Assignment package: notebook has 38 cells (with embedded standalone summary snapshot: 23 tables, 4 figures); `scripts/check_summary_reconciliation.py` and `python -m pytest tests/test_data_pipeline.py -q` (19 passed) verify source reconciliation, diagnostics and artifact hashes. **Post-Stage-11 remediation** added `docs/remediation_issue_log.md`, `docs/bonus_ecosystem.md`, `docs/mdlc_missed_error_review.md`, `scripts/verify_business_semantics.py`, corrected dev/protected profit artifacts, and development-only audits for Shopping/features/evaluation/business/pricing/policy replay/production benchmark; original splits, frozen models, predictions and protected Stage 11 outputs preserved. Independent remediation reviews: implementation/compliance review ID 34 PASS; scientific/statistical/economic review ID 35 PASS. README updated with corrected results, deliverables, verification and limitations.

## Final submission polish (2026-12-26)

- Reconciled three evaluation layers in main docs/notebook (original frozen evaluation; dev-only challenger thresholds Shopping 0.3350 / Non-Shopping 0.0465; authorized post-hoc protected revalidation thresholds 0.3905 / 0.1616; difference due to calibrator refit on train+val finalist predictions vs selection-time train-fit blend predictions, both selected on dev_val only; no protected tuning).
- Production recommendation separates preferred LR architecture from unverified full-feature configuration; added dev-only conservative verified request-time baseline (`scripts/verified_prebid_baseline.py`, `results/verified_prebid_baseline.json`: temporal AP 0.2032 / AUC 0.7101 / ECE 0.0148 / F1 0.2839); labelled benchmark as local batch throughput on 2,000 rows, not request latency/SLA.
- Notebook now 44 cells with core implementations live (split assignment, user-history parser/cookie/hour features, LR pipeline + feature-set selection loop, empirical quantile/hierarchical fallback/metrics, corrected profit replay); live vs embedded/saved cells labelled distinctly; dev-only sample displays; standalone execution outside repo skips cleanly (0 errors).
- `scripts/verify_business_semantics.py` parameterized (`--results-dir`, `--output`, `--revenue-scenario`, `--max-breakeven`, `--max-summary-net-per-1000`, `--summary-profit-key`, repeatable `--audit-file`); manifest pin required; override and failure-mode tests added; relative results path recorded. Reusable MDLC improvements documented in `docs/mdlc_missed_error_review.md`.
- Submission polish: REPORT.html/SUMMARY/README/main notebook prioritize scientific findings and business implications; internal MDLC process details kept in MDLC_ASSESSMENT.md/docs; public-repo/company-data sharing warning added.
- Verification: 19 tests pass (`results/pytest_output.txt`); summary reconciliation passes (23 tables/4 figures); business-semantics gate pass; standalone notebook 44 cells 0 errors; protected artifact hashes 10/10 unchanged; no `/Users/` path or "Stage 11" labels in notebook.
- Independent limited-context reviews: scientific consistency review ID 36 PASS; reproducibility/compliance reviews ID 37/38 CHANGES_REQUESTED (notebook core code visibility, path leak, gate flag forwarding/testing, labels, wording) then ID 39 PASS after fixes.

## Revalidation/versioning notes

- `mdlc artifact update` marks all higher-stage artifacts stale; after edits, artifacts were re-versioned in ascending stage order. Stages 4–7 and 9–10 have metadata-revalidation pass records referencing their passing reviewer sessions (content unchanged between pass and revalidation, except Stage 8 which was re-reviewed on changed content).
- Stage 8 v2.1 passed re-review; gates 8 → 9 → 10 completed in order.
- `final_vw_adapter.joblib` stores an absolute model path (portability note); `models/legacy/` excluded from `finalists_meta.json` and Stage 11 loading.

## Final verdict

- Stages 1–11 gates all **passed**; Stages 12–15 intentionally not run per scope.
- Stage 11 overall: **Conditionally accepted** (scientific conditional, business simulated-only conditional, risk conditional, operational conditional).

## Known assessment gaps

- Single chronological split + single seed for finalists; rolling folds are stability checks only; dev_temporal reused across trials (mild optimism) — protected test decisive.
- `feedback_bid` proxy/censoring; Shopping provenance; viewability/session_depth availability unverified (sensitivity ablation); no revenue/fees/propensities/budgets/repeated-user panel.
- No nested outer folds, no multi-seed refits, no permutation/SHAP importance, no alternative-path backward search (patience 3 local-budget choice).
- Early full-file aggregate label exposure cannot be un-seen; disclosed; human acceptance required before Stage 11.
