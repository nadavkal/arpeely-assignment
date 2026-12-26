# Arpeely RTB Assignment — Summary

**Project:** independent ML research on the Arpeely Senior Data Scientist home assignment (`data/data_assignment_v2.csv`, 249,232 rows × 27 cols, one UTC day 2021-02-01).
**Process:** AIE-MDLC Stages 1–11 (no Stages 12–15). Protected 20% unseen-domain holdout sealed until Stage 11 human approval.

**Headline:** On this one-day sample, CTR is mainly a Shopping-interest signal, while Q4 is an inventory-support problem: empirical quantiles hit the coverage target on supported inventory and collapse to the global threshold on unseen domains. Profit replay is a scenario model of that trade-off, not a production forecast.

## Deliverables

| Deliverable | Path |
|---|---|
| Technical report (Q1–Q4 + bonus) | `REPORT.md` |
| Executable notebook (36 cells; standalone embedded summary snapshot + dev computations + protected summary/challenger) | [`Arpeely_Home_Assignment.ipynb`](Arpeely_Home_Assignment.ipynb) |
| Reproducible code | `src/arpeely/`, `scripts/` (challenger: `scripts/run_challenger_experiments.py`; protected revalidation: `scripts/evaluate_protected_challenger.py`; reconciliation: `scripts/check_summary_reconciliation.py`) |
| Single-source summary metrics + embedded notebook snapshot | `results/assignment_summary.json` |
| Tests (18 passing) | `tests/test_data_pipeline.py`, output `results/pytest_output.txt` |
| Frozen finalists + metadata/hashes | `models/final_*`, `models/finalists_meta.json`, `results/finalists_hash_verification.txt` |
| MDLC stage artifacts | `docs/stages/01_business.md` … `10_modeling.md` |
| MDLC assessment | `MDLC_ASSESSMENT.md` |
| Results/figures | `results/`, `figures/` |

## Data and evaluation design

- Raw SHA-256 `7a435eaebbc957385e0bc2b9f0198f7215cfb3c837098bb313b5ea05e408c43c`; 8,636 domains (incl. missing sentinel `MISSING`).
- Deterministic 20% unseen-domain protected test (1,727 domains, 52,976 rows, seed 42). Remaining 80% domains split chronologically 70/15/15: `dev_train` 137,379 / `dev_val` 29,438 / `dev_temporal` 29,439.
- Dev funnel: 196,256 requests → 98,836 bidded → 36,928 wins → 3,360 clicks (9.10% CTR). Shopping: 5,675 wins / 3,017 clicks (53.16%) vs Non-Shopping 31,253 / 343 (1.10%); 89.79% of clicks from 16.30% of requests.
- CTR label only on served (`won_bid==1`) rows; post-outcome/ID fields excluded. Win-price target = `feedback_bid` proxy on FIRST_PRICE participated rows (dev n=91,356), noisy (99.76% agreement with won), selection-on-participation caveat; second-price reported separately.

## Key findings (dev; protected test scored once in Stage 11)

- **Q1/Q2 CTR:** Shopping dominates; a Shopping-only LR reaches temporal AP 0.513 and removing Shopping drops combined LR temporal AP 0.704 → 0.415. However, user-history + non-Shopping interest features add positive lift in the no-Shopping ablation over context-only: temporal AP 0.235 → 0.415, paired bootstrap lift +0.180 [0.144, 0.216]. The context-only no-user-history fallback reaches temporal AP 0.235 / AUC 0.729. User-history numerics weak alone (AUC ~0.49–0.52); context + multi-hot interests + inventory dominate. Missingness (device_brand/model 47.96%) is informative; zero-age cookie/history contradiction is common but has similar CTR (8.84% vs 9.36%), suggesting synthetic/misjoined history rather than the Shopping gap driver—verify lineage and as-of join.
- **Models (dev_val fit-selection, dev_temporal confirmation):** LR α30 val LL 0.1559 / temporal AP 0.7043; CatBoost val 0.1580 / temporal AP 0.7155; VW FTRL adapter (namespaces, hashing bit 22, FTRL, L2, interactions grid, importance weights) val 0.1614 / temporal AP 0.7012; blend LR+CatBoost val 0.1543 / temporal AP 0.7247. Rolling folds: CatBoost best mean log loss 0.1317; bootstrap CIs overlap (blend vs CatBoost AP diff CI crosses 0). **Baseline choice:** ship LR first (protected AP 0.6912 vs blend 0.6889, ECE 0.0054 vs 0.0073); add blend only on fresh-data evidence.
- **Dev-only CTR challenger:** per-segment recency-weighted isotonic fit on dev_val + segment thresholds reaches dev_temporal AP 0.7247, overall ECE 0.0063, Shopping ECE 0.0199, Non-Shopping recall 0.268; overall F1 0.615 vs 0.704 global; blend−LR paired AP difference +0.0205, CI [0.0065, 0.0385].
- **Post-hoc protected revalidation (user-authorized; separate from frozen Stage 11 outputs):** dev challenger did not transfer: calibrated protected AP 0.6887 (raw 0.6889), ECE overall 0.0105, Shopping ECE 0.0708, Non-Shopping recall 0.021 (2 TP / 43 FP / 93 FN); global threshold recall 0.885, segment policy F1 0.739. Q3 no-Shopping lift transferred positively: protected AP 0.197 → 0.434, paired bootstrap +0.234 [0.196, 0.266]. Q4 shrunk hierarchy still collapsed to global on unseen domains: coverage 0.7659, pinball 2.1775. Frozen Stage 11 artifacts remain untouched; revalidation recorded in `results/protected_challenger_metrics.json`.
- **Held-out gate closure (dev-only diagnostics; `results/domain_shift_diagnostics.json`, H-006/D-005):** inner-dev 3-seed domain holdout gives unseen-domain Shopping ECE ≥0.050 across configs; resampling dev_temporal Shopping predictions to protected n=1,575 has mean ECE 0.029 and P(ECE≤0.02) 6.5%–9.4% even if perfectly calibrated; 2,000 dev 222-domain draws give Q4 coverage mean 0.7966 SD 0.0280 with protected 0.7659 at the 14.8th percentile. Protected Q2 Shopping ECE≤0.02 and Q4 80% coverage are formally unmet for honest dev-selected candidates; further protected tuning stopped.
- **Segments/weighting:** shared models beat specialists on Non-Shopping (343 dev / 56 temporal clicks, underpowered); class weighting shifts F1 threshold but not ranking; finalists unweighted/raw probabilities.
- **Q4 win price:** q=0.8 fixed coverage target. Temporal: global pinball 2.137/cov 0.815; domain 1.618/0.8005; hierarchical 1.594/0.8001; LightGBM 1.491/0.750 (undercovers). Per-slot supported (133 slots) hierarchical cov 0.795/gap 0.085; inner-dev cold-start cov 0.667 (empirical) / 0.699 (LightGBM). Five-seed dev-only check: global test coverage mean 0.797 (range 0.735–0.856), device shrinkage 0.795 (0.730–0.853), calibrated multiplier 0.821 (0.732–0.917) with worse pinball — no stable fix. **Dev-only price challenger:** support-shrunk hierarchy (min_support 5, k=5, selected on dev_val) reaches temporal coverage 0.8008/pinball 1.456, supported per-slot coverage 0.797/gap 0.082; unseen-domain cold-start remains unstable; protected frozen coverage remains 0.7659 (hierarchical/global) and 0.7398 (LightGBM).
- **Expected profit (simulated, R=$1/click, first-price threshold rows):** global_q80 42,465 surplus/1,000 rows (gross return 16.3×); hierarchical 41,997 (12.2×); value-aware LightGBM grid 46,940 (23.4×). Scenario only — no observed revenue/fees; selection bias.
- **Frozen finalist temporal verification:** LR AP 0.7143/LL 0.1378; CatBoost 0.7277/0.1350; VW 0.7117/0.1374; blend 0.7346/0.1348; Q4 hierarchical cov 0.8043/pinball 1.5315, LightGBM 0.7808/1.4892. Hashes 6/6 match metadata.
- **Stage 11 protected (unseen-domain, frozen finalists, single exposure under human approval id 1):** LR AUC 0.9477/AP 0.6912/LL 0.1481/ECE 0.0054; CatBoost 0.9434/0.6637/0.1495/0.0066; VW 0.9435/0.6688/0.1532/0.0090; blend 0.9470/0.6889/0.1480/0.0073; baseline AP 0.1046; paired domain-bootstrap AP CIs cross 0 (no winner). Shopping segment ECE 0.042–0.067; Non-Shopping frozen-threshold recall 0 (95 clicks missed, small sample). Q4 hierarchical equals global on unseen domains: coverage 0.7659/pinball 2.1775; LightGBM 0.7398/1.9846 (target 0.80). Simulated R=$1 net: global/hier 46,060/1,000 rows (ROI 18.69×), LightGBM 42,645 (15.31×). **Assessment: offline analysis complete; production use requires fresh-data validation** (cold-start price recalibration, segment calibration/threshold policy, Shopping provenance audit, shadow/online validation).
- **Bonus:** multi-bidder router design (deterministic policy layer, shared pacing/state, logging propensities, OPE/AB/switchback guardrails); no propensities/budgets in data → design-only.

## Key limitations

One-day single table; no revenue/fees/creative/repeated-user panel/propensity logs/budgets. Shopping provenance and viewability/session_depth pre-bid availability unverified (sensitivity ablation run: temporal AP 0.704→0.695–0.704, val LL 0.1559→0.1602). `feedback_bid` proxy/censored. Single split/seed for finalists; dev_temporal reused across trials (mild optimism). Earlier full-file aggregate label counts were briefly derivable in v1 — disclosed in `docs/stages/03_data_discovery.md` §0; v2 pipeline computes dev-only aggregates. Protected test exposed once in Stage 11 under human approval id 1 and later post-hoc revalidated with explicit user permission; original Stage 11 artifacts remain hash-pinned and unchanged. Caveat kept as residual limitation; `docs/stages/11_evaluation.md` has full verdicts.
