# Stage 11 — Pre-exposure Evaluation Protocol (v1, frozen before protected access)

**Artifact:** `stage11-protocol`; **date:** 2026-12-26; **status:** frozen pre-exposure; protected data not yet read.
**Protected set:** `data/processed/protected_test.csv`, name `protected_unseen_domains`, SHA-256 `6429b189326835f7509b0b7153af21692d86ebff5112110749619c0a1bbbc96e` (matches `results/split_meta.json`), 1,727 held-out domains, 52,976 rows (20% unseen domains, seed 42, split before any tuning; domain-disjoint from dev; timestamps span the full day because domain holdout is not temporal).
**Exposure:** read only by `scripts/evaluate_protected.py` in a single Stage 11 `mdlc run start --uses-testset` run after human `testset_exposure` approval. No fitting, tuning, feature selection, threshold adjustment, recalibration, or finalist change on protected rows. Diagnostic isotonic calibrator is fit on `dev_val` only and applied to protected.

## Frozen candidates (hashes in `results/finalists_hash_verification.txt`, ALL_MATCH=True)

- CTR (frozen on dev_train+dev_val, raw probabilities, thresholds from dev_val): LR α=30; CatBoost 200 trees/depth 6/lr 0.05; VW FTRL adapter (bit 22, α 0.02, L2 1e-4, 10 passes, no interactions, namespaces u/i/c/d/t, importance weights); blend 0.5×LR + 0.5×CatBoost. Baselines: constant prevalence.
- Win price q=0.8 (first-price, bidded=1, observed `feedback_bid`, frozen empirical lookups/LightGBM): hierarchical fallback slot→url→domain→global (min support 20); LightGBM quantile. Baselines: fixed bids 1.0, 2.0, global q80.
- Profit replay: `win × (1000 × p_click × R − bid)`, R ∈ {$0.50, $1.00, $2.00}, same rows for all policies; scenario only.

## Pre-registered metrics (primary and secondary)

- CTR (served rows, `won_bid==1`): primary AP and log loss; secondary ROC-AUC, Brier, ECE, precision/recall/F1 at frozen thresholds. No post-test winner promotion; report all four candidates and paired cluster-bootstrap comparisons (by domain, 300 resamples, seed 42) vs blend/CatBoost.
- Price: primary coverage gap at q=0.80 and pinball loss; secondary per-URL-slot coverage (support ≥20 rows) and sparse-slot pooled coverage.
- Segments: Shopping present vs absent (CTR, calibration, thresholds); report counts and small-sample warning for Non-Shopping.
- Profit: simulated net surplus/1,000 rows and gross ROI by policy and R; no claim of measured profit.
- Evidence classification per Stage 11 §12: measured on protected set vs inferred/simulated/assumed.

## Acceptance rules (from Stage 1 v4 and Stage 10 locked contract)

- Scientific: must-pass = frozen finalists load unchanged (hash + tree count), produce valid probabilities/bids on unseen domains, beat constant baseline, and show no catastrophic calibration failure (ECE < 0.05 declared diagnostic bound); calibrated well (ECE ≤ 0.02 target from dev). Degradation vs dev_temporal is reported, not hidden; no threshold or model changes allowed here.
- Business: simulated surplus positive at R=$1 under stated assumptions for selected policy; scenario only (no revenue fields in data).
- Risk/operational: Shopping dependence and unverified pre-bid availability remain flags; serialization/serving parity verified in Stage 9 tests; single-day/domain-holdout limits remain.
- Overall outcomes per Stage 11 spec: Accepted / Conditionally accepted / Rejected / Insufficient evidence / Returned upstream. Expected overall: Conditionally accepted at best (offline evidence only; production/shadow validation required).
- Any failure returns upstream; protected data would remain exposed and not reusable as fresh holdout.

## Evaluation-integrity checks before scoring

Hash verification of all 6 finalists vs `models/finalists_meta.json`; testset hash verify via `mdlc testset verify`; confirm no protected paths in training scripts (`ctr.py`, `run_ctr_experiments.py`, `fit_finalists.py`, `price.py` defaults exclude protected); check protected funnel counts and Shopping share; report class/cookie/viewability profile vs dev for representativeness (measured only, no tuning).

## Known prior exposure disclosure

Earlier full-file aggregate label counts were briefly derivable in v1 docs/pipeline (disclosed in `03_data_discovery.md` §0); v2 computes dev-only aggregates. No model, feature, threshold or selection used protected rows. Split-stands decision requires human acceptance; protected results are reported with this caveat.
