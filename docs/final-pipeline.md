# Arpeely RTB — Final Pipeline

```mermaid
flowchart TB
    raw["<b>01 · Raw auction requests</b><br/>249,232 rows · one UTC day"] --> split["<b>02 · Check data and split by domain</b><br/>80% of domains for development · 20% held out"]
    split --> features["<b>03 · Build pre-bid features</b><br/>Dev domains: chronological 70 / 15 / 15 split<br/>User history, interests, inventory and device<br/>Exclude outcome fields from model inputs"]
    split -.-> holdout["<b>Protected holdout</b><br/>52,976 requests from unseen domains<br/>Outcomes reserved for Stage 11"]

    features --> ctr["<b>04A · Predict click probability</b><br/>Train on served impressions only<br/>Logistic regression, CatBoost, Vowpal Wabbit<br/>and a 50/50 LR + CatBoost blend"]
    features --> price["<b>04B · Estimate a bid for 80% coverage</b><br/>First-price bids with a price proxy<br/>Hierarchical quantiles: slot → URL → domain → global<br/>Compare with LightGBM quantile regression"]
    ctr -.- shopping["<b>Shopping drives most clicks</b><br/>913 of 1,008 holdout clicks<br/>Pre-bid feature availability unverified"]
    ctr --> replay["<b>05 · Simulate expected surplus</b><br/>Combine predicted click value and bid cost<br/>Replay bids against the observed price proxy<br/>Scenario results only · no measured profit"]
    price --> replay

    replay --> freeze["<b>06 · Validate and freeze finalists</b><br/>After development checks, refit on train + validation<br/>Lock model files, thresholds and scoring rules"]
    freeze --> test["<b>07 · Score once after human approval</b><br/>CTR average precision: 0.689 blend vs 0.105 baseline<br/>Positive simulated surplus at $1 per click<br/>No tuning on protected outcomes"]
    holdout -.-> test
    test -.- nonshopping["<b>Non-Shopping: zero recall</b><br/>Global thresholds missed all 95 clicks<br/>in this group on the holdout"]
    test -.- cold["<b>Cold-start price target missed</b><br/>76.6% hierarchical / global<br/>74.0% LightGBM · target 80%"]
    test --> verdict["<b>08 · Conditionally accepted</b><br/>Offline evidence only · MDLC stages 1–11 passed"]

    classDef base fill:#F1F5F9,stroke:#94A3B8,color:#10243A,stroke-width:1.5px;
    classDef ctrTrack fill:#E1EEFF,stroke:#3771B7,color:#12335B,stroke-width:2px;
    classDef priceTrack fill:#FFF1D3,stroke:#B47719,color:#533609,stroke-width:2px;
    classDef decision fill:#DFF5EB,stroke:#31856B,color:#113C32,stroke-width:2px;
    classDef hold fill:#F0EEFF,stroke:#7863B0,color:#372961,stroke-width:1.5px;
    classDef warning fill:#FFF0F0,stroke:#C96969,color:#6B2525,stroke-width:1.5px;
    class raw,split,features,freeze base;
    class ctr ctrTrack;
    class price priceTrack;
    class replay,test,verdict decision;
    class holdout hold;
    class shopping,nonshopping,cold warning;
```

[Presentation PNG](../figures/final-pipeline.png) · [Stage 11 evaluation and evidence](stages/11_evaluation.md)

Shopping and Non-Shopping were evaluated separately. The frozen CTR models were shared; dedicated models were tested during development and did not improve the comparison.

Evaluation covers one day. Early full-file aggregates were seen before the holdout was locked.

**Post-Stage-11 remediation (2026-12-26):** corrected profit replay units (dev R=$1 $42–$47 per 1,000 eligible rows; protected $22–$46 depending on policy), added development-only audits for Shopping/features/evaluation/business/pricing/policy replay and a local production benchmark, expanded the bonus ecosystem design, and documented the MDLC missed-error review. Protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain unmet for honest dev-selected candidates. See [`docs/remediation_issue_log.md`](remediation_issue_log.md).
