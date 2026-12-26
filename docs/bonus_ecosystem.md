# Bonus — Multi-bidder RTB ecosystem design

**Scope:** design only. The assignment dataset has no budget, propensity, creative or realized-revenue logs, so no online lift or pacing gain is claimed. This document extends the brief design into concrete components, interfaces, controls and rollback rules.

## 1. Design goals and non-goals

Goals: one eligible bid per auction, calibrated impression value, controlled exploration with propensity logging, budget and pacing safety, fast rollback, and auditable decisions. Non-goals: claiming multi-bidder synergy offline, training a bandit on unlogged counterfactuals, or skipping human approval for live traffic.

## 2. Architecture

```
request/context ──► shared point-in-time feature store (versioned, as-of joins)
                         │
        ┌────────────────┼─────────────────┬──────────────────┐
        ▼                ▼                 ▼                  ▼
  CTR bidder       value/ROI bidder   win-price bidder   cold-start fallback bidder
  (calibrated p)   (p × value)        (q80 + uncertainty) (conservative / no-bid)
        └────────────────┴─────────────────┴──────────────────┘
                         ▼
             policy router + exploration controller
             (eligibility, experiment assignment, propensity log)
                         ▼
             arbiter (one bid, budget/pacing shadow price,
                      shading, dedupe, reserve/floor checks)
                         ▼
             auction adaptor (FIRST_PRICE / SECOND_PRICE rules)
                         ▼
             outcome + delayed-label event log ──► monitoring / learning loop
```

Components and contracts:

1. **Feature service.** Every feature carries source, as-of rule, freshness, version and availability flag. Missing/unverified features (for example Shopping, viewability) trigger explicit fallback or no-bid, never silent imputation. Cache keys include feature version.
2. **Bidder specialists.** Each bidder returns candidate bids with: bid CPM, calibrated click or conversion probability plus uncertainty, expected value, eligibility/consent status, model ID, expiry and diagnostics. Bidders never submit directly to the exchange.
3. **Router and arbiter.** Router chooses active candidate set; arbiter enforces one bid per auction. Arbitration score is expected surplus `E[value] × P(win | bid, context) − bid/1000` (or the contractual objective), adjusted by pacing shadow price and risk penalty. Deterministic tie-break by policy ID and version. Duplicate or correlated bids are collapsed into one candidate before submission.
4. **Pacing and budgets.** A per-campaign/account budget ledger reserves spend atomically before submission and reconciles on win/auction outcome. A controller adjusts a shadow price or probabilistic throttle using forecast traffic and remaining budget (PID or proportional-integral update per time bucket). Hard caps and no-bid guardrails override every bidder. Budget races are prevented by reservation/transaction semantics.
5. **Auction mechanics.** First-price and second-price paths are separate. First-price uses win-probability/quantile shading and reserves risk margin; second-price uses value-based truthful bidding subject to floor/reserve checks. `feedback_bid` or historical thresholds are not treated as causal market-clearing prices.
6. **Exploration controller.** Assigns policies with known probability within strata (auction type, Shopping flag, inventory-support bucket, device/geo). Supports shadow traffic (log-only), epsilon-greedy or Thompson sampling over a small vetted policy set, and capped exploration budget. Each decision logs `propensity = P(policy | context)`, assignment seed/arm and whether the row is control, shadow or serving. Exploration never bypasses budget, consent or eligibility guards.

## 3. Exploration/exploitation and evaluation

- **Offline first:** replay only with logged propensities. Estimate policy value with IPS/SNIPS or doubly robust estimators, report overlap/effective sample size and clip extreme weights. No propensity logging in the current CSV means the current replay stays a scenario model.
- **Online experiments:** shadow → small randomized A/B (for example 5%) → staged ramp. Randomize at request level for independent auctions; use switchback/time-cluster randomization when budget or auction interference couples requests. Pre-register primary metric (realized net surplus per 1,000 requests = realized clicks × R − realized spend) and guardrails (win rate, spend vs budget, latency, calibration, non-Shopping recall, no-bid rate).
- **Exploration policy:** start with a fixed incumbent plus a few candidate policies (fixed bid, empirical quantile, value-aware shading, no-bid fallback). Use contextual Thompson sampling or epsilon-greedy with a hard exploration floor and daily regret/guardrail review. Stop rules: budget cap, calibration drift, guardrail breach or sequential test boundary.

## 4. Logging schema (minimum)

One immutable decision event per request: request/auction ID (hashed), timestamp, context snapshot reference and feature/model versions; candidate bidder outputs and scores; chosen policy/arm, propensity, randomization seed/stratum; final bid, auction type, reserve/floor, budget state and pacing shadow price; outcome (win, clearing price if available, click/conversion delayed event key); latency and fallback/no-bid reason. Outcome joins must be idempotent and late labels handled without rewriting past decisions.

## 5. Monitoring and alerts

- **Calibration/ranking:** ECE/Brier/log loss overall and by segment/domain/support; AP/AUC; expected vs observed clicks; Shopping and Non-Shopping slices.
- **Pricing/coverage:** realized vs target win rate pooled and per slot/support bucket; pinball/proxy coverage; unseen-domain rate; cold-start fallback share.
- **Economics/pacing:** realized surplus, spend, ROI, budget utilization, pacing error, throttle rate, no-bid rate, bid distribution, reserve violations.
- **System:** p50/p95/p99 decision latency, timeout/error rate, feature freshness, model load, queue depth.
- **Experiments:** propensity distribution, overlap/ESS, arm imbalance, sequential test alpha spending.
- **Drift/data quality:** feature distribution shifts, missingness/sentinel spikes, label delay, provenance anomalies (for example zero-age-cookie contradictions).

## 6. Rollout and rollback

1. Offline validation and shadow mode with full decision logs; compare to incumbent without serving.
2. Canary 1–5% traffic with explicit guardrails and automatic stop if calibration/latency/spend breach thresholds.
3. Ramp 25% → 100% after pre-registered success criteria; keep holdout/control slice.
4. Rollback: version-pinned model/feature artifacts, one-flag kill switch to incumbent or no-bid, automatic revert on guardrail breach, replayable decision logs, documented incident owner and post-incident review. Never deploy directly from notebook/model experiment output.

## 7. Failure modes and mitigations

| Failure | Mitigation |
|---|---|
| Correlated/duplicate bidders | one arbiter, dedupe by campaign/auction, portfolio-level caps |
| Budget races | atomic reservation ledger, per-campaign limits, pacing shadow price |
| Feedback loops / selection bias | randomized exploration, propensity logging, holdout, OPE overlap checks |
| Stale/cached features | freshness checks, versioned feature store, fallback/no-bid on stale data |
| Calibration drift | segment/support monitoring, challenger retraining with approval gates |
| Auction-rule mismatch | separate first/second-price paths, floor/reserve checks |
| Latency spikes | timeout budgets, lightweight fallback bidder, precomputed features |
| Silent failures | canary, guardrail alerts, circuit breakers, rollback drill |

## 8. Handoff metrics

Shadow/online success needs realized net surplus lift with confidence interval excluding zero, no guardrail breach, calibrated probabilities across segments, latency within SLA, and stable coverage by support bucket. Until those logs exist, report the current profit replay as modeled scenario evidence only.
