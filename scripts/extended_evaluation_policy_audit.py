"""Development-only validation-regime, calibration-refit, policy-replay and economics audit.

Never loads or scores protected_test.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, price, tracking  # noqa: E402

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
ALPHA = 30.0
SEED = data.SEED


def metrics(y, p) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return {
        "n": int(len(y)), "positives": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else None,
        "ap": float(average_precision_score(y, p)) if len(y) and 0 < y.sum() < len(y) else None,
        "roc_auc": float(evaluation.roc_auc_score(y, p)) if len(y) and 0 < y.sum() < len(y) else None,
        "log_loss": float(evaluation.log_loss(y, p)) if len(y) else None,
        "ece": float(evaluation.expected_calibration_error(y, p)) if len(y) and y.sum() else None,
        "brier": float(evaluation.brier_score_loss(y, p)) if len(y) else None,
    }


def paired_boot_ap(domains, y, p_a, p_b, n_boot=200, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    domains = np.asarray(domains)
    uniq = np.unique(domains)
    idx_by = {d: np.where(domains == d)[0] for d in uniq}
    diffs = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[d] for d in draw])
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            continue
        diffs.append(average_precision_score(y[idx], p_a[idx]) - average_precision_score(y[idx], p_b[idx]))
    a = float(average_precision_score(y, p_a))
    b = float(average_precision_score(y, p_b))
    return {"ap_a": a, "ap_b": b, "diff_point": a - b,
            "ci_lo": float(np.quantile(diffs, 0.025)) if diffs else None,
            "ci_hi": float(np.quantile(diffs, 0.975)) if diffs else None,
            "n_boot": len(diffs)}


def validation_regimes(df, wins, tr, va, te) -> None:
    cfg = ctr.feature_config("combined")
    num, cat = cfg["num"], cfg["cat"]
    cols = num + cat
    ytr = tr["conversion"].astype(int).to_numpy()
    rows = []
    # Explicit temporal validation: train -> val (near-future, seen domains) and train -> temporal.
    pipe = ctr.make_lr_pipeline(num, cat, alpha=ALPHA).fit(tr[cols], ytr)
    for label, frame in [("warm_start_near_future_val", va), ("temporal_future_trainfit", te)]:
        p = pipe.predict_proba(frame[cols])[:, 1]
        rows.append({"regime": label, "seed": 0, **metrics(frame["conversion"], p)})
    # Cold-start vs warm-start at the same temporal period, 3 domain holdout seeds.
    domains = np.array(sorted(df["domain"].astype(str).unique()))
    for seed in (42, 43, 44):
        order = domains.copy()
        np.random.default_rng(seed).shuffle(order)
        cold = set(order[: max(1, round(len(order) * 0.20))])
        fit = tr[~tr["domain"].astype(str).isin(cold)]
        if fit["conversion"].sum() < 5:
            continue
        m = ctr.make_lr_pipeline(num, cat, alpha=ALPHA).fit(fit[cols], fit["conversion"].astype(int))
        train_domains = set(fit["domain"].astype(str).unique())
        warm = te[te["domain"].astype(str).isin(train_domains)]
        cold_test = te[te["domain"].astype(str).isin(cold)]
        for label, frame in [("warm_start_temporal_seen_domains", warm),
                             ("cold_start_temporal_unseen_domains", cold_test)]:
            if len(frame):
                p = m.predict_proba(frame[cols])[:, 1]
                rows.append({"regime": label, "seed": seed, **metrics(frame["conversion"], p)})
    reg = pd.DataFrame(rows)
    reg.to_csv(RESULTS / "validation_regimes.csv", index=False)
    summary = {}
    for name, g in reg.groupby("regime"):
        summary[name] = {c: float(g[c].mean()) for c in ["ap", "log_loss", "ece", "brier", "prevalence"]}
        summary[name]["n_mean"] = float(g["n"].mean())
        summary[name]["n_runs"] = int(len(g))
    # Pairwise domain-bootstrap check: combined vs Shopping-only and vs minus_shopping on temporal.
    specs = {
        "combined": (num, cat),
        "shopping_only": (["cat_shopping"], []),
        "minus_shopping": (ctr.feature_config("minus_shopping")["num"], ctr.feature_config("minus_shopping")["cat"]),
    }
    preds = {}
    for name, (n_, c_) in specs.items():
        m = ctr.make_lr_pipeline(n_, c_, alpha=ALPHA).fit(tr[n_ + c_], ytr)
        preds[name] = m.predict_proba(te[n_ + c_])[:, 1]
    yte = te["conversion"].astype(int).to_numpy()
    paired = {
        "combined_minus_shopping_only_temporal": paired_boot_ap(te["domain"], yte, preds["combined"], preds["shopping_only"]),
        "combined_minus_minus_shopping_temporal": paired_boot_ap(te["domain"], yte, preds["combined"], preds["minus_shopping"]),
    }
    out = {
        "scope": "development_only", "protected_rows_used": False,
        "definition": {
            "warm_start": "model sees the row's domain in training; near-future dev_val is same-domain future",
            "temporal": "chronological future split (dev_temporal) after dev_train/dev_val",
            "cold_start": "20% dev domains held out from both train and validation; evaluated on future temporal rows from those unseen domains",
        },
        "regimes": summary,
        "paired_domain_bootstrap_temporal": paired,
        "adaptive_overfitting_note": "dev_temporal was reused across model/feature/challenger trials; treat it as confirmation with selection optimism, not a fresh holdout.",
    }
    (RESULTS / "validation_regime_summary.json").write_text(json.dumps(out, indent=2))
    tracking.log_run("arpeely-extended-audit", "validation_regimes",
                     {"regimes": "warm/temporal/cold_start_dev_only", "cold_seeds": "42,43,44"},
                     {"warm_temporal_ap": summary.get("warm_start_temporal_seen_domains", {}).get("ap"),
                      "cold_temporal_ap": summary.get("cold_start_temporal_unseen_domains", {}).get("ap")})
    print("validation regimes:")
    print(reg.groupby("regime")[["n", "ap", "log_loss", "ece"]].mean().round(4).to_string())
    print("paired bootstrap:", json.dumps(paired, indent=2))


def calibration_refit(tr, va, te) -> None:
    cfg = ctr.feature_config("combined")
    num, cat = cfg["num"], cfg["cat"]
    cols = num + cat
    ytr = tr["conversion"].astype(int).to_numpy()
    yva = va["conversion"].astype(int).to_numpy()
    yte = te["conversion"].astype(int).to_numpy()
    base = ctr.make_lr_pipeline(num, cat, alpha=ALPHA).fit(tr[cols], ytr)
    pv_base = base.predict_proba(va[cols])[:, 1]
    pt_base = base.predict_proba(te[cols])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv_base, yva)
    pt_base_iso = iso.predict(pt_base)
    trval = pd.concat([tr, va], ignore_index=True)
    refit = ctr.make_lr_pipeline(num, cat, alpha=ALPHA).fit(trval[cols], trval["conversion"].astype(int).to_numpy())
    pt_refit = refit.predict_proba(te[cols])[:, 1]
    pt_refit_oldiso = iso.predict(pt_refit)
    out = {
        "scope": "development_only",
        "base_fit_on": "dev_train", "refit_on": "dev_train+dev_val",
        "base_raw_temporal": metrics(yte, pt_base),
        "base_iso_on_val_temporal": metrics(yte, pt_base_iso),
        "refit_raw_temporal": metrics(yte, pt_refit),
        "refit_with_stale_val_isotonic_temporal": metrics(yte, pt_refit_oldiso),
        "interpretation": "Refitting changes score distribution; applying a calibrator fit to the pre-refit model can shift ECE. Re-fit calibration on out-of-fold predictions of the refitted model, not on stale base predictions.",
    }
    (RESULTS / "calibration_refit_check.json").write_text(json.dumps(out, indent=2))
    tracking.log_run("arpeely-extended-audit", "calibration_after_refit",
                     {"calibrator": "isotonic_devval", "refit": "train+val"},
                     {"base_ece": out["base_iso_on_val_temporal"]["ece"],
                      "refit_raw_ece": out["refit_raw_temporal"]["ece"],
                      "refit_stale_iso_ece": out["refit_with_stale_val_isotonic_temporal"]["ece"]})
    print("\ncalibration after refit:")
    for k in ["base_raw_temporal", "base_iso_on_val_temporal", "refit_raw_temporal",
              "refit_with_stale_val_isotonic_temporal"]:
        print(k, {m: round(out[k][m], 4) if out[k][m] is not None else None for m in ["ap", "log_loss", "ece"]})


def policy_replay(df, te_fp) -> None:
    pr = pd.read_csv(RESULTS / "profit_replay_temporal.csv")
    assert len(pr) == len(te_fp)
    assert np.allclose(pr["feedback_bid"].to_numpy(float), te_fp["feedback_bid"].to_numpy(float))
    assert (pr["url"].astype(str).to_numpy() == te_fp["url"].astype(str).to_numpy()).all()
    h = joblib.load(MODELS / "final_price_hierarchical_q80.joblib")
    global_bid = np.full(len(te_fp), float(h["models"]["global"]["global"]))
    p_click = pr["p_click_blend"].to_numpy(float)
    policies = {
        "fixed_0.5": np.full(len(pr), 0.5),
        "fixed_1.0": np.full(len(pr), 1.0),
        "fixed_2.0": np.full(len(pr), 2.0),
        "global_q80": global_bid,
        "hierarchical_q80": pr["bid_hier_q80"].to_numpy(float),
        "lightgbm_q80": pr["bid_lgb_q80"].to_numpy(float),
    }
    hist_win = pr["won_bid"].to_numpy(int) == 1
    out_rows = []
    all_rows = df[df["split"] == "dev_temporal"].copy()
    eligible_share = len(pr) / len(all_rows)
    for name, bid in policies.items():
        sim_win = bid >= pr["feedback_bid"].to_numpy(float)
        overlap = {
            "policy_vs_historical_win_jaccard": float((sim_win & hist_win).sum() / max((sim_win | hist_win).sum(), 1)),
            "historical_win_given_policy_win": float(hist_win[sim_win].mean()) if sim_win.any() else None,
            "policy_win_given_historical_win": float(sim_win[hist_win].mean()) if hist_win.any() else None,
            "policy_bid_le_historical_bid": float((bid <= pr["bid"].to_numpy(float)).mean()),
        }
        for R in (0.5, 1.0, 2.0):
            m = price.replay_profit(te_fp, p_click, bid, R)
            be = m["spend_per_1000"] / m["expected_clicks_per_1000"] if m["expected_clicks_per_1000"] > 0 else None
            out_rows.append({
                "policy": name, "revenue_per_click": R, "n_eligible_rows": len(pr),
                "eligible_share_of_temporal_requests": eligible_share,
                "net_surplus_per_1000_all_requests_if_scaled": m["net_surplus_per_1000"] * eligible_share,
                "breakeven_revenue_per_click": be, **overlap, **m,
            })
    pol = pd.DataFrame(out_rows)
    pol.to_csv(RESULTS / "policy_replay_summary.csv", index=False)
    # Selection-bias and assumption diagnostics.
    temporal_rows = len(all_rows)
    temporal_bidded = all_rows["bidded"].sum()
    temporal_wins = int((all_rows["won_bid"] == 1).sum())
    temporal_clicks = float(all_rows["conversion"].sum())
    hist_wins_rows = pr[hist_win]
    observed_clicks_hist_wins = float(pr.loc[hist_win, "conversion"].sum())
    expected_clicks_hist_wins = float(p_click[hist_win].sum())
    corr = pr[["p_click_blend", "feedback_bid", "bid", "won_bid", "conversion"]].corr().round(4)
    out = {
        "scope": "development_only_first_price_threshold_rows",
        "protected_rows_used": False,
        "selection": {
            "temporal_requests": int(temporal_rows),
            "temporal_bidded": int(temporal_bidded),
            "temporal_bidded_share": float(temporal_bidded / temporal_rows),
            "temporal_wins": temporal_wins,
            "temporal_observed_clicks": temporal_clicks,
            "temporal_observed_ctr_given_win": float(temporal_clicks / temporal_wins) if temporal_wins else None,
            "first_price_threshold_rows_used_by_replay": int(len(pr)),
            "replay_share_of_temporal_requests": float(eligible_share),
            "historical_wins_in_replay_rows": int(hist_win.sum()),
            "observed_clicks_per_1000_replay_rows": float(observed_clicks_hist_wins / len(pr) * 1000),
            "model_expected_clicks_per_1000_on_historical_wins": float(expected_clicks_hist_wins / len(pr) * 1000),
            "model_vs_observed_click_ratio_historical_wins": float(expected_clicks_hist_wins / observed_clicks_hist_wins) if observed_clicks_hist_wins else None,
        },
        "counterfactual_assumptions": {
            "required": ["stable CTR given x and candidate bid (no treatment effect of bid on click)",
                         "independent or correctly modeled win-probability / click latency",
                         "observed feedback_bid proxy equals counterfactual threshold for all candidate bids",
                         "participation and auction-type selection does not alter conditional CTR"],
            "pairwise_correlations": corr.to_dict(),
            "p_click_vs_feedback_bid_corr": float(corr.loc["p_click_blend", "feedback_bid"]),
            "feedback_bid_threshold_agreement": float(((pr["bid"] >= pr["feedback_bid"]).astype(int) == pr["won_bid"].astype(int)).mean()),
            "policy_overlap_is_partial": "overlap metrics above compare candidate-bid wins with historical wins on participated rows; no counterfactual outcomes observed.",
        },
        "business_economics_R1": {
            r["policy"]: {
                "net_surplus_per_1000_eligible_rows": r["net_surplus_per_1000"],
                "net_surplus_per_1000_all_temporal_requests_if_scaled": r["net_surplus_per_1000_all_requests_if_scaled"],
                "spend_per_1000_eligible_rows": r["spend_per_1000"],
                "gross_revenue_per_1000_eligible_rows": r["gross_revenue_per_1000"],
                "break_even_revenue_per_click_usd": r["breakeven_revenue_per_click"],
                "roi_gross_over_cost": r["roi"],
                "win_rate": r["sim_win_rate"],
            }
            for r in out_rows if r["revenue_per_click"] == 1.0
        },
        "online_exploration_proposal": [
            "Log propensity of each candidate bid policy per request (shadow or small randomized exploration traffic).",
            "Randomize bid-policy assignment within strata (auction type, Shopping, support bucket) with a holdout/serve control.",
            "Pre-register primary economic metric (net surplus per 1000 requests = realized clicks*R - realized spend) and guardrail metrics (win rate, spend, latency, calibration).",
            "Use inverse-propensity / doubly robust off-policy estimates and sequential tests; stop on budget or safety guardrails.",
            "Roll out via shadow -> 5% A/B -> staged ramp with kill switch and daily calibration/drift review.",
        ],
    }
    (RESULTS / "policy_replay_diagnostics.json").write_text(json.dumps(out, indent=2))
    tracking.log_run("arpeely-extended-audit", "policy_replay_diagnostics",
                     {"scope": "dev_temporal_first_price_threshold_rows"},
                     {"eligible_share": eligible_share,
                      "historical_win_threshold_agreement": out["counterfactual_assumptions"]["feedback_bid_threshold_agreement"],
                      "break_even_R_fixed_1": out["business_economics_R1"]["fixed_1.0"]["break_even_revenue_per_click_usd"]})
    print("\npolicy replay R=1:")
    print(pol[pol.revenue_per_click == 1.0][["policy", "sim_win_rate", "net_surplus_per_1000",
          "net_surplus_per_1000_all_requests_if_scaled", "breakeven_revenue_per_click", "roi"]].round(4).to_string(index=False))


def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=SEED)
    assert "protected_test" in set(df["split"])
    dev = df[df["split"] != "protected_test"].copy()
    wins = dev[dev["won_bid"] == 1].copy()
    tr = wins[wins["split"] == "dev_train"].reset_index(drop=True)
    va = wins[wins["split"] == "dev_val"].reset_index(drop=True)
    te = wins[wins["split"] == "dev_temporal"].reset_index(drop=True)
    fp = price.fp_threshold_rows(df)
    te_fp = fp[fp["split"] == "dev_temporal"].copy().reset_index(drop=True)
    validation_regimes(df, wins, tr, va, te)
    calibration_refit(tr, va, te)
    policy_replay(df, te_fp)


if __name__ == "__main__":
    main()
