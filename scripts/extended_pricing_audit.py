"""Development-only pricing diagnostics: support uncertainty, quantile monotonicity, auction limits."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import data, price, tracking  # noqa: E402

RESULTS = ROOT / "results"
QGRID = [0.5, 0.7, 0.8, 0.9]
Q = 0.8


def empirical_models(train: pd.DataFrame, q: float) -> dict:
    return {
        "global": {"global": float(train["feedback_bid"].quantile(q)), "lookup": {}, "q": q},
        "domain": price.fit_group_quantiles(train, ["domain"], q, 20),
        "url_slot": price.fit_group_quantiles(train, ["url", "ad_slot"], q, 20),
        "url": price.fit_group_quantiles(train, ["url"], q, 20),
    }


def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"].copy()
    fp = price.fp_threshold_rows(dev)
    tr = fp[fp["split"] == "dev_train"].copy()
    te = fp[fp["split"] == "dev_temporal"].copy().reset_index(drop=True)
    pr = pd.read_csv(RESULTS / "profit_replay_temporal.csv")
    assert len(pr) == len(te)
    assert np.allclose(pr["feedback_bid"].to_numpy(float), te["feedback_bid"].to_numpy(float))
    # Load final global q80 value from existing model; no protected rows.
    import joblib
    final_h = joblib.load(ROOT / "models" / "final_price_hierarchical_q80.joblib")
    global_bid = np.full(len(te), float(final_h["models"]["global"]["global"]))
    bids = {
        "global_q80": global_bid,
        "hierarchical_q80": pr["bid_hier_q80"].to_numpy(float),
        "lightgbm_q80": pr["bid_lgb_q80"].to_numpy(float),
    }
    y = te["feedback_bid"].to_numpy(float)

    # Support counts from dev_train only.
    slot_counts = tr.groupby(["url", "ad_slot"]).size()
    dom_counts = tr.groupby("domain").size()
    te["slot_train_support"] = [int(slot_counts.get((u, s), 0)) for u, s in zip(te["url"].astype(str), te["ad_slot"].astype(str))]
    te["domain_train_support"] = [int(dom_counts.get(d, 0)) for d in te["domain"].astype(str)]

    def support_bin(n: int) -> str:
        if n == 0:
            return "unseen_0"
        if n < 5:
            return "1-4"
        if n < 20:
            return "5-19"
        if n < 100:
            return "20-99"
        return "100+"

    te["slot_support_bin"] = te["slot_train_support"].map(support_bin)
    te["domain_support_bin"] = te["domain_train_support"].map(support_bin)
    bin_order = ["unseen_0", "1-4", "5-19", "20-99", "100+"]
    support_rows = []
    for method, bid in bids.items():
        for support_type in ["slot", "domain"]:
            col = f"{support_type}_support_bin"
            for b in bin_order:
                mask = te[col].to_numpy() == b
                if not mask.any():
                    continue
                m = price.quantile_metrics(y[mask], bid[mask], Q)
                support_rows.append({"method": method, "support_type": support_type,
                                     "support_bin": b, **m})
    support_df = pd.DataFrame(support_rows)
    support_df.to_csv(RESULTS / "pricing_support_bins.csv", index=False)

    # Per-slot coverage uncertainty by train support bucket.
    te["url_slot"] = list(zip(te["url"].astype(str), te["ad_slot"].astype(str)))
    slot_rows = []
    for method, bid in bids.items():
        tmp = te[["url_slot", "slot_train_support", "feedback_bid"]].copy()
        tmp["bid"] = bid
        tmp["won"] = tmp["bid"] >= tmp["feedback_bid"]
        # Use support bins for stability.
        tmp["slot_support_bin"] = tmp["slot_train_support"].map(support_bin)
        for b, g in tmp.groupby("slot_support_bin"):
            per = g.groupby("url_slot")["won"].agg(["size", "mean"])
            p = per["mean"].to_numpy()
            n = per["size"].to_numpy()
            binom_se = np.sqrt(np.clip(p * (1 - p), 0, None) / np.maximum(n, 1))
            slot_rows.append({
                "method": method, "slot_train_support_bin": b,
                "n_slots": int(len(per)), "n_rows": int(len(g)),
                "pooled_coverage": float(g["won"].mean()),
                "mean_per_slot_coverage": float(p.mean()) if len(p) else None,
                "sd_per_slot_coverage": float(p.std(ddof=1)) if len(p) > 1 else None,
                "mean_binomial_se": float(binom_se.mean()) if len(p) else None,
                "per_slot_q025": float(np.quantile(p, 0.025)) if len(p) else None,
                "per_slot_q975": float(np.quantile(p, 0.975)) if len(p) else None,
                "slots_within_0_05": int((np.abs(p - Q) <= 0.05).sum()),
                "rows_in_undercovered_slots_below_0_70": int(per.loc[per["mean"] < 0.70, "size"].sum()) if len(per) else 0,
            })
    slot_unc = pd.DataFrame(slot_rows)
    slot_unc.to_csv(RESULTS / "pricing_slot_uncertainty.csv", index=False)

    # Quantile-grid calibration and monotonicity for empirical models and LightGBM.
    num_cols, cat_cols = price.price_feature_cols()
    preds_by_method = {}
    grid_rows = []
    for q in QGRID:
        emp = empirical_models(tr, q)
        preds = {
            "global": np.full(len(te), emp["global"]["global"]),
            "domain": price.predict_group_quantile(te, emp["domain"], ["domain"]),
            "url_slot": price.predict_group_quantile(te, emp["url_slot"], ["url", "ad_slot"]),
            "hierarchical": price.hierarchical_predict(te, emp, q),
        }
        lgb_bundle = price.lightgbm_quantile_model(tr, q, num_cols, cat_cols, n_estimators=300,
                                                   learning_rate=0.05, num_leaves=31, seed=data.SEED)
        preds["lightgbm"] = price.predict_lightgbm_quantile(lgb_bundle, te)
        for method, bid in preds.items():
            m = price.quantile_metrics(y, bid, q)
            grid_rows.append({"q": q, "method": method, "coverage": m["coverage"],
                              "coverage_gap": m["coverage_gap"], "pinball_loss": m["pinball_loss"],
                              "mean_bid": m["mean_bid"]})
            preds_by_method.setdefault(method, {})[q] = bid
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(RESULTS / "pricing_multiquantile_monotonicity.csv", index=False)
    mono_rows = []
    for method, by_q in preds_by_method.items():
        for q_lo, q_hi in zip(QGRID[:-1], QGRID[1:]):
            diff = by_q[q_hi] - by_q[q_lo]
            mono_rows.append({
                "method": method, "q_low": q_lo, "q_high": q_hi,
                "violation_fraction_high_lt_low": float((diff < -1e-9).mean()),
                "max_violation": float(max(0.0, -diff.min())),
                "mean_increment": float(diff.mean()),
            })
    mono_df = pd.DataFrame(mono_rows)
    mono_df.to_csv(RESULTS / "pricing_quantile_monotonicity.csv", index=False)

    # Auction mechanics and threshold-proxy limits on dev temporal.
    tdev = dev[dev["split"] == "dev_temporal"]
    fp_t = fp[fp["split"] == "dev_temporal"]
    sp_t = tdev[(tdev["auction_type"] == "SECOND_PRICE") & (tdev["bidded"] == 1) & tdev["feedback_bid"].notna()]
    agree = ((fp_t["bid"] >= fp_t["feedback_bid"]).astype(int) == fp_t["won_bid"].astype(int)).mean()
    mechanics = {
        "temporal_all_requests": int(len(tdev)),
        "temporal_first_price_threshold_rows": int(len(fp_t)),
        "temporal_second_price_threshold_rows": int(len(sp_t)),
        "second_price_wins": int((sp_t["won_bid"] == 1).sum()),
        "second_price_clicks": int(sp_t["conversion"].sum()) if len(sp_t) else 0,
        "first_price_threshold_agreement_with_win": float(agree),
        "first_price_bidded_rows_missing_feedback_bid": int(((tdev["auction_type"] == "FIRST_PRICE") & (tdev["bidded"] == 1) & tdev["feedback_bid"].isna()).sum()),
        "first_price_feedback_bid_mean": float(fp_t["feedback_bid"].mean()),
        "first_price_feedback_bid_q80": float(fp_t["feedback_bid"].quantile(0.8)),
        "first_price_feedback_bid_won_mean": float(fp_t.loc[fp_t["won_bid"] == 1, "feedback_bid"].mean()),
        "first_price_feedback_bid_lost_mean": float(fp_t.loc[fp_t["won_bid"] == 0, "feedback_bid"].mean()),
        "limits": "feedback_bid is a first-price threshold proxy on historically participated rows; second-price rows use different win mechanics and are not mixed into replay; historical bid/participation censors counterfactual thresholds.",
    }
    # Existing challenger cold-start and shrinkage sensitivity.
    grid = pd.read_csv(RESULTS / "challenger_price_grid.csv")
    challenger = json.loads((RESULTS / "challenger_metrics.json").read_text())
    summary = {
        "scope": "development_only", "protected_rows_used": False,
        "support_bin_performance": support_rows,
        "slot_uncertainty": slot_rows,
        "quantile_grid": grid_rows,
        "monotonicity": mono_rows,
        "auction_mechanics": mechanics,
        "shrinkage_grid_sensitivity": {
            "n_configs": int(len(grid)),
            "val_coverage_range": [float(grid["val_coverage"].min()), float(grid["val_coverage"].max())],
            "temporal_coverage_range": [float(grid["temporal_coverage"].min()), float(grid["temporal_coverage"].max())],
            "selected": challenger["q4_price"]["selected"],
            "inner_dev_unseen_domain_5seed": challenger["q4_price"]["inner_dev_unseen_domain_5seed"],
            "note": "coverage can be tuned on val, but unseen-domain cold-start stays unstable and sparse groups have wide sampling uncertainty.",
        },
    }
    (RESULTS / "pricing_uncertainty_monotonicity.json").write_text(json.dumps(summary, indent=2))
    tracking.log_run("arpeely-extended-audit", "pricing_uncertainty_monotonicity",
                     {"scope": "dev_only", "q_grid": QGRID},
                     {"max_monotonicity_violation": float(mono_df["violation_fraction_high_lt_low"].max()),
                      "unseen_slot_rows": int((te["slot_train_support"] == 0).sum())})
    print("support bins:")
    print(support_df[support_df.method == "hierarchical_q80"][["support_type", "support_bin", "n", "coverage", "pinball_loss"]].round(4).to_string(index=False))
    print("\nslot uncertainty:")
    print(slot_unc[slot_unc.method == "hierarchical_q80"][["slot_train_support_bin", "n_slots", "pooled_coverage",
          "mean_per_slot_coverage", "sd_per_slot_coverage", "mean_binomial_se", "slots_within_0_05"]].round(4).to_string(index=False))
    print("\nmonotonicity violations:")
    print(mono_df.round(4).to_string(index=False))
    print("\nauction mechanics:", {k: v for k, v in mechanics.items() if k != "limits"})


if __name__ == "__main__":
    main()
