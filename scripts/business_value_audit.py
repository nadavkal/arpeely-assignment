"""Business-value audit: calibration-driven expected clicks, economic thresholds, break-even R."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def main() -> None:
    pred = pd.read_csv(R / "ctr_predictions_temporal.csv")
    y = pred["conversion"].astype(int).to_numpy()
    cal_rows = []
    for model, col in [("logistic_regression", "p_logistic_regression"), ("catboost", "p_catboost"),
                       ("vowpal_wabbit", "p_vowpal_wabbit"), ("blend_lr_cat", "p_blend")]:
        p = pred[col].to_numpy(float)
        exp_clicks = float(p.sum())
        obs_clicks = float(y.sum())
        df = pd.DataFrame({"y": y, "p": np.clip(p, 1e-7, 1 - 1e-7)})
        df["bin"] = pd.qcut(df["p"].rank(method="first"), 10, labels=False)
        g = df.groupby("bin").agg(n=("y", "size"), mp=("p", "mean"), obs=("y", "mean"))
        ece = float((np.abs(g["mp"] - g["obs"]) * g["n"]).sum() / g["n"].sum())
        # Expected click shortfall in USD at R=$1 on this temporal win sample.
        cal_rows.append({
            "model": model,
            "expected_clicks": exp_clicks,
            "observed_clicks": obs_clicks,
            "expected_vs_observed_ratio": exp_clicks / obs_clicks if obs_clicks else None,
            "expected_click_bias_per_1000_wins": (exp_clicks - obs_clicks) / len(y) * 1000,
            "expected_revenue_bias_usd_at_R1_per_1000_wins": (exp_clicks - obs_clicks) / len(y) * 1000,
            "ece": ece,
        })
    # Reliability ECE for the calibrated challenger blend too.
    challenger = pd.read_csv(R / "challenger_ctr_temporal_predictions.csv")
    yc = challenger["conversion"].astype(int).to_numpy()
    for label, p in [("raw_blend", challenger["p_blend"].to_numpy(float)),
                     ("segment_calibrated_blend", challenger["p_calibrated"].to_numpy(float))]:
        df = pd.DataFrame({"y": yc, "p": np.clip(p, 1e-7, 1 - 1e-7)})
        df["bin"] = pd.qcut(df["p"].rank(method="first"), 10, labels=False)
        g = df.groupby("bin").agg(n=("y", "size"), mp=("p", "mean"), obs=("y", "mean"))
        ece = float((np.abs(g["mp"] - g["obs"]) * g["n"]).sum() / g["n"].sum())
        exp_clicks = float(p.sum())
        obs_clicks = float(yc.sum())
        cal_rows.append({
            "model": label, "expected_clicks": exp_clicks, "observed_clicks": obs_clicks,
            "expected_vs_observed_ratio": exp_clicks / obs_clicks if obs_clicks else None,
            "expected_click_bias_per_1000_wins": (exp_clicks - obs_clicks) / len(yc) * 1000,
            "expected_revenue_bias_usd_at_R1_per_1000_wins": (exp_clicks - obs_clicks) / len(yc) * 1000,
            "ece": ece,
        })

    # Reassess classification thresholds via expected surplus on temporal first-price rows.
    pr = pd.read_csv(R / "profit_replay_temporal.csv")
    p = pr["p_click_blend"].to_numpy(float)
    ybid = pr["feedback_bid"].to_numpy(float)
    thresholds = [0.005, 0.01, 0.02, 0.05, 0.10, 0.1105, 0.20, 0.335, 0.50]
    thresh_rows = []
    for policy, bid in [("fixed_2.0", np.full(len(pr), 2.0)),
                        ("hierarchical_q80", pr["bid_hier_q80"].to_numpy(float))]:
        won = bid >= ybid
        for R_click in [0.05, 0.10, 1.0]:
            for t in thresholds:
                m = won & (p >= t)
                net = float((m * (p * R_click - bid / 1000.0)).sum() / len(pr) * 1000.0)
                clicks = float((m * p).sum() / len(pr) * 1000.0)
                spend = float((m * bid / 1000.0).sum() / len(pr) * 1000.0)
                rev = float((m * p * R_click).sum() / len(pr) * 1000.0)
                thresh_rows.append({
                    "policy": policy, "revenue_per_click": R_click, "p_threshold": t,
                    "sim_win_rate": float(m.mean()), "expected_clicks_per_1000": clicks,
                    "gross_revenue_per_1000": rev, "spend_per_1000": spend,
                    "net_surplus_per_1000": net,
                })
    # Unconstrained break-even click-probability thresholds for fixed bids.
    econ = []
    for bid in [0.5, 1.0, 2.0, 3.4, 4.75]:
        for R_click in [0.05, 0.1, 0.5, 1.0, 2.0]:
            econ.append({"cpm_bid": bid, "revenue_per_click": R_click,
                         "break_even_click_prob": bid / (1000.0 * R_click)})
    out = {
        "scope": "development_only",
        "calibration_expected_clicks": cal_rows,
        "threshold_reassessment": thresh_rows,
        "break_even_click_probability": econ,
        "conclusion": (
            "Accuracy/F1 thresholds select on P(click|served), but bid participation should select on expected "
            "surplus = P(win|x)*(P(click|x)*R - bid/1000) minus any action/acquisition cost. Under fixed bids, "
            "the break-even click probability is bid/(1000*R): at a $2 CPM bid and R=$1 it is 0.002, far below "
            "the F1 threshold (~0.11-0.335), so F1-optimal thresholds are not economic thresholds. Calibration "
            "errors translate directly into expected-click/revenue bias; report ECE/Brier and economic surplus, "
            "not only AP/F1."
        ),
    }
    (R / "business_value_audit.json").write_text(json.dumps(out, indent=2))
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(R / "business_calibration_expected_clicks.csv", index=False)
    pd.DataFrame(thresh_rows).to_csv(R / "business_threshold_reassessment.csv", index=False)
    print(cal.round(4).to_string(index=False))
    print("\nthreshold reassessment (R=$1):")
    tdf = pd.DataFrame(thresh_rows)
    print(tdf[(tdf.revenue_per_click == 1.0)].round(4).to_string(index=False))
    print("\nwrote business_value_audit.json")


if __name__ == "__main__":
    main()
