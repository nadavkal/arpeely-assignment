"""Q4 win-price threshold track + expected-profit replay (development splits only)."""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, price, tracking  # noqa: E402

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
for d in (RESULTS, MODELS):
    d.mkdir(exist_ok=True)
EXPERIMENT = "arpeely-price-profit"
Q_GRID = [0.5, 0.7, 0.8, 0.9]
MAIN_Q = 0.8
MIN_SUPPORT = 20


def log(name: str, params: dict, metrics: dict) -> str:
    return tracking.log_run(EXPERIMENT, name, params, metrics).get("run_id", "")


def fit_empirical_models(train: pd.DataFrame, q: float) -> dict[str, dict]:
    return {
        "global": {"global": float(train["feedback_bid"].quantile(q)), "lookup": {}, "q": q},
        "domain": price.fit_group_quantiles(train, ["domain"], q, MIN_SUPPORT),
        "url_slot": price.fit_group_quantiles(train, ["url", "ad_slot"], q, MIN_SUPPORT),
        "url": price.fit_group_quantiles(train, ["url"], q, MIN_SUPPORT),
    }


def main() -> None:
    preserved = [RESULTS / name for name in (
        "profit_replay_temporal.csv", "win_price_quantile_results.csv",
        "win_price_cold_start.csv", "win_price_per_slot_coverage.json",
        "profit_simulation.csv",
    )]
    if any(p.exists() for p in preserved) and os.environ.get("ARPEELY_ALLOW_HISTORY_OVERWRITE") != "1":
        raise SystemExit(
            "Refusing to overwrite preserved development artifacts. "
            "Use scripts/correct_dev_profit.py for the deterministic profit correction, or set "
            "ARPEELY_ALLOW_HISTORY_OVERWRITE=1 to reproduce from scratch."
        )
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, split_meta = data.make_splits(df, seed=data.SEED)
    fp = price.fp_threshold_rows(df)
    tr = fp[fp["split"] == "dev_train"].copy()
    va = fp[fp["split"] == "dev_val"].copy()
    te = fp[fp["split"] == "dev_temporal"].copy()
    num_cols, cat_cols = price.price_feature_cols()
    print(f"first-price threshold rows train/val/temporal = {len(tr):,}/{len(va):,}/{len(te):,}")

    rows = []
    # Fixed bid baselines.
    for fixed in [0.5, 1.0, 2.0, 5.0]:
        for qname in ["0.8"]:
            pass
    for split_name, frame in [("val", va), ("temporal", te)]:
        for fixed in [0.5, 1.0, 2.0, 5.0]:
            bid = np.full(len(frame), fixed)
            m = price.quantile_metrics(frame["feedback_bid"].to_numpy(), bid, MAIN_Q)
            rows.append({"method": f"fixed_bid_{fixed}", "split": split_name, "family": "fixed", **m})
    # Fit global/domain/url-slot/hierarchical and LightGBM per q on dev_train.
    feature_cols = num_cols + cat_cols
    lgb_bundles, lgb_states = {}, {}
    for q in Q_GRID:
        emp = fit_empirical_models(tr, q)
        lgb_bundle = price.lightgbm_quantile_model(tr, q, num_cols, cat_cols, n_estimators=300,
                                                   learning_rate=0.05, num_leaves=31, seed=data.SEED)
        # capture category mapping state by refitting encoder state on train (lightgbm_quantile_model did not expose it)
        _, _, state = price.encode_lightgbm_frame(tr, num_cols, cat_cols, fit_state=None)
        lgb_bundles[q] = lgb_bundle
        lgb_states[q] = state
        for split_name, frame in [("val", va), ("temporal", te)]:
            y = frame["feedback_bid"].to_numpy(dtype=float)
            preds = {
                "global_q": np.full(len(frame), emp["global"]["global"]),
                "domain_q": price.predict_group_quantile(frame, emp["domain"], ["domain"]),
                "url_slot_q": price.predict_group_quantile(frame, emp["url_slot"], ["url", "ad_slot"]),
                "hierarchical_q": price.hierarchical_predict(frame, emp, q),
                "lightgbm_quantile_q": price.predict_lightgbm_quantile(lgb_bundle, frame, state),
            }
            for method, bid in preds.items():
                m = price.quantile_metrics(y, bid, q)
                rows.append({"method": method, "split": split_name, "family": method, **m})
    # Compare second-price threshold too (reported separately, not mixed into first-price replay).
    sp = df[(df["split"] != "protected_test") & (df["auction_type"] == "SECOND_PRICE")
            & (df["bidded"] == 1) & df["feedback_bid"].notna()].copy()
    sp_te = sp[sp["split"] == "dev_temporal"]
    if len(sp_te):
        for q in Q_GRID:
            sp_tr = sp[sp["split"] == "dev_train"]
            gq = float(sp_tr["feedback_bid"].quantile(q))
            rows.append({"method": "global_q", "split": "temporal_second_price", "family": "second_price_global",
                         **price.quantile_metrics(sp_te["feedback_bid"].to_numpy(), np.full(len(sp_te), gq), q)})

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "win_price_quantile_results.csv", index=False)
    main = res[(res["q"] == MAIN_Q) & (res["split"] == "temporal")].copy()
    print("\nQ4 temporal coverage/pinball at q=0.8:")
    print(main[["method", "coverage", "coverage_gap", "pinball_loss", "mean_bid"]].to_string(index=False))
    for _, r in main.iterrows():
        log(f"q4_temporal__{r['method']}", {"method": r["method"], "q": MAIN_Q, "split": "temporal", "min_support": MIN_SUPPORT},
            {"coverage": r["coverage"], "coverage_gap": r["coverage_gap"], "pinball_loss": r["pinball_loss"], "mean_bid": r["mean_bid"]})

    # Fit Q=0.8 artifacts for per-slot coverage and cold-start.
    emp_main = fit_empirical_models(tr, MAIN_Q)
    lgb_main = lgb_bundles[MAIN_Q]
    state_main = lgb_states[MAIN_Q]
    slot_bid = price.hierarchical_predict(te, emp_main, MAIN_Q)
    lgb_bid = price.predict_lightgbm_quantile(lgb_main, te, state_main)
    per_slot = {
        "hierarchical_q": price.per_slot_coverage(te, slot_bid, MAIN_Q, 20),
        "global_q": price.per_slot_coverage(te, np.full(len(te), emp_main["global"]["global"]), MAIN_Q, 20),
        "lightgbm_quantile_q": price.per_slot_coverage(te, lgb_bid, MAIN_Q, 20),
    }
    # Strip huge per_slot lists in summary file? Keep separate.
    (RESULTS / "win_price_per_slot_coverage.json").write_text(json.dumps(per_slot, indent=2))
    for m, v in per_slot.items():
        log(f"q4_per_slot__{m}", {"method": m, "q": MAIN_Q, "min_rows": 20},
            {k: v[k] for k in ["target_q", "n_supported_slots", "supported_rows", "supported_coverage",
                               "supported_per_slot_coverage_mean", "supported_per_slot_abs_gap_mean",
                               "sparse_rows", "sparse_coverage"] if v[k] is not None})
        print(m, {k: v[k] for k in ["n_supported_slots", "supported_coverage", "supported_per_slot_abs_gap_mean", "sparse_rows", "sparse_coverage"]})

    # Inner-development cold-start: hold out 20% of dev_train domains (never protected test).
    domains = np.array(sorted(tr["domain"].unique()))
    rng = np.random.default_rng(data.SEED)
    rng.shuffle(domains)
    cold_domains = set(domains[: max(1, int(round(len(domains) * 0.20)))])
    inner_tr = tr[~tr["domain"].isin(cold_domains)].copy()
    inner_cold = tr[tr["domain"].isin(cold_domains)].copy()
    emp_cold = fit_empirical_models(inner_tr, MAIN_Q)
    lgb_cold = price.lightgbm_quantile_model(inner_tr, MAIN_Q, num_cols, cat_cols, n_estimators=300,
                                             learning_rate=0.05, num_leaves=31, seed=data.SEED)
    _, _, state_cold = price.encode_lightgbm_frame(inner_tr, num_cols, cat_cols, fit_state=None)
    y_cold = inner_cold["feedback_bid"].to_numpy(dtype=float)
    cold_rows = []
    for method, bid in {
        "global_q": np.full(len(inner_cold), emp_cold["global"]["global"]),
        "domain_q": price.predict_group_quantile(inner_cold, emp_cold["domain"], ["domain"]),
        "hierarchical_q": price.hierarchical_predict(inner_cold, emp_cold, MAIN_Q),
        "lightgbm_quantile_q": price.predict_lightgbm_quantile(lgb_cold, inner_cold, state_cold),
    }.items():
        m = price.quantile_metrics(y_cold, bid, MAIN_Q)
        cold_rows.append({"method": method, **m})
        log(f"q4_cold_start__{method}", {"method": method, "q": MAIN_Q, "slice": "inner_dev_unseen_domains"},
            {"coverage": m["coverage"], "pinball_loss": m["pinball_loss"], "mean_bid": m["mean_bid"]})
    cold_df = pd.DataFrame(cold_rows)
    cold_df.to_csv(RESULTS / "win_price_cold_start.csv", index=False)
    print("\ncold-start inner-dev unseen domains (q=0.8):")
    print(cold_df[["method", "n", "coverage", "pinball_loss", "mean_bid"]].to_string(index=False))

    # Save model artifacts.
    (RESULTS / "win_price_selected_config.json").write_text(json.dumps({
        "main_q": MAIN_Q, "min_support": MIN_SUPPORT,
        "selected_method_by_val_pinball": "see win_price_quantile_results.csv",
        "lightgbm": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
                     "num_cols": num_cols, "cat_cols": cat_cols},
    }, indent=2))

    # ---------- Expected-profit replay ----------
    # Fit selected CTR blend (LR+CatBoost, equal weights; selected on dev validation) on dev_train+dev_val wins,
    # predict all temporal first-price threshold rows.
    wins = df[(df["split"] != "protected_test") & (df["won_bid"] == 1)].copy()
    ctr_tr = wins[wins["split"].isin(["dev_train", "dev_val"])].copy()
    y_ctr = ctr_tr["conversion"].astype(int).to_numpy()
    sel = json.loads((RESULTS / "ctr_selected_config.json").read_text())
    cfg = ctr.feature_config("combined")
    cols = cfg["num"] + cfg["cat"]
    lr = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=float(sel["lr_alpha"]))
    lr.fit(ctr_tr[cols], y_ctr)
    cat = ctr.fit_catboost(ctr_tr[cols], y_ctr, num_cols=cfg["num"], cat_cols=cfg["cat"],
                           iterations=int(sel["catboost"]["iterations"]),
                           learning_rate=float(sel["catboost"]["learning_rate"]),
                           depth=int(sel["catboost"]["depth"]), seed=data.SEED)
    p_click = 0.5 * lr.predict_proba(te[cols])[:, 1] + 0.5 * ctr.predict_catboost(cat, te, cfg["num"], cfg["cat"])
    te = te.copy()
    te["p_click_blend"] = p_click
    (MODELS / "legacy").mkdir(exist_ok=True)
    joblib.dump({"lr": lr, "catboost": cat, "feature_config": cfg}, MODELS / "legacy" / "ctr_final_blend_dev.joblib")

    policy_bids = {}
    # Use models fit on dev_train only for temporal policy evaluation (no temporal leakage).
    policy_bids["fixed_0.5"] = np.full(len(te), 0.5)
    policy_bids["fixed_1.0"] = np.full(len(te), 1.0)
    policy_bids["fixed_2.0"] = np.full(len(te), 2.0)
    policy_bids["global_q80"] = np.full(len(te), emp_main["global"]["global"])
    policy_bids["domain_q80"] = price.predict_group_quantile(te, emp_main["domain"], ["domain"])
    policy_bids["hierarchical_q80"] = slot_bid
    policy_bids["lightgbm_quantile_q80"] = lgb_bid
    # Validation-selected q grid for hierarchical and LightGBM.
    val_choice = {}
    for method in ["hierarchical_q", "lightgbm_quantile_q"]:
        sub = res[(res["split"] == "val") & (res["method"] == method)]
        best_q = float(sub.sort_values("pinball_loss").iloc[0]["q"])
        val_choice[method] = best_q
        if method == "hierarchical_q":
            emp_choice = fit_empirical_models(tr, best_q)
            policy_bids[f"hierarchical_q_valbest_{best_q}"] = price.hierarchical_predict(te, emp_choice, best_q)
        else:
            policy_bids[f"lightgbm_quantile_q_valbest_{best_q}"] = price.predict_lightgbm_quantile(
                lgb_bundles[best_q], te, lgb_states[best_q])
    # Value-aware shading: for each LightGBM quantile curve, pick bid among candidate quantiles maximizing
    # modeled expected profit given p_click and scenario R (uses no observed outcomes to choose bid per row).
    q_candidates = [q for q in Q_GRID]
    lgb_pred_by_q = {q: price.predict_lightgbm_quantile(lgb_bundles[q], te, lgb_states[q]) for q in q_candidates}
    # Partition temporal requests into shopping/non-shopping slices for reporting.
    profit_rows = []
    for R in [0.5, 1.0, 2.0]:
        for pname, bid in policy_bids.items():
            m = price.replay_profit(te, te["p_click_blend"].to_numpy(), bid, R)
            profit_rows.append({"policy": pname, "revenue_per_click": R, **m})
        # value-aware policy using candidate bids and modeled expected profit (coverage approximated by quantile rank)
        best_bid = np.zeros(len(te))
        p = te["p_click_blend"].to_numpy()
        for i in range(len(te)):
            best_val, best_b = -1e18, float(lgb_pred_by_q[0.5][i])
            for q in q_candidates:
                b = float(lgb_pred_by_q[q][i])
                # modeled win prob approx q (quantile calibration assumption)
                val = q * (1000.0 * p[i] * R - b)
                if val > best_val:
                    best_val, best_b = val, b
            best_bid[i] = best_b
        m = price.replay_profit(te, p, best_bid, R)
        profit_rows.append({"policy": "value_aware_lgb_q_grid", "revenue_per_click": R, **m})
    profit_df = pd.DataFrame(profit_rows)
    profit_df.to_csv(RESULTS / "profit_simulation.csv", index=False)
    for _, r in profit_df.iterrows():
        log(f"profit__{r['policy']}__R{r['revenue_per_click']}",
            {"policy": r["policy"], "revenue_per_click": r["revenue_per_click"], "split": "dev_temporal", "auction_type": "FIRST_PRICE"},
            {k: r[k] for k in ["sim_win_rate", "expected_clicks_per_1000", "spend_per_1000",
                               "gross_revenue_per_1000", "net_surplus_per_1000", "roi", "mean_bid"] if pd.notna(r[k])})
    print("\nprofit simulation (dev temporal first-price threshold rows):")
    print(profit_df[profit_df["revenue_per_click"] == 1.0][["policy", "sim_win_rate", "net_surplus_per_1000", "roi", "spend_per_1000"]].to_string(index=False))
    # Save predictions for notebook use.
    te_out = te[["time", "domain", "url", "ad_slot", "cat_shopping", "device_type", "auction_type",
                 "bidded", "won_bid", "conversion", "bid", "feedback_bid", "p_click_blend"]].copy()
    te_out["bid_hier_q80"] = slot_bid
    te_out["bid_lgb_q80"] = lgb_bid
    te_out.to_csv(RESULTS / "profit_replay_temporal.csv", index=False)
    (RESULTS / "profit_policy_config.json").write_text(json.dumps({
        "q_grid": Q_GRID, "main_q": MAIN_Q, "min_support": MIN_SUPPORT,
        "revenue_per_click_scenarios": [0.5, 1.0, 2.0],
        "validation_selected_q": val_choice,
        "notes": "Deterministic replay on first-price participated temporal rows with observed feedback_bid; not measured profit; no second-price mixing; independent CTR/price assumption; value_aware uses modeled win prob approx q.",
    }, indent=2))
    print("wrote Q4 and profit outputs")


if __name__ == "__main__":
    main()
