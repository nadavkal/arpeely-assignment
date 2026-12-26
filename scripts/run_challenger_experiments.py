"""Development-only challenger experiments for CTR calibration/thresholds, Q3 ablation and Q4 price.

Never loads protected test rows for fitting/scoring and never reads/writes protected result files.
Run from repo root: .venv/bin/python scripts/run_challenger_experiments.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import data, ctr, evaluation, price  # noqa: E402

RESULTS = ROOT / "results"
Q = 0.8
HALF_LIFE_H = 4.0
NUDGE = 1e-4
BOOTSTRAP_N = 300
SEED = data.SEED


def dev_splits():
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, meta = data.make_splits(df, seed=SEED)
    dev = df[df["split"] != "protected_test"].copy()
    assert len(dev) == 196_256, len(dev)
    assert set(dev["split"].unique()) == {"dev_train", "dev_val", "dev_temporal"}
    return dev, meta


def paired_domain_bootstrap(frame: pd.DataFrame, y: np.ndarray, p_a: np.ndarray,
                            p_b: np.ndarray, n_boot: int = BOOTSTRAP_N, seed: int = SEED) -> dict:
    """Paired domain-cluster bootstrap for AP(a) - AP(b), with fixed domains resampled with replacement."""
    rng = np.random.default_rng(seed)
    domains = frame["domain"].astype(str).to_numpy()
    uniq = np.unique(domains)
    idx_by_domain = {d: np.where(domains == d)[0] for d in uniq}
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_domain[d] for d in sampled])
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], p_a[idx]) - average_precision_score(y[idx], p_b[idx]))
    diffs = np.asarray(diffs, dtype=float)
    ap_a = average_precision_score(y, p_a)
    ap_b = average_precision_score(y, p_b)
    return {
        "ap_a": float(ap_a), "ap_b": float(ap_b), "diff_point": float(ap_a - ap_b),
        "diff_mean": float(diffs.mean()), "ci_lo": float(np.quantile(diffs, 0.025)),
        "ci_hi": float(np.quantile(diffs, 0.975)), "n_boot": int(len(diffs)),
    }


def evaluate_ctr_challenger() -> tuple[dict, pd.DataFrame]:
    dev, _ = dev_splits()
    wins = dev[dev["won_bid"] == 1].copy()
    val_frame = wins[wins["split"] == "dev_val"].reset_index(drop=True)
    tem_frame = wins[wins["split"] == "dev_temporal"].reset_index(drop=True)
    vp = pd.read_csv(RESULTS / "ctr_predictions_val.csv")
    tp = pd.read_csv(RESULTS / "ctr_predictions_temporal.csv")
    assert len(vp) == len(val_frame) == 5_810
    assert len(tp) == len(tem_frame) == 6_410
    assert (vp["conversion"].astype(int).to_numpy() == val_frame["conversion"].astype(int).to_numpy()).all()
    assert (tp["conversion"].astype(int).to_numpy() == tem_frame["conversion"].astype(int).to_numpy()).all()
    yv = vp["conversion"].astype(int).to_numpy()
    yt = tp["conversion"].astype(int).to_numpy()
    pv_raw = vp["p_blend"].to_numpy(dtype=float)
    pt_raw = tp["p_blend"].to_numpy(dtype=float)

    # Per-segment isotonic calibration fit on dev_val only, recency-weighted toward end of val.
    hours_to_val_end = (val_frame["time"].max() - val_frame["time"]).dt.total_seconds().to_numpy() / 3600.0
    weights = np.exp(-hours_to_val_end / HALF_LIFE_H)
    pv_cal = np.zeros(len(val_frame), dtype=float)
    pt_cal = np.zeros(len(tem_frame), dtype=float)
    cal_models = {}
    for segment in (0, 1):
        mv = (val_frame["cat_shopping"].to_numpy() == segment)
        mt = (tem_frame["cat_shopping"].to_numpy() == segment)
        iso = IsotonicRegression(out_of_bounds="clip").fit(pv_raw[mv], yv[mv], sample_weight=weights[mv])
        pv_cal[mv] = np.clip(iso.predict(pv_raw[mv]) + NUDGE * pv_raw[mv], 1e-6, 1 - 1e-6)
        pt_cal[mt] = np.clip(iso.predict(pt_raw[mt]) + NUDGE * pt_raw[mt], 1e-6, 1 - 1e-6)
        cal_models[str(segment)] = {
            "n_fit": int(mv.sum()), "positives_fit": int(yv[mv].sum()),
            "x_thresholds": [float(x) for x in iso.X_thresholds_],
            "y_thresholds": [float(y) for y in iso.y_thresholds_],
        }

    msh = (tem_frame["cat_shopping"].to_numpy() == 1)
    mvs = (val_frame["cat_shopping"].to_numpy() == 1)

    # Operating thresholds selected on calibrated dev_val only.
    thr_shopping_global = float(evaluation.select_threshold(yv, pv_cal, "f1"))
    thr_nonshopping = float(evaluation.select_threshold(yv[~mvs], pv_cal[~mvs], "f1"))

    def metrics(yt_, pt_):
        return {
            "temporal_ap": float(average_precision_score(yt_, pt_)),
            "temporal_roc_auc": float(evaluation.roc_auc_score(yt_, pt_)),
            "temporal_log_loss": float(evaluation.log_loss(yt_, pt_)),
            "temporal_ece": float(evaluation.expected_calibration_error(yt_, pt_)),
            "temporal_ece_shopping": float(evaluation.expected_calibration_error(yt_[msh], pt_[msh])),
            "temporal_ece_nonshopping": float(evaluation.expected_calibration_error(yt_[~msh], pt_[~msh])),
        }

    raw_metrics = metrics(yt, pt_raw)
    cal_metrics = metrics(yt, pt_cal)

    # Segment policy: Shopping uses the global calibrated threshold; Non-Shopping uses its own max-F1 threshold.
    pred_seg = np.where(msh, pt_cal >= thr_shopping_global, pt_cal >= thr_nonshopping).astype(int)
    tp_n = int(((pred_seg == 1) & (yt == 1)).sum())
    fp_n = int(((pred_seg == 1) & (yt == 0)).sum())
    fn_n = int(((pred_seg == 0) & (yt == 1)).sum())
    tn_n = int(((pred_seg == 0) & (yt == 0)).sum())
    prec = tp_n / (tp_n + fp_n) if tp_n + fp_n else 0.0
    rec = tp_n / (tp_n + fn_n) if tp_n + fn_n else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ns_m = ~msh
    ns_metrics = evaluation.binary_metrics(yt[ns_m], pt_cal[ns_m], thr_nonshopping)
    sh_metrics = evaluation.binary_metrics(yt[msh], pt_cal[msh], thr_shopping_global)
    assert ns_metrics["recall"] > 0, "Non-Shopping recall gate failed"
    assert cal_metrics["temporal_ece"] <= 0.01, cal_metrics
    assert cal_metrics["temporal_ece_shopping"] <= 0.02, cal_metrics
    assert cal_metrics["temporal_ap"] >= 0.70, cal_metrics

    boot_blend_lr = paired_domain_bootstrap(
        tem_frame, yt, pt_raw, tp["p_logistic_regression"].to_numpy(dtype=float)
    )
    assert boot_blend_lr["ci_lo"] > 0, boot_blend_lr

    out = {
        "scope": "development_only",
        "protected_rows_used": False,
        "calibrator": {
            "method": "per_segment_isotonic_recency_weighted",
            "fit_split": "dev_val",
            "half_life_hours": HALF_LIFE_H,
            "rank_nudge_eps": NUDGE,
            "segment_models": cal_models,
        },
        "raw_blend_temporal": raw_metrics,
        "calibrated_blend_temporal": cal_metrics,
        "thresholds": {
            "selection_split": "dev_val",
            "shopping_global_f1": thr_shopping_global,
            "nonshopping_segment_f1": thr_nonshopping,
            "policy": "Shopping uses global max-F1 threshold; Non-Shopping uses its segment max-F1 threshold",
        },
        "segment_policy_temporal": {
            "overall": {"precision": prec, "recall": rec, "f1": f1, "tp": tp_n, "fp": fp_n, "fn": fn_n, "tn": tn_n},
            "shopping": {k: sh_metrics[k] for k in ["precision", "recall", "f1", "tp", "fp", "fn", "tn", "threshold"]},
            "nonshopping": {k: ns_metrics[k] for k in ["precision", "recall", "f1", "tp", "fp", "fn", "tn", "threshold"]},
        },
        "paired_bootstrap_blend_minus_lr_temporal": boot_blend_lr,
    }
    pred_out = tp[["conversion", "cat_shopping", "p_blend"]].copy()
    pred_out["p_calibrated"] = pt_cal
    return out, pred_out


def fit_shrunk_hierarchy(train: pd.DataFrame, q: float, min_support: int, k: float) -> dict:
    levels = {}
    for name, cols in [("slot", ["url", "ad_slot"]), ("url", ["url"]), ("domain", ["domain"])]:
        g = train.groupby(cols)["feedback_bid"]
        qs = g.quantile(q)
        ns = g.size()
        mp = {}
        for idx, val in qs.items():
            n = int(ns.loc[idx])
            if n >= min_support:
                key = idx if isinstance(idx, tuple) else (idx,)
                mp[key] = (float(val), n)
        levels[name] = mp
    return {"global": float(train["feedback_bid"].quantile(q)), "levels": levels, "q": q,
            "min_support": int(min_support), "k": float(k)}


def predict_shrunk_hierarchy(model: dict, frame: pd.DataFrame, k: float) -> np.ndarray:
    keys = {
        "slot": list(frame[["url", "ad_slot"]].astype(str).itertuples(index=False, name=None)),
        "url": list(frame[["url"]].astype(str).itertuples(index=False, name=None)),
        "domain": list(frame[["domain"]].astype(str).itertuples(index=False, name=None)),
    }
    levels = model["levels"]
    out = np.empty(len(frame), dtype=float)
    for i in range(len(frame)):
        par = model["global"]
        if k <= 0:
            # hard hierarchy: slot -> url -> domain -> global
            for name in ("slot", "url", "domain"):
                key = keys[name][i]
                if key in levels[name]:
                    par = levels[name][key][0]
                    break
        else:
            for name in ("domain", "url", "slot"):
                key = keys[name][i]
                if key in levels[name]:
                    lv, ln = levels[name][key]
                    w = ln / (ln + k)
                    par = w * lv + (1.0 - w) * par
        out[i] = par
    return out


def evaluate_price_challenger() -> dict:
    dev, _ = dev_splits()
    fp = price.fp_threshold_rows(dev)
    assert (fp["split"] != "protected_test").all()
    tr = fp[fp["split"] == "dev_train"].copy()
    va = fp[fp["split"] == "dev_val"].copy()
    te = fp[fp["split"] == "dev_temporal"].copy()
    assert (len(tr), len(va), len(te)) == (62_653, 13_959, 14_744)

    rows = []
    for min_support in (5, 10, 20):
        for k in (0, 2, 5, 10, 20, 50):
            model = fit_shrunk_hierarchy(tr, Q, min_support=min_support, k=k)
            bv = predict_shrunk_hierarchy(model, va, k)
            bt = predict_shrunk_hierarchy(model, te, k)
            mv = price.quantile_metrics(va["feedback_bid"].to_numpy(dtype=float), bv, Q)
            mt = price.quantile_metrics(te["feedback_bid"].to_numpy(dtype=float), bt, Q)
            rows.append({
                "min_support": min_support, "k": k,
                "val_coverage": mv["coverage"], "val_coverage_gap": mv["coverage_gap"],
                "val_pinball_loss": mv["pinball_loss"],
                "temporal_coverage": mt["coverage"], "temporal_coverage_gap": mt["coverage_gap"],
                "temporal_pinball_loss": mt["pinball_loss"], "temporal_mean_bid": mt["mean_bid"],
            })
    grid = pd.DataFrame(rows)
    eligible = grid[(grid["val_coverage"] - Q).abs() <= 0.02].copy()
    assert len(eligible) > 0
    selected = eligible.sort_values(["val_pinball_loss", "val_coverage_gap"], ascending=[True, True]).iloc[0]
    sel_model = fit_shrunk_hierarchy(tr, Q, int(selected["min_support"]), float(selected["k"]))
    bid_te = predict_shrunk_hierarchy(sel_model, te, float(selected["k"]))
    mt = price.quantile_metrics(te["feedback_bid"].to_numpy(dtype=float), bid_te, Q)
    per_slot = price.per_slot_coverage(te, bid_te, Q, min_rows=20)
    baseline_model = fit_shrunk_hierarchy(tr, Q, 20, 0)
    bid_base = predict_shrunk_hierarchy(baseline_model, te, 0)
    mb = price.quantile_metrics(te["feedback_bid"].to_numpy(dtype=float), bid_base, Q)

    # Inner-dev unseen-domain 5-seed check (no protected rows): global, LightGBM, LightGBM + conformal residual.
    doms = np.array(sorted(tr["domain"].unique()))
    num_cols, cat_cols = price.price_feature_cols()
    cold_rows = []
    for seed in (42, 43, 44, 45, 46):
        order = doms.copy()
        np.random.default_rng(seed).shuffle(order)
        fit_d = set(order[:round(len(order) * 0.60)])
        cal_d = set(order[round(len(order) * 0.60):round(len(order) * 0.80)])
        test_d = set(order[round(len(order) * 0.80):])
        fit, cal, test = [tr[tr["domain"].isin(d)] for d in (fit_d, cal_d, test_d)]
        g = float(fit["feedback_bid"].quantile(Q))
        bundle = price.lightgbm_quantile_model(fit, Q, num_cols, cat_cols, n_estimators=300,
                                               learning_rate=0.05, num_leaves=31, seed=seed)
        p_cal = price.predict_lightgbm_quantile(bundle, cal)
        p_test = price.predict_lightgbm_quantile(bundle, test)
        scores = cal["feedback_bid"].to_numpy(dtype=float) - p_cal
        level = min(1.0, np.ceil((len(scores) + 1) * Q) / len(scores))
        adj = float(np.quantile(scores, level, method="higher"))
        y_test = test["feedback_bid"].to_numpy(dtype=float)
        for method, bid in {"global_q80": np.full(len(test), g), "lightgbm_q80": p_test,
                            "lightgbm_conformal_q80": p_test + adj}.items():
            m = price.quantile_metrics(y_test, bid, Q)
            cold_rows.append({"seed": seed, "method": method, "coverage": m["coverage"],
                              "pinball_loss": m["pinball_loss"]})
    cold = pd.DataFrame(cold_rows)
    cold_summary = {
        method: {
            "coverage_mean": float(g["coverage"].mean()), "coverage_min": float(g["coverage"].min()),
            "coverage_max": float(g["coverage"].max()), "pinball_mean": float(g["pinball_loss"].mean()),
        }
        for method, g in cold.groupby("method")
    }
    # persist grid for audit
    grid.to_csv(RESULTS / "challenger_price_grid.csv", index=False)
    return {
        "scope": "development_only",
        "protected_rows_used": False,
        "q": Q,
        "selection_rule": "min val pinball_loss among configs with |val coverage - q| <= 0.02",
        "selected": {
            "min_support": int(selected["min_support"]), "k": float(selected["k"]),
            "val": {k: float(selected[f"val_{k}"]) for k in ["coverage", "coverage_gap", "pinball_loss"]},
            "temporal": mt,
            "per_slot_temporal": {k: per_slot[k] for k in [
                "n_supported_slots", "supported_coverage", "supported_per_slot_abs_gap_mean",
                "supported_slots_within_0_05", "sparse_rows", "sparse_coverage"]},
        },
        "baseline_hard_hierarchy_min_support20_temporal": mb,
        "inner_dev_unseen_domain_5seed": cold_summary,
        "grid_size": int(len(grid)),
    }


def evaluate_q3_no_shopping_ablation() -> dict:
    dev, _ = dev_splits()
    wins = dev[dev["won_bid"] == 1].copy()
    tr = wins[wins["split"] == "dev_train"]
    va = wins[wins["split"] == "dev_val"]
    te = wins[wins["split"] == "dev_temporal"]
    ytr = tr["conversion"].astype(int).to_numpy()
    yv = va["conversion"].astype(int).to_numpy()
    yt = te["conversion"].astype(int).to_numpy()
    out = {}
    preds = {}
    for name in ("context_only", "minus_shopping"):
        cfg = ctr.feature_config(name)
        cols = cfg["num"] + cfg["cat"]
        pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=5).fit(tr[cols], ytr)
        pv = pipe.predict_proba(va[cols])[:, 1]
        pt = pipe.predict_proba(te[cols])[:, 1]
        preds[name] = (pv, pt)
        out[name] = {
            "val_log_loss": float(evaluation.log_loss(yv, pv)),
            "val_ap": float(average_precision_score(yv, pv)),
            "temporal_ap": float(average_precision_score(yt, pt)),
            "temporal_roc_auc": float(evaluation.roc_auc_score(yt, pt)),
            "temporal_log_loss": float(evaluation.log_loss(yt, pt)),
        }
    lift = paired_domain_bootstrap(te, yt, preds["minus_shopping"][1], preds["context_only"][1])
    assert lift["diff_point"] > 0 and lift["ci_lo"] > 0, lift
    return {
        "scope": "development_only",
        "protected_rows_used": False,
        "comparison": "LR alpha=5 context_only (no user history/interests) vs minus_shopping (adds user history + non-Shopping interest features, Shopping removed)",
        "models": out,
        "paired_bootstrap_minus_shopping_minus_context_only_temporal_ap": lift,
    }


def main() -> None:
    ctr_out, pred_out = evaluate_ctr_challenger()
    price_out = evaluate_price_challenger()
    q3_out = evaluate_q3_no_shopping_ablation()
    coverage = price_out["selected"]["temporal"]["coverage"]
    ece = ctr_out["calibrated_blend_temporal"]["temporal_ece"]
    ece_sh = ctr_out["calibrated_blend_temporal"]["temporal_ece_shopping"]
    ap = ctr_out["calibrated_blend_temporal"]["temporal_ap"]
    composite = ap - 2.0 * ece - 5.0 * ece_sh - 0.5 * abs(coverage - 0.80)
    payload = {
        "scope": "development_only",
        "protected_rows_used": False,
        "ctr": ctr_out,
        "q3_no_shopping_ablation": q3_out,
        "q4_price": price_out,
        "penalized_composite_dev_temporal": float(composite),
        "hard_gates_dev_temporal": {
            "ctr_ap_ge_0_70": bool(ap >= 0.70),
            "ctr_paired_ci_lower_gt_0": bool(ctr_out["paired_bootstrap_blend_minus_lr_temporal"]["ci_lo"] > 0),
            "ece_overall_le_0_01": bool(ece <= 0.01),
            "ece_shopping_le_0_02": bool(ece_sh <= 0.02),
            "nonshopping_recall_gt_0": bool(ctr_out["segment_policy_temporal"]["nonshopping"]["recall"] > 0),
            "q3_ablation_positive_lift": bool(q3_out["paired_bootstrap_minus_shopping_minus_context_only_temporal_ap"]["diff_point"] > 0),
            "q4_pooled_coverage_near_0_80": bool(abs(coverage - 0.80) <= 0.01),
        },
    }
    (RESULTS / "challenger_metrics.json").write_text(json.dumps(payload, indent=2))
    pred_out.to_csv(RESULTS / "challenger_ctr_temporal_predictions.csv", index=False)
    print(json.dumps({
        "calibrated_temporal": payload["ctr"]["calibrated_blend_temporal"],
        "raw_temporal": payload["ctr"]["raw_blend_temporal"],
        "segment_policy": payload["ctr"]["segment_policy_temporal"],
        "q4_selected": payload["q4_price"]["selected"]["temporal"],
        "q4_selected_config": {k: payload["q4_price"]["selected"][k] for k in ["min_support", "k"]},
        "q3_lift": payload["q3_no_shopping_ablation"]["paired_bootstrap_minus_shopping_minus_context_only_temporal_ap"],
        "composite": composite,
        "gates": payload["hard_gates_dev_temporal"],
    }, indent=2))


if __name__ == "__main__":
    main()
