"""Post-hoc revalidation of dev challengers on the spent protected holdout.

User explicitly authorized revalidation on the spent holdout (exercise). This script does NOT
overwrite original Stage 11 protected artifacts; it writes results/protected_challenger_metrics.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, price
from evaluate_protected import paired_domain_bootstrap
from run_challenger_experiments import (
    HALF_LIFE_H, NUDGE, fit_shrunk_hierarchy, predict_shrunk_hierarchy,
)

MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def load_all():
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=data.SEED)
    fmeta = json.loads((MODELS / "finalists_meta.json").read_text())
    cfg = fmeta["ctr"]["feature_config"]
    cols = cfg["num"] + cfg["cat"]
    lr = joblib.load(MODELS / "final_lr.joblib")["pipeline"]
    cat = CatBoostClassifier()
    cat.load_model(str(MODELS / "final_catboost.cbm"))
    return df, fmeta, cfg, cols, lr, cat


def predict_finalist(frame, cfg, cols, lr, cat, raw_frame=None):
    if raw_frame is not None:
        for c in data.CAT_CONTEXT:
            if c in frame:
                frame[c] = frame[c].fillna("MISSING").astype(str)
    p_lr = lr.predict_proba(frame[cols])[:, 1]
    p_cat = ctr.predict_catboost(cat, frame, cfg["num"], cfg["cat"])
    return p_lr, p_cat, 0.5 * (p_lr + p_cat)


def fit_segment_isotonic(val_frame, yv, pv_raw):
    hours = (val_frame["time"].max() - val_frame["time"]).dt.total_seconds().to_numpy() / 3600.0
    w = np.exp(-hours / HALF_LIFE_H)
    models, seg = {}, np.zeros(len(val_frame))
    for c in (0, 1):
        m = val_frame["cat_shopping"].to_numpy() == c
        iso = IsotonicRegression(out_of_bounds="clip").fit(pv_raw[m], yv[m], sample_weight=w[m])
        seg[m] = np.clip(iso.predict(pv_raw[m]) + NUDGE * pv_raw[m], 1e-6, 1 - 1e-6)
        models[c] = iso
    return models, seg


def apply_segment_isotonic(models, frame, p_raw):
    out = np.zeros(len(frame))
    for c in (0, 1):
        m = frame["cat_shopping"].to_numpy() == c
        out[m] = np.clip(models[c].predict(p_raw[m]) + NUDGE * p_raw[m], 1e-6, 1 - 1e-6)
    return out


def main():
    df, fmeta, cfg, cols, lr, cat = load_all()
    val_w = df[(df.split == "dev_val") & (df.won_bid == 1)].reset_index(drop=True)
    yv = val_w["conversion"].astype(int).to_numpy()
    _, _, pv_blend = predict_finalist(val_w, cfg, cols, lr, cat)
    iso_models, pv_cal = fit_segment_isotonic(val_w, yv, pv_blend)

    mvs = val_w["cat_shopping"].to_numpy() == 1
    thr_global = float(evaluation.select_threshold(yv, pv_cal, "f1"))
    thr_ns = float(evaluation.select_threshold(yv[~mvs], pv_cal[~mvs], "f1"))

    prot = pd.read_csv(data.PROCESSED_DIR / "protected_test.csv", low_memory=False)
    pw = prot[prot.won_bid == 1].reset_index(drop=True)
    yp = pw["conversion"].astype(int).to_numpy()
    p_lr, p_cat, p_blend = predict_finalist(pw, cfg, cols, lr, cat, raw_frame=prot)
    p_cal = apply_segment_isotonic(iso_models, pw, p_blend)
    msh = pw["cat_shopping"].to_numpy() == 1

    metrics = {
        "raw_blend": {
            "ap": float(average_precision_score(yp, p_blend)),
            "ece": float(evaluation.expected_calibration_error(yp, p_blend)),
            "ece_shopping": float(evaluation.expected_calibration_error(yp[msh], p_blend[msh])),
            "ece_nonshopping": float(evaluation.expected_calibration_error(yp[~msh], p_blend[~msh])),
        },
        "calibrated_blend": {
            "ap": float(average_precision_score(yp, p_cal)),
            "roc_auc": float(evaluation.roc_auc_score(yp, p_cal)),
            "log_loss": float(evaluation.log_loss(yp, p_cal)),
            "ece": float(evaluation.expected_calibration_error(yp, p_cal)),
            "ece_shopping": float(evaluation.expected_calibration_error(yp[msh], p_cal[msh])),
            "ece_nonshopping": float(evaluation.expected_calibration_error(yp[~msh], p_cal[~msh])),
        },
        "lr": {
            "ap": float(average_precision_score(yp, p_lr)),
            "ece": float(evaluation.expected_calibration_error(yp, p_lr)),
        },
    }
    pred_seg = np.where(msh, p_cal >= thr_global, p_cal >= thr_ns).astype(int)
    tp_n = int(((pred_seg == 1) & (yp == 1)).sum())
    fp_n = int(((pred_seg == 1) & (yp == 0)).sum())
    fn_n = int(((pred_seg == 0) & (yp == 1)).sum())
    tn_n = int(((pred_seg == 0) & (yp == 0)).sum())
    prec = tp_n / (tp_n + fp_n) if tp_n + fp_n else 0.0
    rec = tp_n / (tp_n + fn_n) if tp_n + fn_n else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ns = ~msh
    ns_m = evaluation.binary_metrics(yp[ns], p_cal[ns], thr_ns)
    sh_m = evaluation.binary_metrics(yp[msh], p_cal[msh], thr_global)
    global_m = evaluation.binary_metrics(yp, p_cal, thr_global)

    boot = paired_domain_bootstrap(pw, p_blend, p_lr, thr_global, n_boot=300, seed=data.SEED)

    # Q4: support-shrunk hierarchy fit on train+val (consistent with finalists), selected config k=5/min_support=5.
    fp = price.fp_threshold_rows(df, include_protected=True)
    trval = fp[fp.split.isin(["dev_train", "dev_val"])].copy()
    pte = prot[prot.split == "protected_test"].copy() if "split" in prot.columns else prot.copy()
    pte_fp = price.fp_threshold_rows(prot.assign(split="protected_test"), include_protected=True)
    pte_fp = pte_fp[pte_fp.split == "protected_test"].copy()
    q = 0.8
    sh_model = fit_shrunk_hierarchy(trval, q, 5, 5.0)
    bid_sh = predict_shrunk_hierarchy(sh_model, pte_fp, 5.0)
    sh_m4 = price.quantile_metrics(pte_fp["feedback_bid"].to_numpy(), bid_sh, q)
    per_slot = price.per_slot_coverage(pte_fp, bid_sh, q, 20)
    global_bid = np.full(len(pte_fp), float(trval["feedback_bid"].quantile(q)))
    glob_m4 = price.quantile_metrics(pte_fp["feedback_bid"].to_numpy(), global_bid, q)

    # Q3: context_only vs minus_shopping LR fit on train+val, tested on protected wins.
    tr_w = df[df.split.isin(["dev_train", "dev_val"]) & (df.won_bid == 1)]
    q3 = {}
    q3_pred = {}
    for name in ("context_only", "minus_shopping"):
        name_cfg = ctr.feature_config(name)
        ccols = name_cfg["num"] + name_cfg["cat"]
        pipe = ctr.make_lr_pipeline(name_cfg["num"], name_cfg["cat"], alpha=5).fit(
            tr_w[ccols], tr_w["conversion"].astype(int))
        pt = pipe.predict_proba(pw[ccols])[:, 1]
        q3_pred[name] = pt
        q3[name] = {"ap": float(average_precision_score(yp, pt)),
                    "roc_auc": float(evaluation.roc_auc_score(yp, pt)),
                    "log_loss": float(evaluation.log_loss(yp, pt))}
    q3_lift = paired_domain_bootstrap(
        pw.rename(columns={"conversion": "conversion"}),
        q3_pred["minus_shopping"], q3_pred["context_only"], thr_global, n_boot=300, seed=data.SEED)

    composite = (metrics["calibrated_blend"]["ap"]
                 - 2.0 * metrics["calibrated_blend"]["ece"]
                 - 5.0 * metrics["calibrated_blend"]["ece_shopping"]
                 - 0.5 * abs(sh_m4["coverage"] - 0.80))

    out = {
        "scope": "protected_test_post_hoc_revalidation",
        "authorization": "User explicitly authorized revalidation on spent holdout (exercise).",
        "original_stage11_artifacts_untouched": True,
        "thresholds_fit_on": "dev_val with finalist predictions",
        "thresholds": {"shopping_global_f1": thr_global, "nonshopping_segment_f1": thr_ns},
        "segments": {"shopping": sh_m, "nonshopping": ns_m},
        "global_single_threshold": {k: global_m[k] for k in ["precision", "recall", "f1", "tp", "fp", "fn", "tn"]},
        "segment_policy": {"precision": prec, "recall": rec, "f1": f1, "tp": tp_n, "fp": fp_n, "fn": fn_n, "tn": tn_n},
        "ctr": metrics,
        "paired_bootstrap_blend_minus_lr": boot,
        "h1": float(fmeta["ctr"]["thresholds"]["blend"]),
        "q4": {"shrunk_hierarchy_min_support5_k5_trainval": sh_m4,
               "global_q80_trainval": glob_m4,
               "per_slot": {k: per_slot[k] for k in [
                   "n_supported_slots", "supported_coverage", "supported_per_slot_abs_gap_mean",
                   "supported_slots_within_0_05", "sparse_rows", "sparse_coverage"]}},
        "q3_no_shopping_ablation": {"models": q3, "paired_bootstrap_minus_shopping_minus_context_only": q3_lift},
        "penalized_composite_protected": float(composite),
        "gates": {
            "ctr_ap_ge_0_70": bool(metrics["calibrated_blend"]["ap"] >= 0.70),
            "paired_ci_lower_gt_0": bool(boot.get("ap", {}).get("lo", -1) > 0),
            "ece_overall_le_0_01": bool(metrics["calibrated_blend"]["ece"] <= 0.01),
            "ece_shopping_le_0_02": bool(metrics["calibrated_blend"]["ece_shopping"] <= 0.02),
            "nonshopping_recall_gt_0": bool(ns_m["recall"] > 0),
            "q3_lift_positive": bool(q3_lift.get("ap", {}).get("lo", -1) > 0),
            "q4_coverage_within_1pp": bool(abs(sh_m4["coverage"] - 0.8) <= 0.01),
        },
    }
    (RESULTS / "protected_challenger_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in [
        "thresholds", "segments", "segment_policy", "ctr", "paired_bootstrap_blend_minus_lr",
        "q4", "q3_no_shopping_ablation", "penalized_composite_protected", "gates"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
