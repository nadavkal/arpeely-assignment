"""CTR part 2: segment specialists, class weighting, calibration, negative control,
explainability and error analysis (development splits only)."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, tracking  # noqa: E402
from arpeely.vw_adapter import VWCTRAdapter  # noqa: E402
from run_ctr_experiments import vw_config  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
EXPERIMENT = "arpeely-ctr-analysis"
METRIC_KEYS = ["val_log_loss", "val_roc_auc", "val_ap", "val_brier", "val_ece",
               "temporal_log_loss", "temporal_roc_auc", "temporal_ap", "temporal_brier",
               "temporal_ece", "temporal_precision", "temporal_recall", "temporal_f1"]


def log(name: str, params: dict, metrics: dict) -> str:
    return tracking.log_run(EXPERIMENT, name, params, metrics).get("run_id", "")


def payload(row: dict) -> dict:
    keys = ["roc_auc", "ap", "log_loss", "brier", "precision", "recall", "f1"]
    out = {k: row[k] for k in keys if k in row and row[k] is not None}
    if "temporal_ece" in row:
        out["ece"] = row["temporal_ece"]
    if "temporal_ap" in row:
        out["ap"] = row["temporal_ap"]
    if "temporal_log_loss" in row:
        out["log_loss"] = row["temporal_log_loss"]
    return out


def seg_metrics(va, te, pv, pt, segment_col, segment_val):
    mv = va[segment_col] == segment_val
    mt = te[segment_col] == segment_val
    yv = va.loc[mv, "conversion"].astype(int).to_numpy()
    yt = te.loc[mt, "conversion"].astype(int).to_numpy()
    if len(yv) == 0 or yv.sum() == 0 or yt.sum() == 0:
        return None
    thr = evaluation.select_threshold(yv, pv[mv], "f1")
    m = evaluation.binary_metrics(yt, pt[mt], thr)
    return {
        "threshold": thr,
        "val_n": int(len(yv)), "val_positives": int(yv.sum()),
        "val_ap": float(evaluation.binary_metrics(yv, pv[mv], thr)["ap"]),
        "temporal_n": int(len(yt)), "temporal_positives": int(yt.sum()),
        **{k: m[k] for k in ["roc_auc", "ap", "log_loss", "brier", "precision", "recall", "f1"]},
        "temporal_ece": evaluation.expected_calibration_error(yt, pt[mt]),
    }


def run_segments(state):
    tr, va, te = state["tr"], state["va"], state["te"]
    ytr, yva, yte = state["ytr"], state["yva"], state["yte"]
    sel = json.loads((RESULTS / "ctr_selected_config.json").read_text())
    rows = []
    for model_name in ["logistic_regression", "catboost", "vowpal_wabbit", "blend"]:
        pv, pt = state["preds_val"][model_name], state["preds_tem"][model_name]
        for seg_val, seg_name in [(1, "Shopping"), (0, "Non-Shopping")]:
            m = seg_metrics(va, te, pv, pt, "cat_shopping", seg_val)
            if not m:
                continue
            row = {"model_family": model_name, "model_type": "shared", "segment": seg_name, **m}
            rows.append(row)
            log(f"segment_shared__{model_name}__{seg_name}",
                {"model_family": model_name, "model_type": "shared", "segment": seg_name,
                 "threshold": m["threshold"]}, payload(m))

    cfg = ctr.feature_config("combined")
    cols = cfg["num"] + cfg["cat"]
    for seg_val, seg_name in [(1, "Shopping"), (0, "Non-Shopping")]:
        trs = tr[tr["cat_shopping"] == seg_val]
        vas = va[va["cat_shopping"] == seg_val]
        tes = te[te["cat_shopping"] == seg_val]
        ys_tr = trs["conversion"].astype(int).to_numpy()
        ys_va = vas["conversion"].astype(int).to_numpy()
        # LR specialist
        lr = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=float(sel["lr_alpha"]))
        lr.fit(trs[cols], ys_tr)
        pv = lr.predict_proba(vas[cols])[:, 1]
        pt = lr.predict_proba(tes[cols])[:, 1]
        # compute segment metrics directly with full vectors mapped to segment rows
        thr = evaluation.select_threshold(ys_va, pv, "f1")
        m = evaluation.binary_metrics(tes["conversion"].astype(int).to_numpy(), pt, thr)
        row = {"model_family": "logistic_regression", "model_type": "separate", "segment": seg_name,
               "threshold": thr, "val_n": int(len(ys_va)), "val_positives": int(ys_va.sum()),
               "val_ap": float(evaluation.binary_metrics(ys_va, pv, thr)["ap"]),
               "temporal_n": int(len(tes)), "temporal_positives": int(tes["conversion"].sum()),
               **{k: m[k] for k in ["roc_auc", "ap", "log_loss", "brier", "precision", "recall", "f1"]},
               "temporal_ece": evaluation.expected_calibration_error(tes["conversion"].astype(int), pt)}
        rows.append(row)
        log(f"segment_separate__logistic_regression__{seg_name}",
            {"model_family": "logistic_regression", "model_type": "separate", "segment": seg_name,
             "alpha": float(sel["lr_alpha"]), "threshold": thr}, payload(row))
        # CatBoost specialist
        cat = ctr.fit_catboost(trs[cols], ys_tr, vas[cols], ys_va,
                               num_cols=cfg["num"], cat_cols=cfg["cat"],
                               iterations=400, learning_rate=0.05, depth=6, seed=data.SEED)
        pv = ctr.predict_catboost(cat, vas, cfg["num"], cfg["cat"])
        pt = ctr.predict_catboost(cat, tes, cfg["num"], cfg["cat"])
        thr = evaluation.select_threshold(ys_va, pv, "f1")
        m = evaluation.binary_metrics(tes["conversion"].astype(int).to_numpy(), pt, thr)
        row = {"model_family": "catboost", "model_type": "separate", "segment": seg_name,
               "threshold": thr, "val_n": int(len(ys_va)), "val_positives": int(ys_va.sum()),
               "val_ap": float(evaluation.binary_metrics(ys_va, pv, thr)["ap"]),
               "temporal_n": int(len(tes)), "temporal_positives": int(tes["conversion"].sum()),
               **{k: m[k] for k in ["roc_auc", "ap", "log_loss", "brier", "precision", "recall", "f1"]},
               "temporal_ece": evaluation.expected_calibration_error(tes["conversion"].astype(int), pt)}
        rows.append(row)
        log(f"segment_separate__catboost__{seg_name}",
            {"model_family": "catboost", "model_type": "separate", "segment": seg_name,
             "iterations": 400, "depth": 6, "threshold": thr}, payload(row))
        # VW specialist
        v = sel["vw"]
        vc = vw_config(learning_rate=0.05, l2=v.get("l2", 0.0001), interactions=v.get("interactions", []),
                       ftrl_alpha=v.get("ftrl_alpha", 0.02), passes=10)
        vw = VWCTRAdapter(vc).fit(trs, ys_tr)
        pv = vw.predict_proba(vas)
        pt = vw.predict_proba(tes)
        thr = evaluation.select_threshold(ys_va, pv, "f1")
        m = evaluation.binary_metrics(tes["conversion"].astype(int).to_numpy(), pt, thr)
        row = {"model_family": "vowpal_wabbit", "model_type": "separate", "segment": seg_name,
               "threshold": thr, "val_n": int(len(ys_va)), "val_positives": int(ys_va.sum()),
               "val_ap": float(evaluation.binary_metrics(ys_va, pv, thr)["ap"]),
               "temporal_n": int(len(tes)), "temporal_positives": int(tes["conversion"].sum()),
               **{k: m[k] for k in ["roc_auc", "ap", "log_loss", "brier", "precision", "recall", "f1"]},
               "temporal_ece": evaluation.expected_calibration_error(tes["conversion"].astype(int), pt)}
        rows.append(row)
        log(f"segment_separate__vowpal_wabbit__{seg_name}",
            {"model_family": "vowpal_wabbit", "model_type": "separate", "segment": seg_name,
             "ftrl_alpha": v.get("ftrl_alpha", 0.02), "interactions": v.get("interactions", []),
             "threshold": thr}, payload(row))
    seg_df = pd.DataFrame(rows)
    seg_df.to_csv(RESULTS / "ctr_segment_results.csv", index=False)
    print("shape", seg_df.shape)
    print(seg_df[["model_family", "model_type", "segment", "ap", "log_loss", "f1", "temporal_positives"]].to_string(index=False))
    return seg_df


def run_class_weighting(state):
    tr, va, te = state["tr"], state["va"], state["te"]
    sel = json.loads((RESULTS / "ctr_selected_config.json").read_text())
    ns_tr = tr[tr["cat_shopping"] == 0].copy()
    ns_va = va[va["cat_shopping"] == 0].copy()
    ns_te = te[te["cat_shopping"] == 0].copy()
    cfg = ctr.feature_config("combined")
    cols = cfg["num"] + cfg["cat"]
    ytr = ns_tr["conversion"].astype(int).to_numpy()
    yva = ns_va["conversion"].astype(int).to_numpy()
    yte = ns_te["conversion"].astype(int).to_numpy()
    rows = []
    for w in [1.0, 3.0, 10.0, 30.0, 91.0]:
        pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=float(sel["lr_alpha"]), positive_weight=w)
        pipe.fit(ns_tr[cols], ytr)
        pv = ctr.prior_correct(pipe.predict_proba(ns_va[cols])[:, 1], w)
        pt = ctr.prior_correct(pipe.predict_proba(ns_te[cols])[:, 1], w)
        thr = evaluation.select_threshold(yva, pv, "f1")
        mv = evaluation.binary_metrics(yva, pv, thr)
        mt = evaluation.binary_metrics(yte, pt, thr)
        row = {"model_family": "logistic_regression", "positive_weight": w,
               "val_f1": mv["f1"], "val_ap": mv["ap"], "val_log_loss": mv["log_loss"],
               "threshold": thr, "temporal_precision": mt["precision"], "temporal_recall": mt["recall"],
               "temporal_f1": mt["f1"], "temporal_ap": mt["ap"], "temporal_roc_auc": mt["roc_auc"],
               "temporal_log_loss": mt["log_loss"], "temporal_brier": mt["brier"],
               "temporal_ece": evaluation.expected_calibration_error(yte, pt),
               "temporal_positives": int(yte.sum()), "temporal_n": int(len(yte))}
        rows.append(row)
        log(f"weight_lr__{w}", {"model_family": "logistic_regression", "positive_weight": w,
                                "segment": "Non-Shopping", "alpha": float(sel["lr_alpha"]), "threshold": thr},
            {k: row[k] for k in ["val_f1", "val_ap", "val_log_loss", "temporal_precision", "temporal_recall",
                                 "temporal_f1", "temporal_ap", "temporal_roc_auc", "temporal_log_loss",
                                 "temporal_brier", "temporal_ece"]})
    for w in [1.0, 10.0, 30.0]:
        model = ctr.fit_catboost(ns_tr[cols], ytr, ns_va[cols], yva,
                                 num_cols=cfg["num"], cat_cols=cfg["cat"],
                                 positive_weight=w, iterations=300, learning_rate=0.05,
                                 depth=6, seed=data.SEED)
        pv = ctr.prior_correct(ctr.predict_catboost(model, ns_va, cfg["num"], cfg["cat"]), w)
        pt = ctr.prior_correct(ctr.predict_catboost(model, ns_te, cfg["num"], cfg["cat"]), w)
        thr = evaluation.select_threshold(yva, pv, "f1")
        mv = evaluation.binary_metrics(yva, pv, thr)
        mt = evaluation.binary_metrics(yte, pt, thr)
        row = {"model_family": "catboost", "positive_weight": w,
               "val_f1": mv["f1"], "val_ap": mv["ap"], "val_log_loss": mv["log_loss"],
               "threshold": thr, "temporal_precision": mt["precision"], "temporal_recall": mt["recall"],
               "temporal_f1": mt["f1"], "temporal_ap": mt["ap"], "temporal_roc_auc": mt["roc_auc"],
               "temporal_log_loss": mt["log_loss"], "temporal_brier": mt["brier"],
               "temporal_ece": evaluation.expected_calibration_error(yte, pt),
               "temporal_positives": int(yte.sum()), "temporal_n": int(len(yte))}
        rows.append(row)
        log(f"weight_catboost__{w}", {"model_family": "catboost", "positive_weight": w,
                                      "segment": "Non-Shopping", "iterations": 300, "depth": 6, "threshold": thr},
            {k: row[k] for k in ["val_f1", "val_ap", "val_log_loss", "temporal_precision", "temporal_recall",
                                 "temporal_f1", "temporal_ap", "temporal_roc_auc", "temporal_log_loss",
                                 "temporal_brier", "temporal_ece"]})
    v = sel["vw"]
    for w in [1.0, 10.0, 30.0]:
        vc = vw_config(positive_weight=w, learning_rate=0.05, l2=v.get("l2", 0.0001),
                       interactions=v.get("interactions", []),
                       ftrl_alpha=v.get("ftrl_alpha", 0.02), passes=10)
        adapter = VWCTRAdapter(vc).fit(ns_tr, ytr)
        pv = adapter.predict_proba(ns_va)
        pt = adapter.predict_proba(ns_te)
        thr = evaluation.select_threshold(yva, pv, "f1")
        mv = evaluation.binary_metrics(yva, pv, thr)
        mt = evaluation.binary_metrics(yte, pt, thr)
        row = {"model_family": "vowpal_wabbit", "positive_weight": w,
               "val_f1": mv["f1"], "val_ap": mv["ap"], "val_log_loss": mv["log_loss"],
               "threshold": thr, "temporal_precision": mt["precision"], "temporal_recall": mt["recall"],
               "temporal_f1": mt["f1"], "temporal_ap": mt["ap"], "temporal_roc_auc": mt["roc_auc"],
               "temporal_log_loss": mt["log_loss"], "temporal_brier": mt["brier"],
               "temporal_ece": evaluation.expected_calibration_error(yte, pt),
               "temporal_positives": int(yte.sum()), "temporal_n": int(len(yte))}
        rows.append(row)
        log(f"weight_vw__{w}", {"model_family": "vowpal_wabbit", "positive_weight": w,
                               "segment": "Non-Shopping", "ftrl_alpha": v.get("ftrl_alpha", 0.02),
                               "interactions": v.get("interactions", []), "threshold": thr},
            {k: row[k] for k in ["val_f1", "val_ap", "val_log_loss", "temporal_precision", "temporal_recall",
                                 "temporal_f1", "temporal_ap", "temporal_roc_auc", "temporal_log_loss",
                                 "temporal_brier", "temporal_ece"]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "ctr_class_weight_results.csv", index=False)
    print("\nclass weighting Non-Shopping:")
    print(df[["model_family", "positive_weight", "val_f1", "temporal_precision", "temporal_recall",
              "temporal_f1", "temporal_ap"]].to_string(index=False))
    return df


def run_calibration(state):
    va, te = state["va"], state["te"]
    yva, yte = state["yva"], state["yte"]
    rows = []
    curve_data = {}
    for name in ["logistic_regression", "catboost", "vowpal_wabbit", "blend"]:
        pv, pt = state["preds_val"][name], state["preds_tem"][name]
        raw_thr = evaluation.select_threshold(yva, pv, "f1")
        raw = evaluation.binary_metrics(yte, pt, raw_thr)
        iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yva)
        pvc, ptc = iso.predict(pv), iso.predict(pt)
        cal_thr = evaluation.select_threshold(yva, pvc, "f1")
        cal = evaluation.binary_metrics(yte, ptc, cal_thr)
        row = {
            "model": name,
            "raw_val_log_loss": evaluation.binary_metrics(yva, pv, raw_thr)["log_loss"],
            "raw_temporal_log_loss": raw["log_loss"], "raw_temporal_brier": raw["brier"],
            "raw_temporal_ece": evaluation.expected_calibration_error(yte, pt),
            "raw_temporal_f1": raw["f1"], "raw_threshold": raw_thr,
            "isotonic_temporal_log_loss": cal["log_loss"], "isotonic_temporal_brier": cal["brier"],
            "isotonic_temporal_ece": evaluation.expected_calibration_error(yte, ptc),
            "isotonic_temporal_f1": cal["f1"], "isotonic_threshold": cal_thr,
        }
        rows.append(row)
        log(f"calibration__{name}", {"model": name, "calibrator": "isotonic_on_dev_val",
                                     "raw_threshold": raw_thr, "isotonic_threshold": cal_thr},
            {k: row[k] for k in ["raw_temporal_log_loss", "raw_temporal_brier", "raw_temporal_ece",
                                 "raw_temporal_f1", "isotonic_temporal_log_loss", "isotonic_temporal_brier",
                                 "isotonic_temporal_ece", "isotonic_temporal_f1"]})
        curve_data[name] = {
            "raw": evaluation.calibration_table(yte, pt).to_dict(orient="records"),
            "isotonic": evaluation.calibration_table(yte, ptc).to_dict(orient="records"),
        }
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "ctr_calibration_results.csv", index=False)
    (RESULTS / "ctr_calibration_curves.json").write_text(json.dumps(curve_data, indent=2))
    # Reliability plot on temporal confirmation.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name in ["logistic_regression", "catboost", "vowpal_wabbit", "blend"]:
        tab = pd.DataFrame(curve_data[name]["raw"])
        axes[0].plot(tab["mean_pred"], tab["observed"], marker="o", label=name)
        tabc = pd.DataFrame(curve_data[name]["isotonic"])
        axes[1].plot(tabc["mean_pred"], tabc["observed"], marker="o", label=name)
    for ax, title in zip(axes, ["Raw reliability (dev temporal)", "Isotonic-calibrated reliability"]):
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(title); ax.set_xlabel("Mean predicted CTR"); ax.set_ylabel("Observed CTR")
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIGURES / "ctr_calibration.png", dpi=130)
    plt.close(fig)
    print("\ncalibration:")
    print(df[["model", "raw_temporal_log_loss", "raw_temporal_ece", "isotonic_temporal_log_loss",
              "isotonic_temporal_ece"]].to_string(index=False))
    return df


def run_negative_control(state):
    tr, va, te = state["tr"], state["va"], state["te"]
    cfg = ctr.feature_config("combined")
    cols = cfg["num"] + cfg["cat"]
    rng = np.random.default_rng(data.SEED)
    y_shuf = rng.permutation(state["ytr"])
    pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=float(state["model_results"][0].get("alpha", 30.0)))
    pipe.fit(tr[cols], y_shuf)
    pv = pipe.predict_proba(va[cols])[:, 1]
    pt = pipe.predict_proba(te[cols])[:, 1]
    m = {
        "val_roc_auc": float(evaluation.binary_metrics(state["yva"], pv)["roc_auc"]),
        "val_ap": float(evaluation.binary_metrics(state["yva"], pv)["ap"]),
        "temporal_roc_auc": float(evaluation.binary_metrics(state["yte"], pt)["roc_auc"]),
        "temporal_ap": float(evaluation.binary_metrics(state["yte"], pt)["ap"]),
        "note": "Labels shuffled in train only (seed 42); expected ~0.5 AUC.",
    }
    (RESULTS / "ctr_negative_control.json").write_text(json.dumps(m, indent=2))
    log("negative_control__shuffled_labels", {"model_family": "logistic_regression", "control": "shuffled_labels_seed42"},
        {k: m[k] for k in ["val_roc_auc", "val_ap", "temporal_roc_auc", "temporal_ap"]})
    print("\nnegative control:", m)
    return m


def run_explainability(state):
    lr_imp = ctr.lr_feature_importance(state["lr_pipe"], top_n=40)
    cat_model = state["cat_model"]
    feat_names = list(cat_model.feature_names_)
    imp = cat_model.get_feature_importance()
    cat_imp = sorted(
        [{"feature": f, "importance": float(v)} for f, v in zip(feat_names, imp)],
        key=lambda r: r["importance"], reverse=True,
    )[:40]
    (RESULTS / "ctr_lr_feature_importance.json").write_text(json.dumps(lr_imp, indent=2))
    (RESULTS / "ctr_catboost_feature_importance.json").write_text(json.dumps(cat_imp, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    top = lr_imp[:15][::-1]
    axes[0].barh([r["feature"] for r in top], [r["abs"] for r in top], color="#3182bd")
    axes[0].set_title("Logistic regression: top |coefficient| (encoded features)")
    top = cat_imp[:15][::-1]
    axes[1].barh([r["feature"] for r in top], [r["importance"] for r in top], color="#e6550d")
    axes[1].set_title("CatBoost: top feature importances")
    plt.tight_layout()
    fig.savefig(FIGURES / "ctr_feature_importance.png", dpi=130)
    plt.close(fig)
    print("\nLR top 8:", [(r["feature"], round(r["coefficient"], 3)) for r in lr_imp[:8]])
    print("CatBoost top 8:", [(r["feature"], round(r["importance"], 2)) for r in cat_imp[:8]])
    return {"lr": lr_imp, "catboost": cat_imp}


def run_error_analysis(state):
    va, te = state["va"], state["te"]
    rows = pd.read_csv(RESULTS / "ctr_model_comparison.csv")
    best = rows.sort_values("val_log_loss").iloc[0].to_dict()
    # Map model name to prediction key / threshold.
    name = best["model"]
    if name.startswith("blend"):
        key = "blend"
        thr = float(rows.loc[rows["model"] == name, "threshold"].iloc[0])
    else:
        key = name
        thr = float(best["threshold"])
    pt = state["preds_tem"][key]
    yt = state["yte"]
    m = evaluation.binary_metrics(yt, pt, thr)
    out = {"selected_model": name, "threshold": thr, "temporal_metrics": m, "by_segment": {}}
    for seg_val, seg_name in [(1, "Shopping"), (0, "Non-Shopping")]:
        mask = te["cat_shopping"].to_numpy() == seg_val
        if mask.sum():
            ms = evaluation.binary_metrics(yt[mask], pt[mask], thr)
            out["by_segment"][seg_name] = ms
    # High-confidence errors and domain slices.
    te2 = te.copy(); te2["p"] = pt; te2["pred"] = (pt >= thr).astype(int)
    fp = te2[(te2["conversion"] == 0) & (te2["pred"] == 1)]
    fn = te2[(te2["conversion"] == 1) & (te2["pred"] == 0)]
    out["false_positives"] = int(len(fp)); out["false_negatives"] = int(len(fn))
    out["top_fp_domains"] = fp["domain"].value_counts().head(10).to_dict()
    out["top_fn_domains"] = fn["domain"].value_counts().head(10).to_dict()
    out["mean_pred_fp"] = float(fp["p"].mean()) if len(fp) else None
    out["mean_pred_fn"] = float(fn["p"].mean()) if len(fn) else None
    (RESULTS / "ctr_error_analysis.json").write_text(json.dumps(out, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\nerror analysis selected:", name, "thr", round(thr, 4), "F1", round(m["f1"], 3))
    return out


if __name__ == "__main__":
    state = joblib.load(ROOT / "data" / "processed" / "ctr_script_state.joblib")
    run_segments(state)
    run_class_weighting(state)
    run_calibration(state)
    run_negative_control(state)
    run_explainability(state)
    run_error_analysis(state)
    print("part2 analysis done")
