"""Run CTR experiments: feature sets, LR, CatBoost, VW, segments, weighting,
calibration, negative control, explainability and MLflow-compatible logging."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, tracking  # noqa: E402
from arpeely.vw_adapter import VWCTRAdapter, VWConfig  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
for d in (RESULTS, FIGURES, MODELS):
    d.mkdir(exist_ok=True)
EXPERIMENT = "arpeely-ctr"


def log(name: str, params: dict, metrics: dict, artifacts: list | None = None) -> str:
    rec = tracking.log_run(EXPERIMENT, name, params, metrics, artifacts)
    return rec.get("run_id", "")


def vw_config(positive_weight: float = 1.0, learning_rate: float = 0.05,
              l2: float = 0.0001, interactions: list[str] | None = None,
              passes: int = 10, ftrl_alpha: float = 0.02, ftrl_beta: float = 0.5) -> VWConfig:
    ns = {
        "u": data.NUM_USER,
        "i": data.CAT_INTERESTS,
        "c": data.NUM_CONTEXT,
        "d": ["domain", "url", "ad_slot", "publisher_properties"],
        "t": ["detected_language", "device_type", "device_brand", "device_model",
              "state_code", "city", "postal_code", "browser_family", "os_family",
              "auction_type"],
    }
    return VWConfig(
        namespace_features=ns,
        numeric_features=data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS,
        categorical_features=data.CAT_CONTEXT,
        interactions=interactions if interactions is not None else ["dc"],
        bit_precision=22, learning_rate=learning_rate, l1=0.0, l2=l2,
        ftrl=True, ftrl_alpha=ftrl_alpha, ftrl_beta=ftrl_beta, passes=passes,
        positive_weight=positive_weight, hash_all=True,
    )


def load_dev():
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, meta = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"].copy()
    wins = dev[dev["won_bid"] == 1].copy()
    tr = wins[wins["split"] == "dev_train"]
    va = wins[wins["split"] == "dev_val"]
    te = wins[wins["split"] == "dev_temporal"]
    return dev, wins, tr, va, te, meta


def main() -> None:
    t0 = time.time()
    dev, wins, tr, va, te, meta = load_dev()
    ytr = tr["conversion"].astype(int).to_numpy()
    yva = va["conversion"].astype(int).to_numpy()
    yte = te["conversion"].astype(int).to_numpy()
    print(f"loaded dev={len(dev):,} wins={len(wins):,} train/val/temporal={len(tr):,}/{len(va):,}/{len(te):,}")

    # ---------- 1. Feature-set experiments with logistic regression ----------
    fs_results, fs_best = [], []
    alphas = [0.1, 0.3, 1.0, 3.0, 5.0, 10.0, 30.0]
    fs_names = ["user_numeric_only", "context_only", "combined", "combined_plus_raw_ua",
                "minus_shopping", "minus_all_interests"]
    for fs in fs_names:
        cfg = ctr.feature_config(fs)
        cols = cfg["num"] + cfg["cat"]
        trials = []
        for alpha in alphas:
            pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=alpha)
            pipe.fit(tr[cols], ytr)
            pv = pipe.predict_proba(va[cols])[:, 1]
            pt = pipe.predict_proba(te[cols])[:, 1]
            r = ctr.evaluate_predictions(f"{fs}_lr_alpha{alpha}", yva, pv, yte, pt,
                                         extra={"feature_set": fs, "model_family": "logistic_regression",
                                                "alpha": alpha, "n_model_cols": len(cols)})
            trials.append(r)
            log(f"feature_trial__{fs}__alpha{alpha}",
                {"feature_set": fs, "alpha": alpha, "model_family": "logistic_regression",
                 "n_model_cols": len(cols)},
                {k: r[k] for k in ["val_log_loss", "val_roc_auc", "val_ap", "val_brier",
                                   "temporal_log_loss", "temporal_roc_auc", "temporal_ap",
                                   "temporal_brier", "temporal_precision", "temporal_recall", "temporal_f1"]})
        best = min(trials, key=lambda r: r["val_log_loss"])
        fs_best.append(best)
        fs_results.extend(trials)
    pd.DataFrame(fs_results).to_csv(RESULTS / "ctr_feature_set_trials.csv", index=False)
    best_fs_df = pd.DataFrame(fs_best).sort_values("val_log_loss")
    best_fs_df.to_csv(RESULTS / "ctr_feature_set_best.csv", index=False)
    print("feature-set best:\n", best_fs_df[["feature_set", "alpha", "val_log_loss", "temporal_ap", "temporal_f1"]].to_string(index=False))

    lr_row = next(r for r in fs_best if r["feature_set"] == "combined")
    lr_alpha = float(lr_row["alpha"])
    cfg_comb = ctr.feature_config("combined")
    cols_comb = cfg_comb["num"] + cfg_comb["cat"]
    dummy = DummyClassifier(strategy="prior").fit(tr[["is_wifi"]], ytr)
    pv_d = dummy.predict_proba(va[["is_wifi"]])[:, 1]
    pt_d = dummy.predict_proba(te[["is_wifi"]])[:, 1]
    dummy_r = ctr.evaluate_predictions("constant_prior", yva, pv_d, yte, pt_d,
                                       extra={"feature_set": "none", "model_family": "dummy_prior"})
    pd.DataFrame([dummy_r]).to_csv(RESULTS / "ctr_constant_baseline.csv", index=False)
    log("constant_prior", {"model_family": "dummy_prior"},
        {k: dummy_r[k] for k in ["val_log_loss", "val_roc_auc", "temporal_log_loss", "temporal_f1"]})

    # ---------- 2. Model families on the combined feature set ----------
    lr_pipe = ctr.make_lr_pipeline(cfg_comb["num"], cfg_comb["cat"], alpha=lr_alpha)
    lr_pipe.fit(tr[cols_comb], ytr)
    pv_lr = lr_pipe.predict_proba(va[cols_comb])[:, 1]
    pt_lr = lr_pipe.predict_proba(te[cols_comb])[:, 1]
    lr_r = ctr.evaluate_predictions("logistic_regression", yva, pv_lr, yte, pt_lr,
                                    extra={"feature_set": "combined", "model_family": "logistic_regression", "alpha": lr_alpha})
    log("model__logistic_regression",
        {"model_family": "logistic_regression", "alpha": lr_alpha, "feature_set": "combined", "n_model_cols": len(cols_comb)},
        {k: lr_r[k] for k in ["val_log_loss", "val_roc_auc", "val_ap", "val_brier", "temporal_log_loss", "temporal_roc_auc", "temporal_ap", "temporal_brier", "temporal_precision", "temporal_recall", "temporal_f1"]})
    print("LR:", lr_r["val_log_loss"], lr_r["temporal_ap"], lr_r["temporal_f1"])

    t1 = time.time()
    cat_model = ctr.fit_catboost(tr[cols_comb], ytr, va[cols_comb], yva,
                                 num_cols=cfg_comb["num"], cat_cols=cfg_comb["cat"],
                                 iterations=500, learning_rate=0.05, depth=6, seed=data.SEED)
    pv_cat = ctr.predict_catboost(cat_model, va, cfg_comb["num"], cfg_comb["cat"])
    pt_cat = ctr.predict_catboost(cat_model, te, cfg_comb["num"], cfg_comb["cat"])
    cat_r = ctr.evaluate_predictions("catboost", yva, pv_cat, yte, pt_cat,
                                     extra={"feature_set": "combined", "model_family": "catboost",
                                            "iterations": 500, "learning_rate": 0.05, "depth": 6,
                                            "best_iteration": int(cat_model.get_best_iteration())})
    log("model__catboost",
        {"model_family": "catboost", "iterations": 500, "learning_rate": 0.05, "depth": 6,
         "best_iteration": int(cat_model.get_best_iteration()), "feature_set": "combined"},
        {k: cat_r[k] for k in ["val_log_loss", "val_roc_auc", "val_ap", "val_brier", "temporal_log_loss", "temporal_roc_auc", "temporal_ap", "temporal_brier", "temporal_precision", "temporal_recall", "temporal_f1"]})
    print(f"CatBoost ({time.time()-t1:.1f}s):", cat_r["val_log_loss"], cat_r["temporal_ap"], cat_r["temporal_f1"])

    vw_grid = [
        {"ftrl_alpha": 0.02, "interactions": ["dc"], "l2": 0.0001},
        {"ftrl_alpha": 0.02, "interactions": [], "l2": 0.0001},
        {"ftrl_alpha": 0.02, "interactions": ["dc", "ui"], "l2": 0.0001},
        {"ftrl_alpha": 0.03, "interactions": ["dc"], "l2": 0.001},
    ]
    vw_trials = []
    for gi, gc in enumerate(vw_grid):
        vc = vw_config(learning_rate=0.05, l2=gc["l2"], interactions=gc["interactions"],
                       ftrl_alpha=gc["ftrl_alpha"], passes=10)
        adapter = VWCTRAdapter(vc).fit(tr, ytr)
        pv_vw = adapter.predict_proba(va)
        pt_vw = adapter.predict_proba(te)
        r = ctr.evaluate_predictions(f"vw_{gi}", yva, pv_vw, yte, pt_vw,
                                     extra={"model_family": "vowpal_wabbit", "feature_set": "combined",
                                            "vw_learning_rate": 0.05, "vw_l2": gc["l2"],
                                            "interactions": gc["interactions"], "ftrl": True,
                                            "ftrl_alpha": gc["ftrl_alpha"], "ftrl_beta": 0.5,
                                            "positive_weight": 1.0, "bit_precision": 22,
                                            "hash_all": True, "passes": 10})
        vw_trials.append({"result": r, "pv": pv_vw, "pt": pt_vw, "config": {**gc, "ftrl_alpha": gc["ftrl_alpha"]}})
        log(f"vw_trial__{gi}",
            {"model_family": "vowpal_wabbit", "learning_rate": 0.05, "l2": gc["l2"],
             "ftrl_alpha": gc["ftrl_alpha"], "ftrl_beta": 0.5, "interactions": gc["interactions"],
             "ftrl": True, "bit_precision": 22, "hash_all": True, "passes": 10},
            {k: r[k] for k in ["val_log_loss", "val_roc_auc", "val_ap", "temporal_log_loss", "temporal_roc_auc", "temporal_ap", "temporal_precision", "temporal_recall", "temporal_f1"]})
    vw_best = min(vw_trials, key=lambda x: x["result"]["val_log_loss"])
    vw_r, pv_vw, pt_vw = vw_best["result"], vw_best["pv"], vw_best["pt"]
    vw_r["model"] = "vowpal_wabbit"
    vw_best_config = vw_best["config"]
    print("VW best:", vw_r["val_log_loss"], vw_r["temporal_ap"], vw_r["temporal_f1"], vw_best_config)

    # Blend candidates (weights chosen on validation only).
    pv_blend = (pv_lr + pv_cat + pv_vw) / 3.0
    pt_blend = (pt_lr + pt_cat + pt_vw) / 3.0
    blend_r = ctr.evaluate_predictions("blend_mean_lr_cat_vw", yva, pv_blend, yte, pt_blend,
                                       extra={"feature_set": "combined", "model_family": "blend",
                                              "components": "lr,catboost,vw equal weights"})
    # Also pair blends; pick best validation log loss.
    blend_defs = {
        "blend_lr_cat": (0.5 * (pv_lr + pv_cat), 0.5 * (pt_lr + pt_cat)),
        "blend_lr_vw": (0.5 * (pv_lr + pv_vw), 0.5 * (pt_lr + pt_vw)),
        "blend_cat_vw": (0.5 * (pv_cat + pv_vw), 0.5 * (pt_cat + pt_vw)),
    }
    for bn, (bpv, bpt) in blend_defs.items():
        br = ctr.evaluate_predictions(bn, yva, bpv, yte, bpt,
                                      extra={"feature_set": "combined", "model_family": "blend",
                                             "components": bn})
        if br["val_log_loss"] < blend_r["val_log_loss"]:
            blend_r, pv_blend, pt_blend = br, bpv, bpt
    log("model__blend",
        {"model_family": "blend", "components": blend_r.get("components", blend_r["model"])},
        {k: blend_r[k] for k in ["val_log_loss", "val_roc_auc", "val_ap", "val_brier", "temporal_log_loss", "temporal_roc_auc", "temporal_ap", "temporal_brier", "temporal_precision", "temporal_recall", "temporal_f1"]})
    print("Blend:", blend_r["model"], blend_r["val_log_loss"], blend_r["temporal_ap"])

    model_results = [lr_r, cat_r, vw_r, blend_r]
    pd.DataFrame(model_results).to_csv(RESULTS / "ctr_model_comparison.csv", index=False)

    preds_val = {
        "logistic_regression": pv_lr, "catboost": pv_cat, "vowpal_wabbit": pv_vw,
        "blend": pv_blend,
    }
    preds_tem = {
        "logistic_regression": pt_lr, "catboost": pt_cat, "vowpal_wabbit": pt_vw,
        "blend": pt_blend,
    }
    for frame, preds, name in [(va, preds_val, "val"), (te, preds_tem, "temporal")]:
        out = frame[["time", "domain", "cat_shopping", "device_type", "auction_type", "conversion"]].copy()
        for m, p in preds.items():
            out[f"p_{m}"] = p
        out.to_csv(RESULTS / f"ctr_predictions_{name}.csv", index=False)

    # Save selected dev model metadata for finalist fitting (Stage 10).
    selection_meta = {
        "lr_alpha": lr_alpha,
        "catboost": {"iterations": 500, "learning_rate": 0.05, "depth": 6,
                     "best_iteration": int(cat_model.get_best_iteration()),
                     "positive_weight": 1.0},
        "vw": {**vw_best_config, "ftrl": True, "bit_precision": 22, "hash_all": True,
               "passes": 10, "positive_weight": 1.0, "l1": 0.0},
        "blend_model": blend_r["model"],
        "feature_sets": {"combined": ctr.feature_config("combined")},
        "selected_by": "development validation log loss; temporal confirmation only",
    }
    (RESULTS / "ctr_selected_config.json").write_text(json.dumps(selection_meta, indent=2))

    # Save in-memory state for later sections within this script.
    state = {
        "dev": dev, "wins": wins, "tr": tr, "va": va, "te": te,
        "ytr": ytr, "yva": yva, "yte": yte,
        "lr_pipe": lr_pipe, "cat_model": cat_model,
        "preds_val": preds_val, "preds_tem": preds_tem,
        "model_results": model_results, "dummy_r": dummy_r,
        "fs_best": fs_best, "vw_trials": vw_trials, "vw_best_config": vw_best_config,
        "blend_r": blend_r,
    }
    joblib.dump(state, ROOT / "data" / "processed" / "ctr_script_state.joblib")
    print(f"part 1 done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
