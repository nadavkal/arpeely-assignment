"""Fit and freeze complete stateful finalist pipelines on development data only (Stage 10)."""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, price, tracking  # noqa: E402
from arpeely.vw_adapter import VWCTRAdapter, VWConfig  # noqa: E402

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)


def vw_config(sel_vw: dict) -> VWConfig:
    ns = {
        "u": data.NUM_USER,
        "i": data.CAT_INTERESTS,
        "c": data.NUM_CONTEXT,
        "d": ["domain", "url", "ad_slot", "publisher_properties"],
        "t": ["detected_language", "device_type", "device_brand", "device_model",
              "state_code", "city", "postal_code", "browser_family", "os_family", "auction_type"],
    }
    return VWConfig(
        namespace_features=ns,
        numeric_features=data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS,
        categorical_features=data.CAT_CONTEXT,
        interactions=sel_vw.get("interactions", []),
        bit_precision=int(sel_vw.get("bit_precision", 22)),
        learning_rate=float(sel_vw.get("learning_rate", 0.05)),
        l1=float(sel_vw.get("l1", 0.0)), l2=float(sel_vw.get("l2", 0.0001)),
        ftrl=True, ftrl_alpha=float(sel_vw.get("ftrl_alpha", 0.02)),
        ftrl_beta=float(sel_vw.get("ftrl_beta", 0.5)),
        passes=int(sel_vw.get("passes", 10)), positive_weight=1.0,
        loss_function="logistic", hash_all=True,
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, meta = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"].copy()
    wins = dev[dev["won_bid"] == 1].copy()
    # Selection used dev_train/val; final refit uses train+val only.
    fit_ctr = wins[wins["split"].isin(["dev_train", "dev_val"])].copy()
    y_ctr = fit_ctr["conversion"].astype(int).to_numpy()
    sel = json.loads((RESULTS / "ctr_selected_config.json").read_text())
    cfg = ctr.feature_config("combined")
    cols = cfg["num"] + cfg["cat"]

    lr = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=float(sel["lr_alpha"]))
    lr.fit(fit_ctr[cols], y_ctr)
    joblib.dump({"pipeline": lr, "feature_config": cfg}, MODELS / "final_lr.joblib")

    # Frozen CatBoost refit uses the validation-selected best_iteration (200), no early-stopping eval set.
    cat_iters = int(sel["catboost"].get("best_iteration") or sel["catboost"]["iterations"])
    cat = ctr.fit_catboost(
        fit_ctr[cols], y_ctr, num_cols=cfg["num"], cat_cols=cfg["cat"],
        iterations=cat_iters,
        learning_rate=float(sel["catboost"]["learning_rate"]),
        depth=int(sel["catboost"]["depth"]), seed=data.SEED,
    )
    cat.save_model(str(MODELS / "final_catboost.cbm"))

    vw = VWCTRAdapter(vw_config(sel["vw"])).fit(
        fit_ctr, y_ctr, model_path=MODELS / "final_vw.vw")
    # Persist scalers/config alongside VW model.
    joblib.dump({
        "means": vw.means_, "stds": vw.stds_, "medians": vw.medians_,
        "model_path": str(vw.model_path), "config": sel["vw"],
        "feature_config": cfg,
    }, MODELS / "final_vw_adapter.joblib")

    # Q4 finalists: hierarchical empirical quantiles + LightGBM quantile regression (q=0.8).
    fp = price.fp_threshold_rows(df)
    fit_fp = fp[fp["split"].isin(["dev_train", "dev_val"])].copy()
    q = float(json.loads((RESULTS / "win_price_selected_config.json").read_text())["main_q"])
    emp = {
        "global": {"global": float(fit_fp["feedback_bid"].quantile(q)), "lookup": {}, "q": q},
        "domain": price.fit_group_quantiles(fit_fp, ["domain"], q, 20),
        "url_slot": price.fit_group_quantiles(fit_fp, ["url", "ad_slot"], q, 20),
        "url": price.fit_group_quantiles(fit_fp, ["url"], q, 20),
    }
    joblib.dump({"q": q, "models": emp, "min_support": 20}, MODELS / "final_price_hierarchical_q80.joblib")

    num_cols, cat_cols = price.price_feature_cols()
    lgb_bundle = price.lightgbm_quantile_model(fit_fp, q, num_cols, cat_cols, n_estimators=300,
                                               learning_rate=0.05, num_leaves=31, seed=data.SEED)
    state = lgb_bundle["state"]
    joblib.dump({"bundle": lgb_bundle, "state": state, "q": q, "raw_feature_cols": num_cols + cat_cols},
                MODELS / "final_price_lightgbm_q80.joblib")

    # Save thresholds / metadata.
    comp = __import__("pandas").read_csv(RESULTS / "ctr_model_comparison.csv")
    blend_row = comp.loc[comp["model"] == sel["blend_model"]].iloc[0]
    meta_out = {
        "trained_on": "dev_train + dev_val only (protected_test never read)",
        "split_meta": meta,
        "ctr": {
            "feature_config": cfg,
            "lr_alpha": float(sel["lr_alpha"]),
            "catboost": {**sel["catboost"], "frozen_iterations": cat_iters, "early_stopping_in_final_refit": False},
            "probability_calibration": "raw probabilities (no calibrator frozen); isotonic reported diagnostic only",
            "threshold_transfer_note": "thresholds selected on dev_val using train-fit selection models; applied unchanged to train+val-refit finalists",
            "vw": sel["vw"],
            "blend_model": sel["blend_model"],
            "thresholds": {
                "logistic_regression": float(comp.loc[comp["model"] == "logistic_regression", "threshold"].iloc[0]),
                "catboost": float(comp.loc[comp["model"] == "catboost", "threshold"].iloc[0]),
                "vowpal_wabbit": float(comp.loc[comp["model"] == "vowpal_wabbit", "threshold"].iloc[0]),
                "blend": float(blend_row["threshold"]),
            },
            "model_files": ["final_lr.joblib", "final_catboost.cbm", "final_vw.vw",
                            "final_vw_adapter.joblib"],
        },
        "price": {
            "q": q, "q_selection": "q=0.8 fixed business coverage target, not val-selected",
            "second_price_status": "reported separately in results; not a frozen finalist",
            "min_support": 20,
            "model_files": ["final_price_hierarchical_q80.joblib", "final_price_lightgbm_q80.joblib"],
        },
        "artifact_hashes": {},
    }
    for f in sorted(MODELS.glob("final_*")):
        meta_out["artifact_hashes"][f.name] = sha256(f)
    (MODELS / "finalists_meta.json").write_text(json.dumps(meta_out, indent=2))
    tracking.log_run("arpeely-finalists", "freeze_finalists_trainval",
                     {"trained_on": "dev_train+dev_val", "ctr_finalists": "lr,catboost,vw,blend",
                      "price_q": q},
                     {"n_ctr_train_rows": int(len(fit_ctr)), "n_fp_train_rows": int(len(fit_fp))})
    print("froze finalists:", sorted(meta_out["artifact_hashes"]))
    print("ctr rows", len(fit_ctr), "fp rows", len(fit_fp), "q", q)


if __name__ == "__main__":
    main()
