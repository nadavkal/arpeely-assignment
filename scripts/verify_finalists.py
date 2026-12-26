"""Verify frozen finalists load cleanly and reproduce temporal confirmation metrics (dev only)."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, price, tracking  # noqa: E402
from arpeely.vw_adapter import VWCTRAdapter, VWConfig  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))

MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, meta = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"].copy()
    wins = dev[dev["won_bid"] == 1].copy()
    te = wins[wins["split"] == "dev_temporal"].copy()
    y = te["conversion"].astype(int).to_numpy()
    fmeta = json.loads((MODELS / "finalists_meta.json").read_text())
    cfg = fmeta["ctr"]["feature_config"]
    cols = cfg["num"] + cfg["cat"]

    lr_bundle = joblib.load(MODELS / "final_lr.joblib")
    p_lr = lr_bundle["pipeline"].predict_proba(te[cols])[:, 1]
    cat = CatBoostClassifier()
    cat.load_model(str(MODELS / "final_catboost.cbm"))
    p_cat = ctr.predict_catboost(cat, te, cfg["num"], cfg["cat"])
    vw_meta = joblib.load(MODELS / "final_vw_adapter.joblib")
    # Rebuild config matching training from stored config dict.
    from fit_finalists import vw_config as make_vw_config
    vw = VWCTRAdapter(make_vw_config(vw_meta["config"]))
    vw.means_ = vw_meta["means"]; vw.stds_ = vw_meta["stds"]
    vw.medians_ = vw_meta["medians"]; vw.model_path = Path(vw_meta["model_path"])
    p_vw = vw.predict_proba(te)
    p_blend = 0.5 * (p_lr + p_cat)
    preds = {"logistic_regression": p_lr, "catboost": p_cat, "vowpal_wabbit": p_vw,
             "blend_lr_cat": p_blend}
    thr = fmeta["ctr"]["thresholds"]
    rows = []
    for name, p in preds.items():
        t = float(thr["blend" if name == "blend_lr_cat" else name])
        m = evaluation.binary_metrics(y, p, t)
        rows.append({"model": name, "threshold": t, **m,
                     "ece": evaluation.expected_calibration_error(y, p)})
    ctr_df = pd.DataFrame(rows)
    ctr_df.to_csv(RESULTS / "finalists_temporal_confirmation_ctr.csv", index=False)
    print(ctr_df[["model", "roc_auc", "ap", "log_loss", "brier", "f1", "ece"]].round(4).to_string(index=False))

    # Q4 finalist temporal verification.
    fp = price.fp_threshold_rows(df)
    te_fp = fp[fp["split"] == "dev_temporal"].copy()
    q = fmeta["price"]["q"]
    h = joblib.load(MODELS / "final_price_hierarchical_q80.joblib")
    bid_h = price.hierarchical_predict(te_fp, h["models"], q)
    lgb = joblib.load(MODELS / "final_price_lightgbm_q80.joblib")
    bid_l = price.predict_lightgbm_quantile(lgb["bundle"], te_fp, lgb["state"])
    qrows = []
    for name, bid in [("hierarchical_q80", bid_h), ("lightgbm_q80", bid_l)]:
        m = price.quantile_metrics(te_fp["feedback_bid"].to_numpy(), bid, q)
        qrows.append({"method": name, **m})
        tracking.log_run("arpeely-finalists", f"temporal_confirm__{name}",
                         {"method": name, "q": q},
                         {"coverage": m["coverage"], "pinball_loss": m["pinball_loss"], "mean_bid": m["mean_bid"]})
    q_df = pd.DataFrame(qrows)
    q_df.to_csv(RESULTS / "finalists_temporal_confirmation_price.csv", index=False)
    print(q_df.round(4).to_string(index=False))
    (RESULTS / "finalists_verification.md").write_text(
        "# Finalists verification (dev temporal, never used for selection)\n\n"
        "Frozen finalists refit on dev_train+dev_val load cleanly and score dev_temporal.\n\n"
        "CTR:\n" + ctr_df.round(4).to_string(index=False) + "\n\nQ4:\n" + q_df.round(4).to_string(index=False) + "\n"
    )
    print("wrote finalists temporal confirmation")


if __name__ == "__main__":
    main()
