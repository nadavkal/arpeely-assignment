"""Rolling-origin validation folds within dev_train + multi-seed stability (dev only)."""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from arpeely import ctr, data, evaluation, tracking  # noqa: E402
from arpeely.vw_adapter import VWCTRAdapter, VWConfig  # noqa: E402
RESULTS = ROOT / "results"

def main():
    raw = data.load_raw(data.RAW_PATH); df = data.add_features(raw); df, _ = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"]; wins = dev[dev["won_bid"] == 1].sort_values("time").reset_index(drop=True)
    tr_all = wins[wins["split"] == "dev_train"].reset_index(drop=True)
    cfg = ctr.feature_config("combined"); cols = cfg["num"] + cfg["cat"]
    n = len(tr_all)
    folds = [(int(n*0.55), int(n*0.70)), (int(n*0.70), int(n*0.85)), (int(n*0.85), n)]
    rows = []
    for fi, (cut_tr, cut_va) in enumerate(folds, 1):
        tr = tr_all.iloc[:cut_tr]; va = tr_all.iloc[cut_tr:cut_va]
        for alpha in [10.0, 30.0]:
            pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=alpha).fit(tr[cols], tr["conversion"].astype(int))
            p = pipe.predict_proba(va[cols])[:, 1]
            m = evaluation.binary_metrics(va["conversion"].astype(int), p, 0.5)
            rows.append({"fold": fi, "model": f"lr_alpha{alpha:g}", "train_n": len(tr), "val_n": len(va),
                         "val_pos": int(va["conversion"].sum()), "log_loss": m["log_loss"], "ap": m["ap"],
                         "roc_auc": m["roc_auc"], "brier": m["brier"]})
        cat = ctr.fit_catboost(tr, tr["conversion"].astype(int), va, va["conversion"].astype(int),
                               num_cols=cfg["num"], cat_cols=cfg["cat"], iterations=300, depth=6, seed=data.SEED)
        pm = ctr.predict_catboost(cat, va, cfg["num"], cfg["cat"])
        m = evaluation.binary_metrics(va["conversion"].astype(int), pm, 0.5)
        rows.append({"fold": fi, "model": "catboost_300", "train_n": len(tr), "val_n": len(va),
                     "val_pos": int(va["conversion"].sum()), "log_loss": m["log_loss"], "ap": m["ap"],
                     "roc_auc": m["roc_auc"], "brier": m["brier"]})
        # Blend of LR alpha30 + CatBoost
        pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=30.0).fit(tr[cols], tr["conversion"].astype(int))
        pl = pipe.predict_proba(va[cols])[:, 1]; pb = 0.5 * (pl + pm)
        m = evaluation.binary_metrics(va["conversion"].astype(int), pb, 0.5)
        rows.append({"fold": fi, "model": "blend_lr30_cat300", "train_n": len(tr), "val_n": len(va),
                     "val_pos": int(va["conversion"].sum()), "log_loss": m["log_loss"], "ap": m["ap"],
                     "roc_auc": m["roc_auc"], "brier": m["brier"]})
    fdf = pd.DataFrame(rows)
    fdf.to_csv(RESULTS / "rolling_origin_folds.csv", index=False)
    agg = fdf.groupby("model")[["log_loss", "ap", "roc_auc", "brier"]].agg(["mean", "std"]).round(5)
    agg.to_csv(RESULTS / "rolling_origin_folds_summary.csv")
    tracking.log_run("arpeely-ctr-analysis", "rolling_origin_folds",
                     {"folds": 3, "train_fractions": "[0.55,0.70,0.85] expand"},
                     {f"{m}_mean_log_loss": float(g["log_loss"].mean()) for m, g in fdf.groupby("model")})
    print(agg.to_string())

if __name__ == "__main__":
    main()
