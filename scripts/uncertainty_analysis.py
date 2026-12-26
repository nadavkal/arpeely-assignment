"""Domain-cluster bootstrap uncertainty + LR alpha selection margin (dev only)."""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from arpeely import ctr, data, evaluation, tracking  # noqa: E402

RESULTS = ROOT / "results"
out = {}
for split in ["val", "temporal"]:
    pred = pd.read_csv(RESULTS / f"ctr_predictions_{split}.csv")
    pred["domain"] = pred["domain"].astype(str)
    res = {}
    for model, col in [("logistic_regression", "p_logistic_regression"), ("catboost", "p_catboost"),
                       ("vowpal_wabbit", "p_vowpal_wabbit"), ("blend_lr_cat", "p_blend")]:
        res[model] = evaluation.cluster_bootstrap_metrics(pred, "conversion", col, "domain", threshold=0.5, n_boot=150, seed=data.SEED)
    out[f"{split}_cluster_bootstrap"] = res
# LR alpha 10 vs 30 margin (train-fit, dev_val / dev_temporal).
raw = data.load_raw(data.RAW_PATH); df = data.add_features(raw); df, _ = data.make_splits(df, seed=data.SEED)
dev = df[df["split"] != "protected_test"]; wins = dev[dev["won_bid"] == 1]
tr = wins[wins["split"] == "dev_train"]; va = wins[wins["split"] == "dev_val"]; te = wins[wins["split"] == "dev_temporal"]
cfg = ctr.feature_config("combined"); cols = cfg["num"] + cfg["cat"]
alpha_rows = {}
for split_name, frame in [("val", va), ("temporal", te)]:
    rows = []
    for alpha in [10.0, 30.0]:
        pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=alpha).fit(tr[cols], tr["conversion"].astype(int))
        p = pipe.predict_proba(frame[cols])[:, 1]
        m = evaluation.binary_metrics(frame["conversion"].astype(int), p, 0.5)
        rows.append({"alpha": alpha, **{k: m[k] for k in ["log_loss", "ap", "roc_auc", "brier"]}})
    alpha_rows[split_name] = rows
out["lr_alpha_margin"] = alpha_rows
# Paired-domain bootstrap difference blend - catboost (temporal): resample domains and compute metric diff.
pred = pd.read_csv(RESULTS / "ctr_predictions_temporal.csv"); pred["domain"] = pred["domain"].astype(str)
rng = np.random.default_rng(data.SEED); domains = pred["domain"].unique(); diffs = []
for _ in range(150):
    smp = rng.choice(domains, size=len(domains), replace=True)
    b = pd.concat([pred[pred["domain"] == c] for c in smp], ignore_index=True)
    if b["conversion"].nunique() < 2:
        continue
    mb = evaluation.binary_metrics(b["conversion"], b["p_blend"], 0.5)
    mc = evaluation.binary_metrics(b["conversion"], b["p_catboost"], 0.5)
    diffs.append({"log_loss": mb["log_loss"] - mc["log_loss"], "ap": mb["ap"] - mc["ap"]})
d = pd.DataFrame(diffs)
out["paired_temporal_blend_minus_catboost"] = {
    c: {"mean": float(d[c].mean()), "lo": float(d[c].quantile(0.025)), "hi": float(d[c].quantile(0.975))}
    for c in d.columns}
(RESULTS / "ctr_uncertainty_bootstrap.json").write_text(json.dumps(out, indent=2))
tracking.log_run("arpeely-ctr-analysis", "domain_cluster_bootstrap_uncertainty",
                 {"n_boot": 150, "cluster": "domain", "seed": data.SEED},
                 {"temporal_blend_ap_lo": out["temporal_cluster_bootstrap"]["blend_lr_cat"]["ap"]["lo"],
                  "temporal_blend_ap_hi": out["temporal_cluster_bootstrap"]["blend_lr_cat"]["ap"]["hi"]})
print("temporal blend AP CI:", out["temporal_cluster_bootstrap"]["blend_lr_cat"]["ap"])
print("temporal catboost AP CI:", out["temporal_cluster_bootstrap"]["catboost"]["ap"])
print("paired blend-cat logloss:", out["paired_temporal_blend_minus_catboost"]["log_loss"])
print("paired blend-cat AP:", out["paired_temporal_blend_minus_catboost"]["ap"])
print("alpha margin:", alpha_rows)
