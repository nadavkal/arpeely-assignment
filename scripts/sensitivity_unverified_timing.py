"""Regenerate results/ctr_sensitivity_unverified_timing.csv (dev only).

Ablation: drop viewability/session_depth derived features whose pre-bid availability is unverified.
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
from arpeely import ctr, data, tracking  # noqa: E402
from run_ctr_experiments import load_dev, log  # noqa: E402


def main() -> None:
    _, _, tr, va, te, _ = load_dev()
    cfg = ctr.feature_config("combined_minus_viewability_session_depth")
    cols = cfg["num"] + cfg["cat"]
    rows = []
    for alpha in [10.0, 30.0]:
        pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=alpha).fit(
            tr[cols], tr["conversion"].astype(int))
        pv = pipe.predict_proba(va[cols])[:, 1]
        pt = pipe.predict_proba(te[cols])[:, 1]
        r = ctr.evaluate_predictions(
            f"combined_minus_view_session_alpha{alpha:g}",
            va["conversion"].astype(int), pv, te["conversion"].astype(int), pt,
            extra={"feature_set": "combined_minus_viewability_session_depth", "alpha": alpha,
                   "model_family": "logistic_regression"},
        )
        r["feature_set"] = "combined_minus_viewability_session_depth"
        r["alpha"] = alpha
        rows.append(r)
        log(f"sensitivity_unverified_timing__alpha{alpha:g}", {"feature_set": r["feature_set"], "alpha": alpha},
            {k: r[k] for k in ["val_log_loss", "val_ap", "temporal_log_loss", "temporal_ap", "temporal_f1"]})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "ctr_sensitivity_unverified_timing.csv", index=False)
    print(pd.DataFrame(rows)[["model", "val_log_loss", "temporal_ap", "temporal_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
