"""Development-only conservative baseline using verified request-time fields only.

Excludes user_history-derived features, viewability/session_depth (timing unverified),
and all auction outcome/ID fields. Never loads protected rows for fitting/scoring.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arpeely import ctr, data  # noqa: E402

RESULTS = ROOT / "results"
ALPHA = 5.0  # fixed reference alpha matching the context-only ablation, not tuned


def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=data.SEED)
    wins = df[(df["split"] != "protected_test") & (df["won_bid"] == 1)].copy()
    # Request-table fields only: drop viewability/session-depth timing-unverified features
    # and every user_history-derived field; keep cookie-age transforms (cookie attribute).
    num = [c for c in data.NUM_CONTEXT
           if c not in {"viewability_clean", "viewability_missing",
                        "session_depth_clean", "session_depth_missing"}]
    num += ["cookie_age_days", "cookie_age_log", "cookie_age_zero"]
    cat = list(data.CAT_CONTEXT)
    tr = wins[wins["split"] == "dev_train"]
    va = wins[wins["split"] == "dev_val"]
    te = wins[wins["split"] == "dev_temporal"]
    pipe = ctr.make_lr_pipeline(num, cat, alpha=ALPHA).fit(tr[num + cat], tr["conversion"].astype(int))
    pv = pipe.predict_proba(va[num + cat])[:, 1]
    pt = pipe.predict_proba(te[num + cat])[:, 1]
    res = ctr.evaluate_predictions(
        "verified_prebid_lr", va["conversion"].astype(int).to_numpy(), pv,
        te["conversion"].astype(int).to_numpy(), pt)
    out = {
        "scope": "development_only_verified_prebid_baseline",
        "protected_rows_used": False,
        "definition": "LR trained only on fields directly supplied in the bid request table plus cookie-age transforms; excludes user_history-derived features, viewability/session_depth (timing unverified), and all auction outcome/ID fields.",
        "num": num,
        "cat": cat,
        "alpha": ALPHA,
        "metrics": res,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_temporal": int(len(te)),
    }
    (RESULTS / "verified_prebid_baseline.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame([res]).to_csv(RESULTS / "verified_prebid_baseline.csv", index=False)
    print({k: round(res[k], 4) if isinstance(res[k], float) else res[k]
           for k in ["val_log_loss", "val_ap", "temporal_log_loss", "temporal_roc_auc",
                     "temporal_ap", "temporal_ece", "temporal_f1"]})


if __name__ == "__main__":
    main()
