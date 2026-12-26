"""Dev-only diagnostics for domain-shift calibration noise and Q4 coverage variance.

Never loads protected rows; protected observations are read from the existing post-hoc JSON
only for comparison. Writes results/domain_shift_diagnostics.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, price  # noqa: E402

QA = ROOT / "results"
SEEDS = (42, 43, 44)

def inner_domain_holdout() -> dict:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=data.SEED)
    dev = df[df.split != "protected_test"]
    wins = dev[dev.won_bid == 1].reset_index(drop=True)
    base = ctr.feature_config("combined")
    drop = {"domain", "url", "ad_slot", "state_code", "city", "postal_code"}
    reduced = {"num": base["num"], "cat": [c for c in base["cat"] if c not in drop]}
    configs = {
        "combined_a30": (base, 30),
        "reduced_a30": (reduced, 30),
        "reduced_a5": (reduced, 5),
    }
    domains = np.array(sorted(dev.domain.unique()))
    rows = []
    for seed in SEEDS:
        order = domains.copy()
        np.random.default_rng(seed).shuffle(order)
        n = len(order)
        tr_d = set(order[:round(n * 0.6)])
        te_d = set(order[round(n * 0.8):])
        tr, te = wins[wins.domain.isin(tr_d)], wins[wins.domain.isin(te_d)]
        ytr = tr.conversion.astype(int).to_numpy()
        yte = te.conversion.astype(int).to_numpy()
        msh = te.cat_shopping.to_numpy() == 1
        for name, (cfg, alpha) in configs.items():
            cols = cfg["num"] + cfg["cat"]
            pipe = ctr.make_lr_pipeline(cfg["num"], cfg["cat"], alpha=alpha).fit(tr[cols], ytr)
            p = pipe.predict_proba(te[cols])[:, 1]
            rows.append({
                "seed": seed, "config": name,
                "ap": float(average_precision_score(yte, p)),
                "log_loss": float(log_loss(yte, p)),
                "ece": float(evaluation.expected_calibration_error(yte, p)),
                "ece_shopping": float(evaluation.expected_calibration_error(yte[msh], p[msh])),
                "ece_nonshopping": float(evaluation.expected_calibration_error(yte[~msh], p[~msh])),
            })
    out = pd.DataFrame(rows)
    summary = {
        name: {k: float(v) for k, v in g.drop(columns=["seed", "config"]).mean().items()}
        for name, g in out.groupby("config")
    }
    return {"seeds": list(SEEDS), "split": "60/20/20 random domain holdout within dev",
            "mean": summary, "per_seed": rows}

def q4_domain_bootstrap() -> dict:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=data.SEED)
    fp = price.fp_threshold_rows(df)
    g = float(fp.feedback_bid.quantile(0.8))
    tmp = fp.assign(covered=(fp.feedback_bid <= g).astype(float))
    agg = tmp.groupby("domain").agg(n=("covered", "size"), cov=("covered", "mean"))
    n = agg.n.to_numpy(dtype=float)
    cov = agg["cov"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(agg), size=(2000, min(222, len(agg))))
    if len(agg) >= 222:
        draws = np.array([rng.choice(len(agg), size=222, replace=False) for _ in range(2000)])
    weights = n[draws]
    pooled = (weights * cov[draws]).sum(axis=1) / weights.sum(axis=1)
    protected = json.loads((QA / "protected_challenger_metrics.json").read_text())
    observed = protected["q4"]["shrunk_hierarchy_min_support5_k5_trainval"]["coverage"]
    return {
        "scope": "dev_only_domain_resampling",
        "global_q80": g,
        "dev_rows": int(len(fp)), "dev_domains": int(len(agg)),
        "draw_domains": int(draws.shape[1]), "draws": 2000,
        "sampling": "without replacement" if len(agg) >= 222 else "with replacement",
        "coverage_mean": float(pooled.mean()),
        "coverage_sd": float(pooled.std()),
        "coverage_q025": float(np.quantile(pooled, 0.025)),
        "coverage_q975": float(np.quantile(pooled, 0.975)),
        "coverage_min": float(pooled.min()), "coverage_max": float(pooled.max()),
        "protected_observed_coverage_from_existing_json": float(observed),
        "prob_dev_draw_at_or_below_protected": float((pooled <= observed).mean()),
    }

def ece_noise_floor() -> dict:
    pred = pd.read_csv(QA / "ctr_predictions_temporal.csv")
    shop = pred[pred.cat_shopping == 1]
    rng = np.random.default_rng(0)
    out = {"scope": "dev_temporal_shopping_predictions_resampled_to_protected_n",
           "n_draw": 1575, "draws": 1000, "models": {}}
    for col in ["p_logistic_regression", "p_blend"]:
        p = shop[col].to_numpy(dtype=float)
        eces = []
        for _ in range(1000):
            pp = rng.choice(p, size=1575, replace=True)
            y = rng.binomial(1, pp)
            eces.append(evaluation.expected_calibration_error(y, pp))
        e = np.asarray(eces)
        out["models"][col] = {
            "ece_mean": float(e.mean()), "ece_median": float(np.median(e)),
            "ece_q10": float(np.quantile(e, 0.10)), "ece_q90": float(np.quantile(e, 0.90)),
            "prob_ece_le_0_02": float((e <= 0.02).mean()),
        }
    return out

def main():
    result = {
        "scope": "development_only_diagnostics",
        "protected_rows_loaded": False,
        "inner_domain_holdout": inner_domain_holdout(),
        "q4_domain_bootstrap": q4_domain_bootstrap(),
        "ece_noise_floor": ece_noise_floor(),
    }
    (QA / "domain_shift_diagnostics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "inner_domain_holdout": result["inner_domain_holdout"]["mean"],
        "q4_domain_bootstrap": result["q4_domain_bootstrap"],
        "ece_noise_floor": result["ece_noise_floor"],
    }, indent=2))

if __name__ == "__main__":
    main()
