"""Development-only production latency/throughput/memory benchmark (no deployment)."""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, price, tracking  # noqa: E402
from arpeely.vw_adapter import VWCTRAdapter  # noqa: E402
from fit_finalists import vw_config  # noqa: E402

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
N = 2000


def measure(fn, frame, repeats=5):
    fn(frame)  # warm-up / caches
    times, peaks = [], []
    for _ in range(repeats):
        tracemalloc.start()
        t0 = time.perf_counter()
        out = fn(frame)
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(dt)
        peaks.append(peak)
        assert len(out) == len(frame) and np.isfinite(out).all()
    med = float(np.median(times))
    return {
        "n_rows": int(len(frame)),
        "median_latency_s": med,
        "per_row_latency_us": med / len(frame) * 1e6,
        "throughput_rows_per_s": len(frame) / med if med > 0 else None,
        "peak_traced_memory_mb": float(np.median(peaks) / (1024 ** 2)),
    }


def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"].copy()
    wins = dev[(dev["split"] == "dev_temporal") & (dev["won_bid"] == 1)].head(N).copy()
    fp = price.fp_threshold_rows(dev)
    fp_t = fp[fp["split"] == "dev_temporal"].head(N).copy()
    fmeta = json.loads((MODELS / "finalists_meta.json").read_text())
    cfg = fmeta["ctr"]["feature_config"]
    cols = cfg["num"] + cfg["cat"]

    rows = []
    t0 = time.perf_counter()
    lr_bundle = joblib.load(MODELS / "final_lr.joblib")
    lr_load = time.perf_counter() - t0
    lr = lr_bundle["pipeline"]
    rows.append({
        "model": "logistic_regression_final", "task": "ctr", **measure(lambda f: lr.predict_proba(f[cols])[:, 1], wins),
        "model_load_s": lr_load, "model_size_mb": (MODELS / "final_lr.joblib").stat().st_size / (1024 ** 2),
        "complexity": "one-hot linear; sparse matrix; ~thousands of coefficients",
        "update_capability": "batch refit (lbfgs pipeline has no partial_fit/warm_start configured); cheap full retrain",
    })
    t0 = time.perf_counter()
    cat = CatBoostClassifier(); cat.load_model(str(MODELS / "final_catboost.cbm"))
    cat_load = time.perf_counter() - t0
    rows.append({
        "model": "catboost_final", "task": "ctr",
        **measure(lambda f: ctr.predict_catboost(cat, f, cfg["num"], cfg["cat"]), wins),
        "model_load_s": cat_load, "model_size_mb": (MODELS / "final_catboost.cbm").stat().st_size / (1024 ** 2),
        "complexity": "200 trees, depth 6, categorical splits",
        "update_capability": "batch refit or continuation training; heavier retrain than LR/VW",
    })
    t0 = time.perf_counter()
    vw_meta = joblib.load(MODELS / "final_vw_adapter.joblib")
    vw = VWCTRAdapter(vw_config(vw_meta["config"]))
    vw.means_ = vw_meta["means"]; vw.stds_ = vw_meta["stds_"] if "stds_" in vw_meta else vw_meta["stds"]
    vw.medians_ = vw_meta["medians"]; vw.model_path = Path(vw_meta["model_path"])
    vw_load = time.perf_counter() - t0
    rows.append({
        "model": "vowpal_wabbit_final", "task": "ctr", **measure(lambda f: vw.predict_proba(f), wins, repeats=3),
        "model_load_s": vw_load,
        "model_size_mb": (Path(vw_meta["model_path"]).stat().st_size + (MODELS / "final_vw_adapter.joblib").stat().st_size) / (1024 ** 2),
        "complexity": "hashed sparse linear/FTRL; 22-bit hashing + namespaces/interactions",
        "update_capability": "native online/FTRL streaming possible; current adapter invokes VW CLI batch per fit/predict call (process overhead dominates)",
    })
    # Price finalists.
    t0 = time.perf_counter()
    lgb_bundle = joblib.load(MODELS / "final_price_lightgbm_q80.joblib")
    lgb_load = time.perf_counter() - t0
    rows.append({
        "model": "lightgbm_quantile_q80_final", "task": "win_price",
        **measure(lambda f: price.predict_lightgbm_quantile(lgb_bundle["bundle"], f, lgb_bundle["state"]), fp_t),
        "model_load_s": lgb_load,
        "model_size_mb": (MODELS / "final_price_lightgbm_q80.joblib").stat().st_size / (1024 ** 2),
        "complexity": "300 trees, 31 leaves, quantile objective, categorical encoding state",
        "update_capability": "batch refit; one model per target quantile unless multi-quantile objective used",
    })
    t0 = time.perf_counter()
    hier = joblib.load(MODELS / "final_price_hierarchical_q80.joblib")
    hier_load = time.perf_counter() - t0
    rows.append({
        "model": "hierarchical_empirical_q80_final", "task": "win_price",
        **measure(lambda f: price.hierarchical_predict(f, hier["models"], float(hier["q"])), fp_t),
        "model_load_s": hier_load, "model_size_mb": (MODELS / "final_price_hierarchical_q80.joblib").stat().st_size / (1024 ** 2),
        "complexity": "hash lookups (slot/url/domain) with global fallback",
        "update_capability": "incremental count/quantile sketches possible; batch joblib map currently",
    })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "production_benchmark.csv", index=False)
    payload = {
        "scope": "local_development_benchmark_only", "deployed": False,
        "hardware_note": "single local machine; comparative timing only, not production SLA",
        "n_rows": N,
        "examples_per_task": {"ctr": "dev_temporal served wins", "win_price": "dev_temporal first-price threshold rows"},
        "results": rows,
        "recommendation": (
            "LR is the lowest-complexity batch model and simplest retrain; hierarchical quantiles are cheapest and fast for pricing but brittle cold-start; "
            "CatBoost/LightGBM add nonlinearity at large memory/latency cost; VW's current subprocess/file adapter is orders of magnitude slower than in-process scoring, "
            "so an in-process/daemon VW scorer would be required before considering it for low-latency serving. No deployment performed."
        ),
    }
    (RESULTS / "production_benchmark.json").write_text(json.dumps(payload, indent=2))
    tracking.log_run("arpeely-extended-audit", "production_benchmark",
                     {"n_rows": N, "local_only": True},
                     {r["model"] + "_throughput": r["throughput_rows_per_s"] for r in rows})
    print(out[["model", "task", "n_rows", "median_latency_s", "throughput_rows_per_s",
               "peak_traced_memory_mb", "model_size_mb"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
