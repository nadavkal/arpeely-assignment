"""Stage 11 protected-test evaluation. Run ONLY after explicit human testset_exposure approval."""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, price, tracking  # noqa: E402
from arpeely.vw_adapter import VWCTRAdapter  # noqa: E402
from fit_finalists import vw_config  # noqa: E402

MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_domain_bootstrap(df: pd.DataFrame, p_a: np.ndarray, p_b: np.ndarray, threshold: float,
                            n_boot: int = 300, seed: int = 42) -> dict:
    """Paired domain-cluster bootstrap of AP/log_loss difference (a - b)."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"domain": df["domain"].astype(str).values, "y": df["conversion"].astype(int).values,
                      "a": p_a, "b": p_b})
    clusters = d["domain"].unique()
    diffs = []
    for _ in range(n_boot):
        boot = pd.concat([d[d["domain"] == c] for c in rng.choice(clusters, size=len(clusters), replace=True)],
                         ignore_index=True)
        if boot["y"].nunique() < 2:
            continue
        ma = evaluation.binary_metrics(boot["y"], boot["a"], threshold)
        mb = evaluation.binary_metrics(boot["y"], boot["b"], threshold)
        diffs.append({"ap": ma["ap"] - mb["ap"], "log_loss": ma["log_loss"] - mb["log_loss"]})
    out = {}
    if diffs:
        dd = pd.DataFrame(diffs)
        for c in dd.columns:
            out[c] = {"mean": float(dd[c].mean()), "lo": float(dd[c].quantile(0.025)),
                      "hi": float(dd[c].quantile(0.975))}
    return out


def main() -> None:
    fmeta = json.loads((MODELS / "finalists_meta.json").read_text())
    integrity = {"artifact_hashes": {}, "tree_count": None, "testset_sha": None, "assertions": {}}
    for fname, expected in fmeta["artifact_hashes"].items():
        actual = sha256(MODELS / fname)
        integrity["artifact_hashes"][fname] = {"expected": expected, "actual": actual, "match": actual == expected}
    assert all(v["match"] for v in integrity["artifact_hashes"].values()), "finalist hash mismatch"
    assert integrity["artifact_hashes"], "no artifact hashes in metadata"
    split_meta = json.loads((RESULTS / "split_meta.json").read_text())
    prot_path = data.PROCESSED_DIR / "protected_test.csv"
    integrity["testset_sha"] = sha256(prot_path)
    assert integrity["testset_sha"] == split_meta["protected_test_sha256"], "protected testset hash mismatch"

    prot = pd.read_csv(prot_path, low_memory=False)
    raw_prot = prot
    for c in data.CAT_CONTEXT:
        if c in prot:
            prot[c] = prot[c].fillna("MISSING").astype(str)
    cfg = fmeta["ctr"]["feature_config"]
    cols = cfg["num"] + cfg["cat"]
    wins = prot[prot["won_bid"] == 1].copy()
    y = wins["conversion"].astype(int).to_numpy()
    print(f"protected rows={len(prot):,} wins={len(wins):,} clicks={int(y.sum()):,} CTR={y.mean():.4%}")
    raw_wins = raw_prot[raw_prot["won_bid"] == 1]
    integrity["profile"] = {
        "rows": int(len(prot)), "bidded": int((prot["bidded"] == 1).sum()), "wins": int(len(wins)),
        "clicks": int(y.sum()), "shopping_present_requests": int(prot["cat_shopping"].sum()),
        "seen_categories": sorted(prot["cat_shopping"].dropna().unique().tolist()),
        "wins_shopping": int(wins["cat_shopping"].sum()),
        "wins_non_shopping": int((wins["cat_shopping"] == 0).sum()),
        "clicks_shopping": int(wins.loc[wins["cat_shopping"] == 1, "conversion"].sum()),
        "clicks_non_shopping": int(wins.loc[wins["cat_shopping"] == 0, "conversion"].sum()),
        "cookie_age_zero_rate": float((prot["cookie_age_days"] == 0).mean()),
        "device_brand_missing_rate_raw": float(raw_wins["device_brand"].isna().mean()),
        "note": "device_brand_missing_rate_raw measured before MISSING sentinel fill; in the recorded run_9f0771f1ec29 profile key device_brand_missing_rate was computed after fill and is 0.0 (invalid field).",
    }

    # Predict on all protected requests for replay; evaluate CTR on served rows.
    lr_bundle = joblib.load(MODELS / "final_lr.joblib")
    cat = CatBoostClassifier(); cat.load_model(str(MODELS / "final_catboost.cbm"))
    integrity["tree_count"] = int(cat.tree_count_)
    assert integrity["tree_count"] <= int(fmeta["ctr"].get("frozen_iterations", fmeta["ctr"]["catboost"]["iterations"])), "CatBoost tree count exceeds frozen iterations"
    vw_meta = joblib.load(MODELS / "final_vw_adapter.joblib")
    vw = VWCTRAdapter(vw_config(vw_meta["config"]))
    vw.means_ = vw_meta["means"]; vw.stds_ = vw_meta["stds"]; vw.medians_ = vw_meta["medians"]
    vw.model_path = Path(vw_meta["model_path"])
    p_win = {
        "logistic_regression": lr_bundle["pipeline"].predict_proba(wins[cols])[:, 1],
        "catboost": ctr.predict_catboost(cat, wins, cfg["num"], cfg["cat"]),
        "vowpal_wabbit": vw.predict_proba(wins),
    }
    p_win["blend_lr_cat"] = 0.5 * (p_win["logistic_regression"] + p_win["catboost"])
    thresholds = fmeta["ctr"]["thresholds"]
    rows = []
    calib = {}
    prev = float(y.mean())
    m_base = evaluation.binary_metrics(y, np.full(len(y), prev), 0.5)
    rows.append({"model": "constant_prevalence_baseline", "ece": None, **m_base})
    for name, p in p_win.items():
        thr = float(thresholds["blend" if name == "blend_lr_cat" else name])
        m = evaluation.binary_metrics(y, p, thr)
        ece = evaluation.expected_calibration_error(y, p)
        rows.append({"model": name, "ece": ece, **m})
        calib[name] = evaluation.calibration_table(y, p).to_dict(orient="records")
        tracking.log_run("arpeely-protected", f"protected_ctr__{name}", {"model": name, "threshold": thr},
                         {k: m[k] for k in ["roc_auc", "ap", "log_loss", "brier", "precision", "recall", "f1"]} | {"ece": ece})
    ctr_df = pd.DataFrame(rows)
    ctr_df.to_csv(RESULTS / "protected_ctr_metrics.csv", index=False)
    best_ap = float(ctr_df.loc[ctr_df["model"] != "constant_prevalence_baseline", "ap"].max())
    integrity["assertions"]["beats_constant_ap"] = bool(best_ap > m_base["ap"])
    assert best_ap > m_base["ap"], "CTR models do not beat constant baseline AP"

    # Cluster bootstrap by domain on blend predictions and paired comparisons.
    tmp = pd.DataFrame({"domain": wins["domain"].astype(str).values, "y": y, "p": p_win["blend_lr_cat"]})
    cb = evaluation.cluster_bootstrap_metrics(tmp, "y", "p", "domain", threshold=float(thresholds["blend"]), n_boot=300, seed=data.SEED)
    paired = {
        "blend_minus_catboost": paired_domain_bootstrap(wins, p_win["blend_lr_cat"], p_win["catboost"], float(thresholds["blend"])),
        "blend_minus_lr": paired_domain_bootstrap(wins, p_win["blend_lr_cat"], p_win["logistic_regression"], float(thresholds["blend"])),
        "blend_minus_vw": paired_domain_bootstrap(wins, p_win["blend_lr_cat"], p_win["vowpal_wabbit"], float(thresholds["blend"])),
    }
    (RESULTS / "protected_ctr_domain_bootstrap.json").write_text(json.dumps({"blend": cb, "paired": paired}, indent=2))

    # Segment metrics on protected (report counts; Non-Shopping small-sample warning).
    seg_rows = []
    for seg_val, seg_name in [(1, "Shopping"), (0, "Non-Shopping")]:
        mask = wins["cat_shopping"].to_numpy() == seg_val
        seg_info = {"segment": seg_name, "wins": int(mask.sum()), "clicks": int(y[mask].sum()),
                    "small_sample_warning": bool(seg_name == "Non-Shopping" and y[mask].sum() < 100)}
        if mask.sum() and y[mask].sum() > 0:
            for name, p in p_win.items():
                thr = float(thresholds["blend" if name == "blend_lr_cat" else name])
                m = evaluation.binary_metrics(y[mask], p[mask], thr)
                seg_rows.append({"model": name, "segment": seg_name, "ece": evaluation.expected_calibration_error(y[mask], p[mask]), **seg_info, **m})
    pd.DataFrame(seg_rows).to_csv(RESULTS / "protected_ctr_segment_metrics.csv", index=False)

    # Isotonic calibrator fit on dev_val only, applied to protected (diagnostic; no protected fit).
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=data.SEED)
    dev_val = df[(df["split"] == "dev_val") & (df["won_bid"] == 1)].copy()
    yv = dev_val["conversion"].astype(int).to_numpy()
    pv_lr = lr_bundle["pipeline"].predict_proba(dev_val[cols])[:, 1]
    pv_cat = ctr.predict_catboost(cat, dev_val, cfg["num"], cfg["cat"])
    pv_blend = 0.5 * (pv_lr + pv_cat)
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv_blend, yv)
    pb_cal = iso.predict(p_win["blend_lr_cat"])
    m_cal = evaluation.binary_metrics(y, pb_cal, float(thresholds["blend"]))
    cal_row = {"model": "blend_isotonic_devval", "ece": evaluation.expected_calibration_error(y, pb_cal), **m_cal}
    pd.DataFrame([cal_row]).to_csv(RESULTS / "protected_ctr_calibrated_metrics.csv", index=False)

    # Q4 protected evaluation on first-price participated rows with observed feedback_bid.
    fp = price.fp_threshold_rows(prot, include_protected=True)
    te_fp = fp[fp["split"] == "protected_test"].copy()
    q = float(fmeta["price"]["q"])
    h = joblib.load(MODELS / "final_price_hierarchical_q80.joblib")
    lgb = joblib.load(MODELS / "final_price_lightgbm_q80.joblib")
    bid_global = np.full(len(te_fp), float(h["models"]["global"]["global"]))
    bid_h = price.hierarchical_predict(te_fp, h["models"], q)
    bid_l = price.predict_lightgbm_quantile(lgb["bundle"], te_fp, lgb["state"])
    qrows = []
    for name, bid in [("global_q80", bid_global), ("hierarchical_q80", bid_h), ("lightgbm_q80", bid_l)]:
        m = price.quantile_metrics(te_fp["feedback_bid"].to_numpy(), bid, q)
        qrows.append({"method": name, "ece": None, **m})
        tracking.log_run("arpeely-protected", f"protected_price__{name}",
                         {"method": name, "q": q},
                         {k: m[k] for k in ["coverage", "coverage_gap", "pinball_loss", "mean_bid"]})
    q_df = pd.DataFrame(qrows)
    q_df.to_csv(RESULTS / "protected_price_metrics.csv", index=False)
    per_slot = {
        "global_q80": price.per_slot_coverage(te_fp, bid_global, q, 20),
        "hierarchical_q80": price.per_slot_coverage(te_fp, bid_h, q, 20),
        "lightgbm_q80": price.per_slot_coverage(te_fp, bid_l, q, 20),
    }
    (RESULTS / "protected_price_per_slot.json").write_text(json.dumps(per_slot, indent=2))
    sparse_summary = {k: {"n_supported_slots": v["n_supported_slots"], "supported_coverage": v["supported_coverage"],
                          "sparse_rows": v["sparse_rows"], "sparse_coverage": v["sparse_coverage"]}
                      for k, v in per_slot.items()}
    (RESULTS / "protected_price_sparse_summary.json").write_text(json.dumps(sparse_summary, indent=2))

    # Profit simulation on protected first-price threshold rows (frozen CTR blend + price bids).
    p_click_fp = 0.5 * (lr_bundle["pipeline"].predict_proba(te_fp[cols])[:, 1]
                        + ctr.predict_catboost(cat, te_fp, cfg["num"], cfg["cat"]))
    prof_rows = []
    for R in [0.5, 1.0, 2.0]:
        for pname, bid in [("global_q80", bid_global), ("hierarchical_q80", bid_h), ("lightgbm_q80", bid_l),
                           ("fixed_1.0", np.full(len(te_fp), 1.0)),
                           ("fixed_2.0", np.full(len(te_fp), 2.0))]:
            m = price.replay_profit(te_fp, p_click_fp, bid, R)
            prof_rows.append({"policy": pname, "revenue_per_click": R, **m})
            tracking.log_run("arpeely-protected", f"protected_profit__{pname}__R{R}",
                             {"policy": pname, "R": R},
                             {k: m[k] for k in ["sim_win_rate", "spend_per_1000", "gross_revenue_per_1000",
                                                "net_surplus_per_1000", "roi"] if m[k] is not None})
    prof_df = pd.DataFrame(prof_rows)
    prof_df.to_csv(RESULTS / "protected_profit_simulation.csv", index=False)
    (RESULTS / "protected_calibration_curves.json").write_text(json.dumps(calib, indent=2))

    # Acceptance assertions (diagnostic bounds declared in protocol v1).
    ece_models = ctr_df.loc[ctr_df["model"] != "constant_prevalence_baseline", "ece"]
    integrity["assertions"]["ece_below_0.05_all_models"] = bool((ece_models < 0.05).all())
    integrity["assertions"]["ece_below_0.02_all_models"] = bool((ece_models < 0.02).all())
    assert integrity["assertions"]["ece_below_0.05_all_models"], "calibration diagnostic bound ECE<0.05 violated"
    integrity["ece_by_model"] = {r["model"]: (None if pd.isna(r["ece"]) else float(r["ece"])) for _, r in ctr_df.iterrows()}
    (RESULTS / "protected_integrity.json").write_text(json.dumps(integrity, indent=2))

    print(ctr_df[["model", "roc_auc", "ap", "log_loss", "brier", "f1", "ece"]].round(4).to_string(index=False))
    print(q_df.round(4).to_string(index=False))
    print(prof_df[prof_df["revenue_per_click"] == 1.0][["policy", "sim_win_rate", "net_surplus_per_1000", "roi"]].round(2).to_string(index=False))
    print("wrote protected results")


if __name__ == "__main__":
    main()
