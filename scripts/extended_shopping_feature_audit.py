"""Development-only Shopping, provenance, and feature-selection audits.

Never loads protected rows. Outputs:
  results/shopping_feature_audit.json
  results/shopping_ablation_models.csv
  results/feature_group_ablation.csv
  results/history_ctr_smoothing.csv
  results/interest_category_ctr.csv
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from arpeely import ctr, data, evaluation, tracking  # noqa: E402

RESULTS = ROOT / "results"
ALPHA = 30.0
SEED = data.SEED


def metric_block(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    prev = float(y.mean()) if len(y) else float("nan")
    out = {
        "n": int(len(y)), "positives": int(y.sum()), "prevalence": prev,
        "ap": float(average_precision_score(y, p)) if len(y) and y.sum() and y.sum() < len(y) else None,
        "ap_lift_over_prevalence": None,
        "roc_auc": float(roc_auc_score(y, p)) if len(y) and 0 < y.sum() < len(y) and np.std(p) > 0 else None,
        "log_loss": float(evaluation.log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))) if len(y) else None,
        "ece": float(evaluation.expected_calibration_error(y, p)) if len(y) and y.sum() else None,
    }
    if out["ap"] is not None and prev > 0:
        out["ap_lift_over_prevalence"] = out["ap"] - prev
    return out


def fit_lr(tr, ytr, num, cat, alpha=ALPHA, extra_frame=None, col_override=None):
    cols = num + cat
    pipe = ctr.make_lr_pipeline(num, cat, alpha=alpha)
    pipe.fit(tr[cols], ytr)
    return pipe


def eval_pipe(pipe, frame, num, cat, y, features=None):
    cols = (features if features is not None else num + cat)
    return pipe.predict_proba(frame[cols])[:, 1]


def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, _ = data.make_splits(df, seed=SEED)
    dev = df[df["split"] != "protected_test"].copy()
    wins = dev[dev["won_bid"] == 1].copy()
    tr = wins[wins["split"] == "dev_train"].reset_index(drop=True)
    va = wins[wins["split"] == "dev_val"].reset_index(drop=True)
    te = wins[wins["split"] == "dev_temporal"].reset_index(drop=True)
    ytr = tr["conversion"].astype(int).to_numpy()
    yva = va["conversion"].astype(int).to_numpy()
    yte = te["conversion"].astype(int).to_numpy()
    msh = te["cat_shopping"].to_numpy() == 1
    msh_v = va["cat_shopping"].to_numpy() == 1

    history_core = [c for c in data.NUM_USER if c != "interest_count"]
    inventory_cols = ["domain", "url", "ad_slot", "publisher_properties"]
    context_num = list(data.NUM_CONTEXT)
    other_context_cat = [c for c in data.CAT_CONTEXT if c not in inventory_cols]
    other_interests = [c for c in data.CAT_INTERESTS if c != "cat_shopping"]

    model_specs = {
        "shopping_only": (["cat_shopping"], []),
        "shopping_plus_history": (["cat_shopping"] + history_core, []),
        "shopping_plus_inventory": (["cat_shopping"], inventory_cols),
        "shopping_plus_history_inventory": (["cat_shopping"] + history_core, inventory_cols),
        "history_only": (history_core, []),
        "inventory_only": ([], inventory_cols),
        "context_only": (context_num, other_context_cat),
        "combined_minus_shopping": ([c for c in ctr.feature_config("combined")["num"] if c not in {"cat_shopping", "interest_count"}],
                                    list(data.CAT_CONTEXT)),
        "combined": (list(ctr.NUM_ALL), list(ctr.CAT_ALL)),
    }
    rows = []
    for name, (num, cat) in model_specs.items():
        pipe = fit_lr(tr, ytr, num, cat)
        pv = pipe.predict_proba(va[num + cat])[:, 1]
        pt = pipe.predict_proba(te[num + cat])[:, 1]
        overall = metric_block(yte, pt)
        val = metric_block(yva, pv)
        sh = metric_block(yte[msh], pt[msh])
        ns = metric_block(yte[~msh], pt[~msh])
        row = {
            "model": name, "n_num": len(num), "n_cat": len(cat),
            "val_ap": val["ap"], "val_log_loss": val["log_loss"], "val_ece": val["ece"],
            "temporal_ap": overall["ap"], "temporal_ap_lift_over_prevalence": overall["ap_lift_over_prevalence"],
            "temporal_roc_auc": overall["roc_auc"], "temporal_log_loss": overall["log_loss"],
            "temporal_ece": overall["ece"], "temporal_prevalence": overall["prevalence"],
            "shopping_ap": sh["ap"], "shopping_ap_lift_over_prevalence": sh["ap_lift_over_prevalence"],
            "shopping_roc_auc": sh["roc_auc"], "shopping_ece": sh["ece"],
            "shopping_prevalence": sh["prevalence"],
            "nonshopping_ap": ns["ap"], "nonshopping_ap_lift_over_prevalence": ns["ap_lift_over_prevalence"],
            "nonshopping_roc_auc": ns["roc_auc"], "nonshopping_ece": ns["ece"],
            "nonshopping_prevalence": ns["prevalence"],
        }
        rows.append(row)
        tracking.log_run("arpeely-extended-audit", f"shopping_ablation__{name}",
                         {"features": name, "alpha": ALPHA, "segment": "dev_temporal_wins"},
                         {"temporal_ap": overall["ap"], "temporal_ece": overall["ece"],
                          "shopping_ece": sh["ece"], "nonshopping_ap": ns["ap"]})
    ablation = pd.DataFrame(rows)
    ablation.to_csv(RESULTS / "shopping_ablation_models.csv", index=False)

    # Within-segment calibration + ranking lift table (same rows; explicit).
    segment_rows = []
    for _, r in ablation.iterrows():
        for seg, prefix in [("overall", "temporal"), ("Shopping", "shopping"), ("Non-Shopping", "nonshopping")]:
            segment_rows.append({
                "model": r["model"], "segment": seg, "n": int(len(te) if seg == "overall" else (msh.sum() if seg == "Shopping" else (~msh).sum())),
                "positives": int(yte.sum() if seg == "overall" else (yte[msh].sum() if seg == "Shopping" else yte[~msh].sum())),
                "prevalence": float(r[f"{prefix}_prevalence"]),
                "ap": float(r[f"{prefix}_ap"]) if pd.notna(r[f"{prefix}_ap"]) else None,
                "ap_lift_over_prevalence": float(r[f"{prefix}_ap_lift_over_prevalence"]) if pd.notna(r[f"{prefix}_ap_lift_over_prevalence"]) else None,
                "roc_auc": float(r[f"{prefix}_roc_auc"]) if pd.notna(r[f"{prefix}_roc_auc"]) else None,
                "ece": float(r[f"{prefix}_ece"]) if pd.notna(r[f"{prefix}_ece"]) else None,
            })
    pd.DataFrame(segment_rows).to_csv(RESULTS / "shopping_segment_calibration.csv", index=False)

    # ---- Interest category provenance / temporal stability ----
    cat_rows = []
    for c in data.CATEGORIES:
        col = f"cat_{c}"
        m_all = wins[col].to_numpy() == 1
        cat_rows.append({
            "category": c,
            "dev_wins_present": int(m_all.sum()),
            "dev_clicks_present": int(wins.loc[m_all, "conversion"].sum()),
            "dev_ctr_present": float(wins.loc[m_all, "conversion"].mean()) if m_all.any() else None,
            "dev_ctr_absent": float(wins.loc[~m_all, "conversion"].mean()) if (~m_all).any() else None,
            "temporal_wins_present": int((te[col].to_numpy() == 1).sum()),
            "temporal_ctr_present": float(te.loc[te[col] == 1, "conversion"].mean()) if (te[col] == 1).any() else None,
            "temporal_ctr_absent": float(te.loc[te[col] == 0, "conversion"].mean()) if (te[col] == 0).any() else None,
        })
    cat_ctr = pd.DataFrame(cat_rows)
    cat_ctr.to_csv(RESULTS / "interest_category_ctr.csv", index=False)

    hour = wins.groupby([wins["time"].dt.hour, "cat_shopping"])["conversion"].agg(["size", "sum", "mean"]).unstack()
    hourly = pd.DataFrame({
        "hour": sorted(wins["time"].dt.hour.unique()),
    })
    hour_sh = wins[wins["cat_shopping"] == 1].groupby(wins["time"].dt.hour)["conversion"].agg(["size", "sum", "mean"])
    hour_ns = wins[wins["cat_shopping"] == 0].groupby(wins["time"].dt.hour)["conversion"].agg(["size", "sum", "mean"])
    hourly["shopping_ctr"] = hourly["hour"].map(hour_sh["mean"])
    hourly["nonshopping_ctr"] = hourly["hour"].map(hour_ns["mean"])
    hourly["shopping_wins"] = hourly["hour"].map(hour_sh["size"])
    hourly["nonshopping_wins"] = hourly["hour"].map(hour_ns["size"])
    hourly["ctr_ratio"] = hourly["shopping_ctr"] / hourly["nonshopping_ctr"]

    domg = wins.groupby("domain")["cat_shopping"].agg(["mean", "size"])
    mixed_domains = domg[(domg["mean"] > 0) & (domg["mean"] < 1)].index
    mixed_wins = wins[wins["domain"].isin(mixed_domains)]
    mixed_seg = mixed_wins.groupby("cat_shopping")["conversion"].agg(["size", "sum", "mean"]).to_dict(orient="index")

    # ---- Feature group ablations ----
    groups = {
        # Drop interest_count too: interest_count == sum(12 category flags), so dropping only
        # cat_shopping lets LR reconstruct it linearly as interest_count - sum(other 11 flags).
        "shopping_with_interest_count_guard": ["cat_shopping", "interest_count"],
        "shopping_flag_only_collinearity_check": ["cat_shopping"],
        "other_interests": other_interests,
        "history_core": history_core,
        "cookie": ["cookie_age_days", "cookie_age_log", "cookie_age_zero", "cookie_history_contradiction"],
        "inventory_ids": inventory_cols,
        "device_geo_browser": ["device_type", "device_brand", "device_model", "state_code", "city", "postal_code",
                               "browser_family", "os_family", "detected_language"],
        "timing_viewability": context_num,
    }
    base_num, base_cat = list(ctr.NUM_ALL), list(ctr.CAT_ALL)
    base_pipe = fit_lr(tr, ytr, base_num, base_cat)
    base_pt = base_pipe.predict_proba(te[base_num + base_cat])[:, 1]
    base_m = metric_block(yte, base_pt)
    group_rows = []
    for gname, drop in groups.items():
        num = [c for c in base_num if c not in drop]
        cat = [c for c in base_cat if c not in drop]
        pipe = fit_lr(tr, ytr, num, cat)
        pt = pipe.predict_proba(te[num + cat])[:, 1]
        m = metric_block(yte, pt)
        group_rows.append({
            "group_dropped": gname, "n_dropped": len(drop),
            "temporal_ap": m["ap"], "delta_ap_vs_combined": m["ap"] - base_m["ap"],
            "temporal_log_loss": m["log_loss"], "delta_log_loss_vs_combined": m["log_loss"] - base_m["log_loss"],
            "temporal_ece": m["ece"], "temporal_roc_auc": m["roc_auc"],
        })
    group_df = pd.DataFrame(group_rows).sort_values("delta_log_loss_vs_combined", ascending=False)
    group_df.to_csv(RESULTS / "feature_group_ablation.csv", index=False)

    # ---- History CTR smoothing alternatives ----
    smooth_rows = []
    for label, a, b in [("current_2_20", 2.0, 20.0), ("raw_0_1", 0.0, 1.0), ("weak_0.5_5", 0.5, 5.0),
                        ("mild_1_10", 1.0, 10.0), ("strong_5_50", 5.0, 50.0), ("strong_10_100", 10.0, 100.0)]:
        tr_s = tr.copy(); va_s = va.copy(); te_s = te.copy()
        for frame in (tr_s, va_s, te_s):
            frame["hist_ctr_smooth"] = (frame["hist_clicks"] + a) / (frame["hist_impressions"] + b)
        pipe = fit_lr(tr_s, ytr, base_num, base_cat)
        pt = pipe.predict_proba(te_s[base_num + base_cat])[:, 1]
        m = metric_block(yte, pt)
        smooth_rows.append({
            "smoothing": label, "pseudo_clicks": a, "pseudo_impressions": b,
            "temporal_ap": m["ap"], "temporal_log_loss": m["log_loss"],
            "temporal_ece": m["ece"], "temporal_roc_auc": m["roc_auc"],
        })
    smooth_df = pd.DataFrame(smooth_rows).sort_values("temporal_log_loss")
    smooth_df.to_csv(RESULTS / "history_ctr_smoothing.csv", index=False)

    # ---- Explicit LR interaction test ----
    def add_interactions(frame: pd.DataFrame) -> pd.DataFrame:
        f = frame.copy()
        f["shop_x_hour_sin"] = f["cat_shopping"] * f["hour_sin"]
        f["shop_x_hour_cos"] = f["cat_shopping"] * f["hour_cos"]
        f["shop_x_hist_ctr"] = f["cat_shopping"] * f["hist_ctr_smooth"]
        f["shop_x_viewability"] = f["cat_shopping"] * f["viewability_clean"].fillna(f["viewability_clean"].median())
        f["shop_x_device_missing"] = f["cat_shopping"] * f["device_brand"].eq("MISSING").astype(float)
        return f
    tr_i, va_i, te_i = add_interactions(tr), add_interactions(va), add_interactions(te)
    inter_num = base_num + ["shop_x_hour_sin", "shop_x_hour_cos", "shop_x_hist_ctr",
                            "shop_x_viewability", "shop_x_device_missing"]
    inter_pipe = fit_lr(tr_i, ytr, inter_num, base_cat)
    pt_i = inter_pipe.predict_proba(te_i[inter_num + base_cat])[:, 1]
    pv_i = inter_pipe.predict_proba(va_i[inter_num + base_cat])[:, 1]
    inter_m = metric_block(yte, pt_i)
    inter_val = metric_block(yva, pv_i)

    # ---- Redundancy, dominance and split stability ----
    num_corr = tr[data.NUM_USER + data.NUM_CONTEXT].corr().abs()
    pairs = []
    cols = list(num_corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = float(num_corr.iloc[i, j])
            if v >= 0.75:
                pairs.append({"feature_a": cols[i], "feature_b": cols[j], "abs_corr": v})
    pairs = sorted(pairs, key=lambda r: r["abs_corr"], reverse=True)[:20]
    lr_imp = ctr.lr_feature_importance(base_pipe, top_n=500)
    total_abs = sum(r["abs"] for r in lr_imp)
    by_feature = {}
    for r in lr_imp:
        by_feature[r["feature"]] = by_feature.get(r["feature"], 0.0) + r["abs"]
    top_feats = sorted(by_feature.items(), key=lambda kv: kv[1], reverse=True)[:10]
    top10_share = sum(v for _, v in top_feats) / total_abs if total_abs else None
    # Time-split stability inside dev_train (early vs late 70/30) and top-feature sign agreement.
    tr_sorted = tr.sort_values("time")
    cut = int(len(tr_sorted) * 0.7)
    e_tr, l_tr = tr_sorted.iloc[:cut], tr_sorted.iloc[cut:]
    e_pipe = fit_lr(e_tr, e_tr["conversion"].astype(int), base_num, base_cat)
    l_pipe = fit_lr(l_tr, l_tr["conversion"].astype(int), base_num, base_cat)
    e_imp = {r["feature"]: r["coefficient"] for r in ctr.lr_feature_importance(e_pipe, top_n=500)}
    l_imp = {r["feature"]: r["coefficient"] for r in ctr.lr_feature_importance(l_pipe, top_n=500)}
    common = sorted(set(e_imp) & set(l_imp))
    ev = np.array([e_imp[c] for c in common]); lv = np.array([l_imp[c] for c in common])
    # Aggregate by source feature group coefficient sum for stability correlation.
    e_agg, l_agg = {}, {}
    for r in ctr.lr_feature_importance(e_pipe, top_n=10000):
        e_agg[r["feature"]] = e_agg.get(r["feature"], 0.0) + r["coefficient"]
    for r in ctr.lr_feature_importance(l_pipe, top_n=10000):
        l_agg[r["feature"]] = l_agg.get(r["feature"], 0.0) + r["coefficient"]
    fcommon = sorted(set(e_agg) & set(l_agg))
    ea = np.array([e_agg[f] for f in fcommon]); la = np.array([l_agg[f] for f in fcommon])
    stability = {
        "n_common_features": len(common),
        "encoded_coef_corr": float(np.corrcoef(ev, lv)[0, 1]) if len(common) > 2 else None,
        "encoded_sign_agreement": float((np.sign(ev) == np.sign(lv)).mean()) if len(common) else None,
        "feature_importance_corr": float(np.corrcoef(ea, la)[0, 1]) if len(fcommon) > 2 else None,
        "top_feature_overlap": sorted(set(k for k, _ in sorted(e_agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]) &
                                      set(k for k, _ in sorted(l_agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10])),
    }

    # Unseen categorical categories in dev_temporal relative to dev_train.
    unseen = {}
    for c in data.CAT_CONTEXT:
        train_vals = set(tr[c].astype(str).unique())
        test_vals = te[c].astype(str)
        unseen[c] = {
            "train_levels": len(train_vals),
            "temporal_rows_unseen_rate": float((~test_vals.isin(train_vals)).mean()),
            "temporal_levels_unseen": int(len(set(test_vals.unique()) - train_vals)),
        }
    any_unseen = np.zeros(len(te), dtype=bool)
    for c in data.CAT_CONTEXT:
        train_vals = set(tr[c].astype(str).unique())
        any_unseen |= ~te[c].astype(str).isin(train_vals).to_numpy()
    unseen["any_context_cat_unseen_temporal_rate"] = float(any_unseen.mean())

    # Shopping leakage/suspicious pattern summary.
    provenance = {
        "shopping_vs_nonshopping_ctr_dev": {
            "shopping": float(wins.loc[wins["cat_shopping"] == 1, "conversion"].mean()),
            "nonshopping": float(wins.loc[wins["cat_shopping"] == 0, "conversion"].mean()),
            "ratio": float(wins.loc[wins["cat_shopping"] == 1, "conversion"].mean() /
                           wins.loc[wins["cat_shopping"] == 0, "conversion"].mean()),
        },
        "shopping_vs_nonshopping_ctr_temporal": {
            "shopping": float(te.loc[te["cat_shopping"] == 1, "conversion"].mean()),
            "nonshopping": float(te.loc[te["cat_shopping"] == 0, "conversion"].mean()),
            "ratio": float(te.loc[te["cat_shopping"] == 1, "conversion"].mean() /
                           te.loc[te["cat_shopping"] == 0, "conversion"].mean()),
        },
        "hours_shopping_higher": int((hourly["shopping_ctr"] > hourly["nonshopping_ctr"]).sum()),
        "hours_total": int(len(hourly)),
        "hourly_ctr_ratio_min": float(hourly["ctr_ratio"].min()),
        "hourly_ctr_ratio_max": float(hourly["ctr_ratio"].max()),
        "domains_all_shopping": int((domg["mean"] == 1).sum()),
        "domains_all_nonshopping": int((domg["mean"] == 0).sum()),
        "domains_mixed": int(len(mixed_domains)),
        "mixed_domain_wins": int(len(mixed_wins)),
        "mixed_domain_segment_ctr": {str(k): v for k, v in mixed_seg.items()},
        "interpretation": (
            "Shopping-associated requests have ~50x CTR in every hour and inside mixed domains, "
            "far beyond typical pre-bid interest signal. Pre-bid availability/provenance is unverified; "
            "treat cat_shopping as a provenance-risk feature, not a causal/production-safe lift."
        ),
    }
    out = {
        "scope": "development_only",
        "protected_rows_used": False,
        "shopping_ablation_models": ablation.to_dict(orient="records"),
        "shopping_segment_calibration": segment_rows,
        "interest_category_ctr": cat_rows,
        "provenance_audit": provenance,
        "hourly_shopping_ctr": hourly.to_dict(orient="records"),
        "feature_selection": {
            "baseline_combined_temporal": base_m,
            "group_ablation": group_df.to_dict(orient="records"),
            "history_ctr_smoothing": smooth_df.to_dict(orient="records"),
            "lr_interaction_test": {
                "added_features": ["shop_x_hour_sin", "shop_x_hour_cos", "shop_x_hist_ctr",
                                   "shop_x_viewability", "shop_x_device_missing"],
                "validation": inter_val,
                "temporal": inter_m,
                "delta_temporal_ap_vs_combined": inter_m["ap"] - base_m["ap"],
                "delta_temporal_log_loss_vs_combined": inter_m["log_loss"] - base_m["log_loss"],
                "delta_temporal_ece_vs_combined": inter_m["ece"] - base_m["ece"],
            },
            "nonlinear_reference_from_existing_models": "CatBoost temporal AP 0.7155 vs LR alpha30 0.7043 on selection-time predictions (results/ctr_model_comparison.csv); nonlinear interactions add ranking but calibration remains the bottleneck.",
            "interest_count_identity_note": "interest_count equals the sum of the 12 cat_* flags, so dropping only cat_shopping during LR ablation lets the model reconstruct Shopping linearly; meaningful Shopping ablation must drop interest_count too.",
            "redundancy_top_pairs": pairs,
            "dominant_features": [{"feature": k, "abs_coef_sum": float(v), "share_of_abs_coef": float(v / total_abs)}
                                  for k, v in top_feats],
            "top10_share_of_total_abs_coef": float(top10_share),
            "split_stability": stability,
            "unseen_categories": unseen,
        },
    }
    (RESULTS / "shopping_feature_audit.json").write_text(json.dumps(out, indent=2))
    tracking.log_run("arpeely-extended-audit", "shopping_feature_audit_complete",
                     {"scope": "dev_only", "alpha": ALPHA},
                     {"best_ablation_temporal_ap": float(ablation["temporal_ap"].max()),
                      "shopping_only_ap": float(ablation.loc[ablation.model == "shopping_only", "temporal_ap"].iloc[0]),
                      "dominant_top10_share": float(top10_share)})
    print(ablation[["model", "temporal_ap", "temporal_log_loss", "temporal_ece",
                    "shopping_ap", "shopping_ece", "nonshopping_ap"]].round(4).to_string(index=False))
    print("\ngroup ablation:")
    print(group_df.round(4).to_string(index=False))
    print("\nsmoothing:")
    print(smooth_df.round(4).to_string(index=False))
    print("\ninteraction delta:", {k: out["feature_selection"]["lr_interaction_test"][k]
                                  for k in ["delta_temporal_ap_vs_combined", "delta_temporal_log_loss_vs_combined"]})
    print("top10 abs coef share:", round(top10_share, 4), "stability:", stability)
    print("wrote", RESULTS / "shopping_feature_audit.json")


if __name__ == "__main__":
    main()
