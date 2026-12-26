"""Compile the single source JSON for notebook/report summary metrics (saved artifacts only)."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = ROOT / "figures"


def read_json(name):
    return json.loads((R / name).read_text())


def table_records(frame: pd.DataFrame, cols=None, head=None, sort_by=None, ascending=True,
                  index_name="idx") -> list[dict]:
    d = frame.copy()
    if cols is not None:
        d = d[cols]
    if sort_by is not None:
        by = [sort_by] if isinstance(sort_by, str) else sort_by
        asc = [ascending] * len(by) if isinstance(ascending, bool) else ascending
        d = d.sort_values(by, ascending=asc)
    if head is not None:
        d = d.head(head)
    d = d.reset_index() if not isinstance(d.index, pd.RangeIndex) else d.reset_index(drop=True)
    if index_name in d.columns and "index" in d.columns:
        d = d.rename(columns={"index": index_name})
    d = d.replace([np.inf, -np.inf], np.nan)
    records = d.to_dict(orient="records")
    out = []
    for row in records:
        clean = {}
        for k, v in row.items():
            k = str(k)
            if isinstance(v, (np.floating, float)):
                clean[k] = None if pd.isna(v) else round(float(v), 6)
            elif isinstance(v, (np.integer, int)):
                clean[k] = int(v)
            elif isinstance(v, (np.bool_, bool)):
                clean[k] = bool(v)
            elif pd.isna(v):
                clean[k] = None
            else:
                clean[k] = str(v)
        out.append(clean)
    return out


def figure_payload(name: str) -> dict:
    path = FIG / name
    raw = path.read_bytes()
    return {"path": f"figures/{name}", "sha256": hashlib.sha256(raw).hexdigest(),
            "png_base64": base64.b64encode(raw).decode("ascii")}


def main() -> None:
    eda = read_json("eda_summary.json")
    split_meta = read_json("split_meta.json")
    challenger = read_json("challenger_metrics.json")
    protected_boot = read_json("protected_ctr_domain_bootstrap.json")
    protected_integrity = read_json("protected_integrity.json")
    protected_challenger = read_json("protected_challenger_metrics.json")
    shopping_audit = read_json("shopping_feature_audit.json")
    val_summary = read_json("validation_regime_summary.json")
    cal_refit = read_json("calibration_refit_check.json")
    pricing_diag = read_json("pricing_uncertainty_monotonicity.json")
    policy_diag = read_json("policy_replay_diagnostics.json")
    production = read_json("production_benchmark.json")
    business_value = read_json("business_value_audit.json")
    profit_correction = read_json("protected_profit_correction.json")

    fs = pd.read_csv(R / "ctr_feature_set_best.csv").set_index("feature_set")
    comp = pd.read_csv(R / "ctr_model_comparison.csv").set_index("model")
    pc = pd.read_csv(R / "protected_ctr_metrics.csv").set_index("model")
    pseg = pd.read_csv(R / "protected_ctr_segment_metrics.csv")
    pp = pd.read_csv(R / "protected_price_metrics.csv").set_index("method")
    finp = pd.read_csv(R / "finalists_temporal_confirmation_price.csv").set_index("method")
    wp = pd.read_csv(R / "win_price_quantile_results.csv")
    wp_main = wp[(wp["q"] == 0.8) & (wp["split"] == "temporal")].set_index("method")
    calib = pd.read_csv(R / "ctr_calibration_results.csv")
    segres = pd.read_csv(R / "ctr_segment_results.csv")
    cw = pd.read_csv(R / "ctr_class_weight_results.csv")
    cold_old = pd.read_csv(R / "win_price_cold_start.csv")
    prof = pd.read_csv(R / "profit_simulation.csv")
    profp = pd.read_csv(R / "protected_profit_simulation_corrected.csv")
    policy_summary = pd.read_csv(R / "policy_replay_summary.csv")
    support_bins = pd.read_csv(R / "pricing_support_bins.csv")
    slot_unc = pd.read_csv(R / "pricing_slot_uncertainty.csv")
    val_regimes = pd.read_csv(R / "validation_regimes.csv")
    prod_bench = pd.read_csv(R / "production_benchmark.csv")
    business_cal = pd.read_csv(R / "business_calibration_expected_clicks.csv")

    pseg_blend = pseg[pseg["model"] == "blend_lr_cat"].set_index("segment")

    summary = {
        "source": "results/assignment_summary.json",
        "scopes": {
            "development": "dev_train/dev_val/dev_temporal only (protected rows excluded)",
            "protected": "saved Stage 11 single-exposure outputs; separately revalidated post-hoc, not tuned",
        },
        "q1_dataset": {
            "raw_rows": 249232,
            "raw_columns": 27,
            "unique_users": 249232,
            "unique_domains_after_sentinel": 8636,
            "missing_domain_rows": 10,
            "split_counts": split_meta["split_counts"],
            "dev_funnel": eda["funnel_dev"],
            "shopping_diagnostic_dev": eda["shopping_diagnostic_dev"],
            "cookie_age_zero_rate_dev": eda["cookie_age_zero_rate_dev"],
            "first_price_threshold_rows_dev": eda["first_price_feedback_profile_dev"]["n"],
        },
        "q2_ctr": {
            "dev_temporal_lr_baseline": {
                "ap": float(comp.loc["logistic_regression", "temporal_ap"]),
                "log_loss": float(comp.loc["logistic_regression", "temporal_log_loss"]),
                "ece": float(comp.loc["logistic_regression", "temporal_ece"]),
            },
            "dev_temporal_raw_blend": challenger["ctr"]["raw_blend_temporal"],
            "dev_temporal_calibrated_blend": challenger["ctr"]["calibrated_blend_temporal"],
            "dev_thresholds": challenger["ctr"]["thresholds"],
            "dev_segment_policy_temporal": challenger["ctr"]["segment_policy_temporal"],
            "dev_paired_bootstrap_blend_minus_lr": challenger["ctr"]["paired_bootstrap_blend_minus_lr_temporal"],
            "dev_penalized_composite": challenger["penalized_composite_dev_temporal"],
            "protected_saved": {
                "testset": protected_integrity["profile"],
                "lr_ap": float(pc.loc["logistic_regression", "ap"]),
                "lr_ece": float(pc.loc["logistic_regression", "ece"]),
                "blend_ap": float(pc.loc["blend_lr_cat", "ap"]),
                "blend_ece": float(pc.loc["blend_lr_cat", "ece"]),
                "constant_baseline_ap": float(pc.loc["constant_prevalence_baseline", "ap"]),
                "blend_shopping_ece": float(pseg_blend.loc["Shopping", "ece"]),
                "blend_shopping_ap": float(pseg_blend.loc["Shopping", "ap"]),
                "blend_nonshopping_ece": float(pseg_blend.loc["Non-Shopping", "ece"]),
                "blend_nonshopping_ap": float(pseg_blend.loc["Non-Shopping", "ap"]),
                "blend_nonshopping_recall": float(pseg_blend.loc["Non-Shopping", "recall"]),
                "blend_nonshopping_fn": int(pseg_blend.loc["Non-Shopping", "fn"]),
                "blend_ap_ci": [float(protected_boot["blend"]["ap"]["lo"]),
                                float(protected_boot["blend"]["ap"]["hi"])],
            },
        },
        "q3_user_history": {
            "dev_temporal_models": {
                "context_only": challenger["q3_no_shopping_ablation"]["models"]["context_only"],
                "minus_shopping": challenger["q3_no_shopping_ablation"]["models"]["minus_shopping"],
                "combined": {
                    "temporal_ap": float(fs.loc["combined", "temporal_ap"]),
                    "temporal_roc_auc": float(fs.loc["combined", "temporal_roc_auc"]),
                    "val_log_loss": float(fs.loc["combined", "val_log_loss"]),
                },
                "user_numeric_only": {
                    "temporal_ap": float(fs.loc["user_numeric_only", "temporal_ap"]),
                    "temporal_roc_auc": float(fs.loc["user_numeric_only", "temporal_roc_auc"]),
                    "val_log_loss": float(fs.loc["user_numeric_only", "val_log_loss"]),
                },
            },
            "no_shopping_ablation_lift": challenger["q3_no_shopping_ablation"][
                "paired_bootstrap_minus_shopping_minus_context_only_temporal_ap"],
            "shopping_removal_delta_ap": float(
                fs.loc["minus_shopping", "temporal_ap"] - fs.loc["combined", "temporal_ap"]),
        },
        "q4_win_price": {
            "dev_temporal_selection_time": {
                m: {k: float(wp_main.loc[m, k]) for k in ["coverage", "pinball_loss", "mean_bid"]}
                for m in ["global_q", "domain_q", "url_slot_q", "hierarchical_q", "lightgbm_quantile_q"]
            },
            "dev_temporal_frozen_finalists": {
                m: {k: float(finp.loc[m, k]) for k in ["coverage", "pinball_loss", "mean_bid"]}
                for m in ["hierarchical_q80", "lightgbm_q80"]
            },
            "dev_temporal_challenger": {
                "config": {k: challenger["q4_price"]["selected"][k] for k in ["min_support", "k"]},
                "selection_rule": challenger["q4_price"]["selection_rule"],
                "metrics": challenger["q4_price"]["selected"]["temporal"],
                "per_slot": challenger["q4_price"]["selected"]["per_slot_temporal"],
            },
            "inner_dev_unseen_domain_5seed": challenger["q4_price"]["inner_dev_unseen_domain_5seed"],
            "protected_saved": {
                m: {k: float(pp.loc[m, k]) for k in ["coverage", "coverage_gap", "pinball_loss", "mean_bid"]}
                for m in ["global_q80", "hierarchical_q80", "lightgbm_q80"]
            },
        },
        "profit_replay": {
            "units": "USD per 1,000 eligible first-price threshold rows; bid/feedback_bid are CPM USD, p_click is probability per won impression, R is USD per click",
            "correct_formula_per_row": "won * (p_click * R - bid / 1000) USD; output scales sum/n*1000",
            "original_bug": "replay_profit multiplied both gross and cost by 1000 before per-1,000 scaling",
            "protected_original_artifact_preserved": "results/protected_profit_simulation.csv",
            "protected_correction_metadata": profit_correction,
            "dev_R1": table_records(prof[prof["revenue_per_click"] == 1.0].sort_values("net_surplus_per_1000", ascending=False),
                                    cols=["policy", "sim_win_rate", "expected_clicks_per_1000", "spend_per_1000",
                                          "gross_revenue_per_1000", "net_surplus_per_1000", "roi"]),
            "protected_R1_corrected": table_records(profp[profp["revenue_per_click"] == 1.0],
                                                    cols=["policy", "sim_win_rate", "spend_per_1000",
                                                          "gross_revenue_per_1000", "net_surplus_per_1000", "roi"]),
        },
        "shopping_audit": {
            "provenance": shopping_audit["provenance_audit"],
            "ablation_models": shopping_audit["shopping_ablation_models"],
            "segment_calibration": shopping_audit["shopping_segment_calibration"],
            "interest_category_ctr": shopping_audit["interest_category_ctr"],
        },
        "feature_selection_audit": shopping_audit["feature_selection"],
        "evaluation_audit": {
            "regimes": val_summary,
            "calibration_refit": cal_refit,
        },
        "pricing_diagnostics": {
            "support_bin_performance": pricing_diag["support_bin_performance"],
            "slot_uncertainty": pricing_diag["slot_uncertainty"],
            "monotonicity": pricing_diag["monotonicity"],
            "auction_mechanics": pricing_diag["auction_mechanics"],
            "shrinkage_grid_sensitivity": pricing_diag["shrinkage_grid_sensitivity"],
        },
        "policy_replay": {
            "diagnostics": policy_diag,
            "R1_summary": table_records(policy_summary[policy_summary["revenue_per_click"] == 1.0]),
        },
        "production_benchmark": production,
        "business_value": {
            "calibration_expected_clicks": business_value["calibration_expected_clicks"],
            "conclusion": business_value["conclusion"],
            "threshold_reassessment_R1": [r for r in business_value["threshold_reassessment"] if r["revenue_per_click"] == 1.0],
            "break_even_click_probability": business_value["break_even_click_probability"],
        },
        "hard_gates_dev": challenger["hard_gates_dev_temporal"],
        "protected_challenger_revalidation": {
            "scope": protected_challenger["scope"],
            "authorization": protected_challenger["authorization"],
            "thresholds": protected_challenger["thresholds"],
            "segments": protected_challenger["segments"],
            "global_single_threshold": protected_challenger["global_single_threshold"],
            "segment_policy": protected_challenger["segment_policy"],
            "ctr": protected_challenger["ctr"],
            "paired_bootstrap_blend_minus_lr": protected_challenger["paired_bootstrap_blend_minus_lr"],
            "q4": protected_challenger["q4"],
            "q3_no_shopping_ablation": protected_challenger["q3_no_shopping_ablation"],
            "penalized_composite_protected": protected_challenger["penalized_composite_protected"],
            "gates": protected_challenger["gates"],
        },
    }
    embedded = {
        "tables": {
            "dev_funnel": table_records(pd.DataFrame.from_dict(summary["q1_dataset"]["dev_funnel"], orient="index").reset_index().rename(columns={"index": "metric", 0: "value"})),
            "ctr_model_comparison": table_records(comp.reset_index(), cols=["model", "val_log_loss", "val_roc_auc", "val_ap", "temporal_roc_auc", "temporal_ap", "temporal_log_loss", "temporal_ece", "temporal_precision", "temporal_recall", "temporal_f1"]),
            "ctr_feature_set_best": table_records(pd.read_csv(R / "ctr_feature_set_best.csv"), cols=["feature_set", "alpha", "val_log_loss", "val_roc_auc", "val_ap", "temporal_ap", "temporal_f1"]),
            "ctr_calibration_results": table_records(calib, cols=["model", "raw_temporal_log_loss", "raw_temporal_ece", "isotonic_temporal_log_loss", "isotonic_temporal_ece", "raw_temporal_f1"]),
            "ctr_segment_results": table_records(segres.sort_values(["segment", "ap"], ascending=[True, False]).head(14), cols=["model_family", "model_type", "segment", "ap", "log_loss", "f1", "temporal_positives"]),
            "ctr_class_weight_results": table_records(cw, cols=["model_family", "positive_weight", "val_f1", "temporal_precision", "temporal_recall", "temporal_f1", "temporal_ap"]),
            "win_price_q80_temporal": table_records(wp_main.reset_index(), cols=["method", "coverage", "coverage_gap", "pinball_loss", "mean_bid"]),
            "win_price_cold_start": table_records(cold_old),
            "profit_simulation_R1": table_records(prof[prof["revenue_per_click"] == 1.0].sort_values("net_surplus_per_1000", ascending=False).head(18), cols=["policy", "revenue_per_click", "sim_win_rate", "spend_per_1000", "gross_revenue_per_1000", "net_surplus_per_1000", "roi"]),
            "protected_ctr_metrics": table_records(pc.reset_index(), cols=["model", "n", "positives", "roc_auc", "ap", "log_loss", "ece", "precision", "recall", "f1"]),
            "protected_price_metrics": table_records(pp.reset_index(), cols=["method", "n", "coverage", "coverage_gap", "pinball_loss", "mean_bid"]),
            "protected_ctr_segment_blend": table_records(pseg[pseg["model"] == "blend_lr_cat"], cols=["segment", "wins", "clicks", "prevalence", "ap", "ece", "recall", "fn"]),
            "protected_profit_R1": table_records(profp[profp["revenue_per_click"] == 1.0], cols=["policy", "sim_win_rate", "net_surplus_per_1000", "roi"]),
            "protected_challenger_policy": table_records(pd.DataFrame([protected_challenger["segment_policy"], protected_challenger["global_single_threshold"]]).rename(index={0: "segment_policy", 1: "global_single_threshold"}).reset_index().rename(columns={"index": "variant"}), cols=["variant", "precision", "recall", "f1", "tp", "fp", "fn", "tn"]),
            "shopping_ablation_models": table_records(pd.read_csv(R / "shopping_ablation_models.csv"), cols=["model", "temporal_ap", "temporal_log_loss", "temporal_ece", "shopping_ap", "shopping_ece", "nonshopping_ap", "nonshopping_ece"]),
            "feature_group_ablation": table_records(pd.read_csv(R / "feature_group_ablation.csv"), cols=["group_dropped", "temporal_ap", "delta_ap_vs_combined", "temporal_log_loss", "delta_log_loss_vs_combined", "temporal_ece"]),
            "history_ctr_smoothing": table_records(pd.read_csv(R / "history_ctr_smoothing.csv"), cols=["smoothing", "pseudo_clicks", "pseudo_impressions", "temporal_ap", "temporal_log_loss", "temporal_ece"]),
            "validation_regimes": table_records(val_regimes, cols=["regime", "seed", "n", "ap", "log_loss", "ece", "brier"]),
            "pricing_support_bins_hier": table_records(support_bins[support_bins["method"] == "hierarchical_q80"], cols=["support_type", "support_bin", "n", "coverage", "coverage_gap", "pinball_loss"]),
            "pricing_slot_uncertainty_hier": table_records(slot_unc[slot_unc["method"] == "hierarchical_q80"], cols=["slot_train_support_bin", "n_slots", "n_rows", "pooled_coverage", "mean_per_slot_coverage", "sd_per_slot_coverage", "mean_binomial_se", "slots_within_0_05"]),
            "policy_replay_R1": table_records(policy_summary[policy_summary["revenue_per_click"] == 1.0], cols=["policy", "sim_win_rate", "net_surplus_per_1000", "net_surplus_per_1000_all_requests_if_scaled", "breakeven_revenue_per_click", "roi"]),
            "business_calibration_expected_clicks": table_records(business_cal, cols=["model", "expected_clicks", "observed_clicks", "expected_click_bias_per_1000_wins", "ece"]),
            "production_benchmark": table_records(prod_bench, cols=["model", "task", "n_rows", "median_latency_s", "throughput_rows_per_s", "peak_traced_memory_mb", "model_size_mb"]),
        },
        "figures": {name: figure_payload(name) for name in ["q1_overview.png", "ctr_calibration.png", "ctr_feature_importance.png", "profit_economics.png"]},
    }
    summary["embedded"] = embedded
    (R / "assignment_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", R / "assignment_summary.json")
    print(json.dumps({
        "q2_calibrated": summary["q2_ctr"]["dev_temporal_calibrated_blend"],
        "q2_policy": summary["q2_ctr"]["dev_segment_policy_temporal"]["overall"],
        "q3_lift": summary["q3_user_history"]["no_shopping_ablation_lift"],
        "q4_dev_challenger": summary["q4_win_price"]["dev_temporal_challenger"]["metrics"],
        "composite": summary["q2_ctr"]["dev_penalized_composite"],
        "gates": summary["hard_gates_dev"],
    }, indent=2))


if __name__ == "__main__":
    main()
