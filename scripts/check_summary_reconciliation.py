"""Reconcile embedded notebook summary tables/figures to source result artifacts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = ROOT / "figures"


def _norm(records):
    out = []
    for row in records:
        clean = {}
        for k, v in row.items():
            if isinstance(v, float):
                if math.isnan(v):
                    clean[k] = None
                else:
                    clean[k] = round(v, 6)
            elif v is None:
                clean[k] = None
            elif isinstance(v, (int, bool)):
                clean[k] = v
            else:
                try:
                    f = float(v)
                    clean[k] = round(f, 6) if math.isfinite(f) else str(v)
                except (TypeError, ValueError):
                    clean[k] = str(v)
        out.append(clean)
    return out


def _records(frame, cols):
    return _norm(frame[cols].to_dict(orient="records"))


def check() -> dict:
    summary = json.loads((R / "assignment_summary.json").read_text())
    emb = summary["embedded"]
    tables = emb["tables"]
    expected = {}
    comp = pd.read_csv(R / "ctr_model_comparison.csv").set_index("model").reset_index()
    expected["ctr_model_comparison"] = _records(comp, ["model", "val_log_loss", "val_roc_auc", "val_ap",
        "temporal_roc_auc", "temporal_ap", "temporal_log_loss", "temporal_ece", "temporal_precision",
        "temporal_recall", "temporal_f1"])
    fs = pd.read_csv(R / "ctr_feature_set_best.csv")
    expected["ctr_feature_set_best"] = _records(fs, ["feature_set", "alpha", "val_log_loss", "val_roc_auc",
        "val_ap", "temporal_ap", "temporal_f1"])
    cal = pd.read_csv(R / "ctr_calibration_results.csv")
    expected["ctr_calibration_results"] = _records(cal, ["model", "raw_temporal_log_loss", "raw_temporal_ece",
        "isotonic_temporal_log_loss", "isotonic_temporal_ece", "raw_temporal_f1"])
    seg = pd.read_csv(R / "ctr_segment_results.csv").sort_values(["segment", "ap"], ascending=[True, False]).head(14)
    expected["ctr_segment_results"] = _records(seg, ["model_family", "model_type", "segment", "ap",
        "log_loss", "f1", "temporal_positives"])
    cw = pd.read_csv(R / "ctr_class_weight_results.csv")
    expected["ctr_class_weight_results"] = _records(cw, ["model_family", "positive_weight", "val_f1",
        "temporal_precision", "temporal_recall", "temporal_f1", "temporal_ap"])
    wp = pd.read_csv(R / "win_price_quantile_results.csv")
    wp_main = wp[(wp["q"] == 0.8) & (wp["split"] == "temporal")]
    expected["win_price_q80_temporal"] = _records(wp_main, ["method", "coverage", "coverage_gap",
        "pinball_loss", "mean_bid"])
    cold = pd.read_csv(R / "win_price_cold_start.csv")
    expected["win_price_cold_start"] = _records(cold, list(cold.columns))
    prof = pd.read_csv(R / "profit_simulation.csv")
    prof1 = prof[prof["revenue_per_click"] == 1.0].sort_values("net_surplus_per_1000", ascending=False).head(18)
    expected["profit_simulation_R1"] = _records(prof1, ["policy", "revenue_per_click", "sim_win_rate",
        "spend_per_1000", "gross_revenue_per_1000", "net_surplus_per_1000", "roi"])
    pc = pd.read_csv(R / "protected_ctr_metrics.csv")
    expected["protected_ctr_metrics"] = _records(pc, ["model", "n", "positives", "roc_auc", "ap",
        "log_loss", "ece", "precision", "recall", "f1"])
    pp = pd.read_csv(R / "protected_price_metrics.csv")
    expected["protected_price_metrics"] = _records(pp, ["method", "n", "coverage", "coverage_gap",
        "pinball_loss", "mean_bid"])
    pseg = pd.read_csv(R / "protected_ctr_segment_metrics.csv")
    expected["protected_ctr_segment_blend"] = _records(pseg[pseg["model"] == "blend_lr_cat"],
        ["segment", "wins", "clicks", "prevalence", "ap", "ece", "recall", "fn"])
    profp = pd.read_csv(R / "protected_profit_simulation.csv")
    expected["protected_profit_R1"] = _records(profp[profp["revenue_per_click"] == 1.0],
        ["policy", "sim_win_rate", "net_surplus_per_1000", "roi"])
    pch = json.loads((R / "protected_challenger_metrics.json").read_text())
    pol = pd.DataFrame([pch["segment_policy"], pch["global_single_threshold"]]).rename(
        index={0: "segment_policy", 1: "global_single_threshold"}).reset_index().rename(columns={"index": "variant"})
    expected["protected_challenger_policy"] = _records(pol, ["variant", "precision", "recall", "f1", "tp", "fp", "fn", "tn"])

    funnel_rows = {r["metric"]: r["value"] for r in tables["dev_funnel"]}
    for key, val in summary["q1_dataset"]["dev_funnel"].items():
        if isinstance(val, dict):
            assert funnel_rows[key] == str(val)
        else:
            assert funnel_rows[key] == round(val, 6) if isinstance(val, float) else funnel_rows[key] == val
    expected["dev_funnel"] = _norm(pd.DataFrame(tables["dev_funnel"]).to_dict(orient="records"))

    for name, exp in expected.items():
        assert name in tables, f"missing embedded table {name}"
        got_df = pd.DataFrame(tables[name])
        exp_df = pd.DataFrame(exp)
        for col in exp_df.columns:
            assert col in got_df.columns, f"missing column {name}.{col}"
        got = _norm(got_df[list(exp_df.columns)].to_dict(orient="records"))
        assert got == exp, f"table mismatch: {name}"

    # Cross-check key summary metrics against source CSV values.
    assert abs(summary["q2_ctr"]["protected_saved"]["blend_ap"]
               - float(pc.set_index("model").loc["blend_lr_cat", "ap"])) < 1e-12
    assert abs(summary["q4_win_price"]["protected_saved"]["hierarchical_q80"]["coverage"]
               - float(pp.set_index("method").loc["hierarchical_q80", "coverage"])) < 1e-12

    figures = emb["figures"]
    assert set(figures) == {"q1_overview.png", "ctr_calibration.png", "ctr_feature_importance.png"}
    for name, fig in figures.items():
        raw = (FIG / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == fig["sha256"], f"figure hash mismatch: {name}"
        assert fig["png_base64"] == __import__("base64").b64encode(raw).decode("ascii"), name
    return {"tables": len(expected), "figures": len(figures)}


if __name__ == "__main__":
    out = check()
    print(f"reconciled {out['tables']} embedded tables and {out['figures']} figures to results/assignment_summary.json")
