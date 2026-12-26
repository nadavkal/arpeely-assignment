"""Assertion-based checks for feature engineering, splits, leakage and preprocessing."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arpeely import ctr, data, pipeline  # noqa: E402

RAW = data.load_raw(data.RAW_PATH)
DF = data.add_features(RAW)
SPLIT, META = data.make_splits(DF, seed=data.SEED)


def test_schema_rows_counts_duplicates_and_sentinels():
    assert RAW.shape == (249232, 27)
    assert RAW["user_id"].is_unique
    assert RAW["time"].is_monotonic_increasing
    assert (RAW["domain"].isna().sum() == 10)
    assert RAW["domain"].fillna("MISSING").nunique() == 8636
    assert META["split_counts"] == {"dev_train": 137379, "protected_test": 52976,
                                    "dev_temporal": 29439, "dev_val": 29438}
    assert sum(META["split_counts"].values()) == len(RAW)
    assert ((SPLIT["viewability_clean"].isna()) == (SPLIT["viewability"] == -1)).all()
    assert ((SPLIT["session_depth_clean"].isna()) == (SPLIT["session_depth"] == -1)).all()


def test_splits_deterministic_and_domain_disjoint():
    b, meta_b = data.make_splits(DF, seed=data.SEED)
    assert (SPLIT["split"].to_numpy() == b["split"].to_numpy()).all()
    assert META["n_domains_total"] == 8636
    assert META["n_domains_protected"] == 1727
    prot = set(SPLIT.loc[SPLIT["split"] == "protected_test", "domain"])
    dev = set(SPLIT.loc[SPLIT["split"] != "protected_test", "domain"])
    assert prot.isdisjoint(dev)
    assert (SPLIT.loc[SPLIT["split"] == "dev_train", "time"].max()
            <= SPLIT.loc[SPLIT["split"] == "dev_val", "time"].min())
    assert (SPLIT.loc[SPLIT["split"] == "dev_val", "time"].max()
            <= SPLIT.loc[SPLIT["split"] == "dev_temporal", "time"].min())
    sd = json.loads((ROOT / "results" / "split_domains.json").read_text())
    assert sd["n_domains_protected"] == 1727 and sd["n_domains_dev"] == 6909
    assert set(sd["protected_domains"]).isdisjoint(set(sd["dev_domains"]))


def test_protected_file_and_hashes_match_metadata():
    sm = json.loads((ROOT / "results" / "split_meta.json").read_text())
    di = json.loads((ROOT / "results" / "data_integrity.json").read_text())
    assert di["raw_sha256"] == "7a435eaebbc957385e0bc2b9f0198f7215cfb3c837098bb313b5ea05e408c43c"
    assert di["target_aggregates_scope"].startswith("dev_only")
    assert not any(k.startswith("raw_wins") or k.startswith("raw_clicks") for k in di)
    p = ROOT / sm["protected_test_path"]
    assert p.exists() and data.sha256_file(p) == sm["protected_test_sha256"]


def test_leakage_fields_excluded_everywhere():
    forbidden = set(data.LEAK_OR_ID_COLS) | {"country", "screen_orientation"}
    for name in ["user_numeric_only", "context_only", "combined", "combined_plus_raw_ua",
                 "minus_shopping", "minus_all_interests"]:
        cfg = ctr.feature_config(name)
        assert forbidden.isdisjoint(set(cfg["num"]) | set(cfg["cat"])), name
    assert "cat_shopping" not in ctr.feature_config("minus_shopping")["num"]
    assert "cat_shopping" in ctr.feature_config("combined")["num"]
    pnum, pcat = data.price_feature_cols if hasattr(data, "price_feature_cols") else (None, None)
    from arpeely import price
    pnum, pcat = price.price_feature_cols()
    assert forbidden.isdisjoint(set(pnum) | set(pcat))


def test_feature_formulas_and_derivations():
    d = SPLIT
    assert np.allclose(d["hist_ctr_smooth"], (d["hist_clicks"] + 2) / (d["hist_impressions"] + 20))
    assert np.allclose(d["hist_ctr_raw"], d["hist_clicks"] / d["hist_impressions"].clip(lower=1))
    assert np.allclose(d["hist_impressions_log"], np.log1p(d["hist_impressions"]))
    assert np.allclose(d["activity_per_day"], d["hist_impressions"] / 30.0)
    assert ((d["cookie_age_zero"] == 1) == (d["cookie_age_seconds"] == 0)).all()
    expected_contra = ((d["cookie_age_zero"] == 1) & (d["hist_impressions"] > 0)).astype(int)
    assert (d["cookie_history_contradiction"] == expected_contra).all()
    assert np.allclose(d["hour_sin"], np.sin(2 * np.pi * (d["time"].dt.hour + d["time"].dt.minute / 60) / 24))
    assert d["cat_shopping"].isin([0, 1]).all()
    assert d["browser_family"].nonna() if hasattr(d["browser_family"], "nonna") else d["browser_family"].notna().all()
    assert d["os_family"].notna().all()
    # Postal codes normalized: no trailing .0 strings.
    pc = d["postal_code"].astype(str)
    assert not pc.str.match(r"^[0-9]+\.0$").any()
    assert "MISSING" in set(pc)


def test_label_eligibility_and_threshold_rows():
    dev = SPLIT[SPLIT["split"] != "protected_test"]
    assert dev.loc[dev["bidded"] == 0, "conversion"].isna().all()
    assert (dev.loc[(dev["bidded"] == 1) & (dev["won_bid"] == 0), "conversion"] == 0).all()
    from arpeely import price
    fp = price.fp_threshold_rows(dev)
    assert (fp["split"] != "protected_test").all()
    assert (fp["auction_type"] == "FIRST_PRICE").all() and (fp["bidded"] == 1).all()
    assert fp["feedback_bid"].notna().all()
    assert len(fp) == 91356


def test_feature_catalog_complete_metadata():
    payload = json.loads((ROOT / "results" / "feature_catalog.json").read_text())
    assert {"catalog_id", "version", "scope", "producer", "timestamp", "features"} <= set(payload)
    cat = payload["features"]
    need = {"feature", "family", "grain", "computation", "aggregation_window", "as_of_rule",
            "lineage", "hypothesis", "cost", "availability", "type", "notes"}
    assert all(need <= set(r) for r in cat)
    feats = {r["feature"] for r in cat}
    for c in data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS + data.CAT_CONTEXT + data.CAT_RAW_OPTIONAL:
        assert c in feats, c
    for c in ["bidded", "bid", "won_bid", "feedback_bid", "conversion", "top_categories", "split", "country"]:
        assert c in feats, c


def _toy_frame(n=120, seed=42):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(index=np.arange(n))
    for c in data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS:
        frame[c] = rng.normal(size=n)
    for c in data.CAT_CONTEXT:
        frame[c] = rng.choice(["a", "b", "MISSING"], size=n)
    frame.loc[0, "domain"] = "UNSEEN_AT_PREDICT"
    y = rng.integers(0, 2, size=n)
    return frame, y


def test_pipeline_unseen_categories_missing_and_align():
    frame, y = _toy_frame()
    tr, te = frame.iloc[:90].copy(), frame.iloc[90:].copy()
    te.iloc[0, te.columns.get_loc("domain")] = "NEW_CATEGORY"
    te.iloc[1, te.columns.get_loc("viewability_clean")] = np.nan
    pipe = pipeline.build_pipeline(alpha=1.0)
    pipe.fit(tr, y[:90])
    p = pipe.predict_proba(te)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert pipe.named_steps["pre"].named_transformers_["cat"].handle_unknown == "infrequent_if_exist"
    # Serving alignment: drop a column, pass unseen category vocab, ensure safe output + flags.
    broken = te.drop(columns=["city"]).copy()
    vocab = {"domain": set(tr["domain"])}
    aligned, rep = pipeline.align_serving_frame(broken, vocab=vocab)
    assert "city" in rep["missing_columns"]
    assert "NEW_CATEGORY" in rep["unseen_categories"]["domain"]
    p2 = pipe.predict_proba(aligned)[:, 1]
    assert np.isfinite(p2).all()


def test_vw_adapter_label_weight_and_config():
    from arpeely.vw_adapter import VWCTRAdapter, VWConfig
    cfg = VWConfig(namespace_features={"u": data.NUM_USER}, numeric_features=data.NUM_USER,
                   categorical_features=[], interactions=[], passes=1, ftrl=True)
    adapter = VWCTRAdapter(cfg)
    prep = adapter._prepare(SPLIT.head(1))
    line = adapter._line(prep.iloc[0], label=1, weight=2.5)
    assert line.startswith("1 2.5 ")
    line0 = adapter._line(prep.iloc[0], label=0, weight=1.0)
    assert line0.startswith("-1 1 ")
    assert set(data.LEAK_OR_ID_COLS).isdisjoint(set(cfg.numeric_features + cfg.categorical_features))


def test_price_quantiles_lightgbm_state_and_profit():
    from arpeely import price
    tr = pd.DataFrame({
        "domain": ["d1"] * 30 + ["d2"] * 5, "url": ["u1"] * 30 + ["u2"] * 5,
        "ad_slot": ["s1"] * 30 + ["s2"] * 5, "feedback_bid": np.linspace(1, 10, 35),
    })
    emp = {"global": {"global": float(tr["feedback_bid"].quantile(0.8)), "lookup": {}},
           "domain": price.fit_group_quantiles(tr, ["domain"], 0.8, 20),
           "url_slot": price.fit_group_quantiles(tr, ["url", "ad_slot"], 0.8, 20),
           "url": price.fit_group_quantiles(tr, ["url"], 0.8, 20)}
    ev = pd.DataFrame({"domain": ["d1", "d2"], "url": ["u1", "u2"], "ad_slot": ["s1", "s2"]})
    bid = price.hierarchical_predict(ev, emp, 0.8)
    assert bid[0] == emp["domain"]["lookup"]["d1"] and bid[1] == emp["global"]["global"]
    m = price.quantile_metrics(np.array([1.0, 2.0]), np.array([2.0, 2.0]), 0.8)
    assert m["coverage"] == 1.0
    prof = price.replay_profit(pd.DataFrame({"feedback_bid": [1.0, 3.0]}), np.array([0.1, 0.1]), np.array([2.0, 2.0]), 1.0)
    assert abs(prof["net_surplus_per_1000"] - 49.0) < 1e-9
    # Dimensional and theoretical bounds: one guaranteed win at a $2 CPM bid costs $2 per 1,000 requests.
    one = price.replay_profit(pd.DataFrame({"feedback_bid": [1.0]}), np.array([0.0]), np.array([2.0]), 1.0)
    assert abs(one["spend_per_1000"] - 2.0) < 1e-9
    assert abs(one["net_surplus_per_1000"] + 2.0) < 1e-9
    assert abs(one["gross_revenue_per_1000"]) < 1e-9
    prof2 = price.replay_profit(pd.DataFrame({"feedback_bid": [1.0, 3.0]}), np.array([0.1, 0.1]), np.array([2.0, 2.0]), 2.0)
    assert abs(prof2["gross_revenue_per_1000"] - 100.0) < 1e-9
    assert abs(prof2["spend_per_1000"] - 1.0) < 1e-9
    assert abs(prof2["net_surplus_per_1000"] - (prof2["gross_revenue_per_1000"] - prof2["spend_per_1000"])) < 1e-9
    assert 0.0 <= prof2["sim_win_rate"] <= 1.0
    assert prof2["expected_clicks_per_1000"] <= 1000.0 * prof2["sim_win_rate"]
    assert prof2["roi"] == pytest.approx(prof2["gross_revenue_per_1000"] / prof2["spend_per_1000"])
    assert prof2["net_surplus_per_1000"] >= -prof2["spend_per_1000"]
    # LightGBM bundle carries its own category state and can predict unseen categories.
    from arpeely import data as d
    fp = price.fp_threshold_rows(SPLIT[SPLIT["split"] == "dev_train"].head(4000))
    num, cat = price.price_feature_cols()
    bundle = price.lightgbm_quantile_model(fp, 0.8, num, cat, n_estimators=5)
    assert "state" in bundle and bundle["state"]["categories"]
    ev2 = fp.head(20).copy()
    ev2.loc[ev2.index[0], "domain"] = "UNSEEN_DOMAIN_XYZ"
    pred = price.predict_lightgbm_quantile(bundle, ev2)
    assert np.isfinite(pred).all()


def test_challenger_outputs_development_gates():
    c = json.loads((ROOT / "results" / "challenger_metrics.json").read_text())
    assert c["scope"] == "development_only" and c["protected_rows_used"] is False
    assert all(c["hard_gates_dev_temporal"].values())
    cal = c["ctr"]["calibrated_blend_temporal"]
    assert cal["temporal_ap"] >= 0.70 and cal["temporal_ece"] <= 0.01
    assert cal["temporal_ece_shopping"] <= 0.02
    assert c["ctr"]["segment_policy_temporal"]["nonshopping"]["recall"] > 0
    assert abs(c["q4_price"]["selected"]["temporal"]["coverage"] - 0.80) <= 0.01
    assert c["q3_no_shopping_ablation"]["paired_bootstrap_minus_shopping_minus_context_only_temporal_ap"]["ci_lo"] > 0
    src = (ROOT / "scripts" / "run_challenger_experiments.py").read_text()
    assert 'split"] != "protected_test"' in src
    assert "evaluate_protected.py" not in src

def test_protected_artifacts_untouched_by_challenger():
    import hashlib
    manifest = json.loads((ROOT / "results" / "protected_artifact_hashes.json").read_text())
    for name, expected in manifest.items():
        actual = hashlib.sha256((ROOT / "results" / name).read_bytes()).hexdigest()
        assert actual == expected, name

def test_assignment_summary_reconciles_single_source():
    s = json.loads((ROOT / "results" / "assignment_summary.json").read_text())
    c = json.loads((ROOT / "results" / "challenger_metrics.json").read_text())
    assert s["q2_ctr"]["dev_penalized_composite"] == c["penalized_composite_dev_temporal"]
    assert s["q2_ctr"]["dev_temporal_calibrated_blend"] == c["ctr"]["calibrated_blend_temporal"]
    assert s["q3_user_history"]["no_shopping_ablation_lift"] == c["q3_no_shopping_ablation"][
        "paired_bootstrap_minus_shopping_minus_context_only_temporal_ap"]
    assert s["q1_dataset"]["raw_rows"] == 249232 and s["q1_dataset"]["unique_domains_after_sentinel"] == 8636
    pc = pd.read_csv(ROOT / "results" / "protected_ctr_metrics.csv").set_index("model")
    assert abs(s["q2_ctr"]["protected_saved"]["blend_ap"] - float(pc.loc["blend_lr_cat", "ap"])) < 1e-12
    pp = pd.read_csv(ROOT / "results" / "protected_price_metrics.csv").set_index("method")
    assert abs(s["q4_win_price"]["protected_saved"]["hierarchical_q80"]["coverage"]
               - float(pp.loc["hierarchical_q80", "coverage"])) < 1e-12

def test_embedded_summary_reconciles_to_sources_and_figures():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_summary_reconciliation import check
    out = check()
    assert out["tables"] == 23 and out["figures"] == 4


def test_notebook_embeds_summary_and_standalone_guard():
    import ast
    import nbformat
    nb = nbformat.read(ROOT / "Arpeely_Home_Assignment.ipynb", as_version=4)
    src = "\n".join(c.source for c in nb.cells)
    assert "EMBEDDED_SUMMARY" in src
    assert "if HAS_REPO:" in src
    assert "Live computation skipped" in src
    assert "/Users/" not in src
    outputs_text = "\n".join(str(o.get("text", "")) for c in nb.cells for o in c.get("outputs", []))
    assert "/Users/" not in outputs_text
    for fn in ["def split_domains_and_time", "def parse_user_history", "def make_lr_pipeline_live",
               "def fit_group_quantiles_live", "def hierarchical_predict_live",
               "def quantile_metrics_live", "def replay_profit_live"]:
        assert fn in src, fn
    static = next(c.source for c in nb.cells if "EMBEDDED_SUMMARY = json.loads(" in c.source)
    literal = static.split("EMBEDDED_SUMMARY = json.loads(", 1)[1].split(")\n", 1)[0]
    embedded = json.loads(ast.literal_eval(literal))
    on_disk = json.loads((ROOT / "results" / "assignment_summary.json").read_text())
    assert embedded == on_disk
    assert len(embedded["embedded"]["tables"]) == 23 and len(embedded["embedded"]["figures"]) == 4


def test_protected_challenger_revalidation_recorded():
    c = json.loads((ROOT / "results" / "protected_challenger_metrics.json").read_text())
    assert c["scope"] == "protected_test_post_hoc_revalidation"
    assert c["original_stage11_artifacts_untouched"] is True
    assert c["gates"]["nonshopping_recall_gt_0"] is True
    assert c["gates"]["q3_lift_positive"] is True
    assert c["ctr"]["calibrated_blend"]["ece"] >= 0


def test_domain_shift_diagnostics_and_unmet_protected_gates():
    d = json.loads((ROOT / "results" / "domain_shift_diagnostics.json").read_text())
    assert d["scope"] == "development_only_diagnostics"
    assert d["protected_rows_loaded"] is False
    assert all(v["ece_shopping"] > 0.02 for v in d["inner_domain_holdout"]["mean"].values())
    assert d["q4_domain_bootstrap"]["prob_dev_draw_at_or_below_protected"] > 0.01
    assert d["q4_domain_bootstrap"]["coverage_q025"] < 0.80 < d["q4_domain_bootstrap"]["coverage_q975"]
    assert all(v["prob_ece_le_0_02"] < 0.15 for v in d["ece_noise_floor"]["models"].values())
    p = json.loads((ROOT / "results" / "protected_challenger_metrics.json").read_text())
    assert p["gates"]["ece_shopping_le_0_02"] is False
    assert p["gates"]["q4_coverage_within_1pp"] is False

def test_remediation_audits_and_business_semantics():
    shop = json.loads((ROOT / "results" / "shopping_feature_audit.json").read_text())
    assert shop["scope"] == "development_only" and shop["protected_rows_used"] is False
    prov = shop["provenance_audit"]
    assert prov["shopping_vs_nonshopping_ctr_temporal"]["ratio"] > 20
    assert prov["hours_shopping_higher"] == prov["hours_total"] == 24
    assert prov["domains_mixed"] > 0 and prov["mixed_domain_segment_ctr"]["1"]["mean"] > 10 * prov["mixed_domain_segment_ctr"]["0"]["mean"]
    groups = pd.read_csv(ROOT / "results" / "feature_group_ablation.csv").set_index("group_dropped")
    assert groups.loc["shopping_with_interest_count_guard", "delta_ap_vs_combined"] < -0.2
    # Keeping interest_count lets LR reconstruct the dropped flag via a linear identity.
    assert groups.loc["shopping_flag_only_collinearity_check", "delta_ap_vs_combined"] > -0.05
    val = json.loads((ROOT / "results" / "validation_regime_summary.json").read_text())
    assert val["scope"] == "development_only" and "cold_start" in " ".join(val["regimes"])
    mono = pd.read_csv(ROOT / "results" / "pricing_quantile_monotonicity.csv")
    assert mono[mono["method"] == "hierarchical"]["violation_fraction_high_lt_low"].max() == 0
    assert mono[mono["method"] == "lightgbm"]["violation_fraction_high_lt_low"].max() > 0
    pol = pd.read_csv(ROOT / "results" / "policy_replay_summary.csv")
    r1 = pol[pol["revenue_per_click"] == 1.0]
    assert (r1["breakeven_revenue_per_click"] > 0).all() and (r1["breakeven_revenue_per_click"] < 1).all()
    diag = json.loads((ROOT / "results" / "policy_replay_diagnostics.json").read_text())
    assert 0 < diag["selection"]["replay_share_of_temporal_requests"] < 1
    assert diag["protected_rows_used"] is False
    bench = pd.read_csv(ROOT / "results" / "production_benchmark.csv")
    assert (bench["throughput_rows_per_s"] > 0).all() and (bench["median_latency_s"] > 0).all()
    corr = json.loads((ROOT / "results" / "protected_profit_correction.json").read_text())
    assert corr["protected_rows_loaded"] is False and corr["corrected_artifact"] == "protected_profit_simulation_corrected.csv"
    assert (ROOT / "docs" / "bonus_ecosystem.md").exists()
    assert (ROOT / "docs" / "mdlc_missed_error_review.md").exists()
    assert json.loads((ROOT / "results" / "business_semantics_check.json").read_text())["status"] == "pass"
    base = json.loads((ROOT / "results" / "verified_prebid_baseline.json").read_text())
    assert base["scope"] == "development_only_verified_prebid_baseline"
    assert base["protected_rows_used"] is False
    banned = {"viewability_clean", "viewability_missing", "session_depth_clean",
              "session_depth_missing", "cat_shopping", "hist_impressions"}
    assert not banned.intersection(base["num"] + base["cat"])
    assert base["metrics"]["temporal_ap"] < 0.30

    # Business-semantics gate accepts parameter overrides and fails loudly on stricter bounds.
    script = ROOT / "scripts" / "verify_business_semantics.py"
    tmp_out = ROOT / "results" / "_test_business_semantics_check.json"
    try:
        ok = subprocess.run([sys.executable, str(script), "--output", str(tmp_out)],
                            cwd=ROOT, capture_output=True, text=True)
        assert ok.returncode == 0, ok.stderr
        params = json.loads(tmp_out.read_text())["parameters"]
        assert params["max_breakeven"] == 1.0 and len(params["audit_files"]) == 4
        custom = subprocess.run([
            sys.executable, str(script), "--output", str(tmp_out),
            "--max-breakeven", "0.1", "--max-summary-net-per-1000", "50",
            "--audit-file", "shopping_feature_audit.json", "--results-dir", str(ROOT / "results"),
            "--summary-profit-key", "protected_R1_corrected"],
            cwd=ROOT, capture_output=True, text=True)
        assert custom.returncode == 0, custom.stderr
        custom_params = json.loads(tmp_out.read_text())["parameters"]
        assert custom_params["max_breakeven"] == 0.1
        assert custom_params["max_summary_net_per_1000"] == 50.0
        assert custom_params["audit_files"] == ["shopping_feature_audit.json"]
        assert custom_params["results_dir"] == "results"
        assert custom_params["summary_profit_key"] == "protected_R1_corrected"
        strict = subprocess.run([sys.executable, str(script), "--max-breakeven", "0.01",
                                 "--output", str(tmp_out)],
                                cwd=ROOT, capture_output=True, text=True)
        assert strict.returncode != 0
    finally:
        tmp_out.unlink(missing_ok=True)


def test_tracking_and_lr_lineage():
    from arpeely import tracking
    rec = tracking.log_run("arpeely-tests", "unit_test_smoke", {"a": 1}, {"m": 0.5})
    assert rec.get("run_id")
    frame, y = _toy_frame(n=200)
    # avoid separator issues; check lineage maps one-hot columns back to source names.
    frame["publisher_properties"] = "pub_a"
    pipe = ctr.make_lr_pipeline(list(data.NUM_USER[:3]), ["domain", "publisher_properties"], alpha=1.0)
    pipe.fit(frame, y)
    imp = ctr.lr_feature_importance(pipe, top_n=100)
    assert all(r["feature"] in {"domain", "publisher_properties", *data.NUM_USER[:3]} for r in imp), imp
    assert any(r["feature"] == "publisher_properties" for r in imp)
