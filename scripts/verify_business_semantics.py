"""Reusable business-semantics gate: units, known-answer oracles, bounds and reconciliation.

Run: .venv/bin/python scripts/verify_business_semantics.py
Writes results/business_semantics_check.json. Fails loudly on any violation.
Never loads or scores protected rows.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
R = ROOT / "results"

from arpeely import price  # noqa: E402


def main() -> None:
    checks = {}

    # 1. Known-answer dimensional oracles on replay_profit.
    # One row, guaranteed win, $2 CPM bid, zero click probability, R=$1: cost $2, net -$2 per 1,000.
    one = price.replay_profit(pd.DataFrame({"feedback_bid": [1.0]}), [0.0], [2.0], 1.0)
    assert abs(one["spend_per_1000"] - 2.0) < 1e-12
    assert abs(one["net_surplus_per_1000"] + 2.0) < 1e-12
    assert abs(one["gross_revenue_per_1000"]) < 1e-12
    # One representative row scaled to 1,000 requests, guaranteed win, $2 CPM, p_click=1, R=$1:
    # 1,000 clicks => $1,000 gross; 1,000 impressions at $2 CPM => $2 cost; net $998.
    one_click = price.replay_profit(pd.DataFrame({"feedback_bid": [1.0]}), [1.0], [2.0], 1.0)
    assert abs(one_click["gross_revenue_per_1000"] - 1000.0) < 1e-12
    assert abs(one_click["spend_per_1000"] - 2.0) < 1e-12
    assert abs(one_click["net_surplus_per_1000"] - 998.0) < 1e-12
    checks["known_answer_oracles"] = True

    # 2. Saved dev replay invariants (per 1,000 rows).
    dev = pd.read_csv(R / "profit_simulation.csv")
    assert len(dev) >= 6
    net = (dev["gross_revenue_per_1000"] - dev["spend_per_1000"] - dev["net_surplus_per_1000"]).abs().max()
    assert net < 1e-6
    assert (dev["spend_per_1000"] >= 0).all()
    assert (dev["net_surplus_per_1000"] >= -dev["spend_per_1000"] - 1e-9).all()
    assert (dev["expected_clicks_per_1000"] <= 1000.0 * dev["sim_win_rate"] + 1e-9).all()
    assert (dev["net_surplus_per_1000"] < 1000.0).all(), "implausible unit scale"
    checks["dev_identities_and_bounds"] = True

    # ROI identity where spend > 0.
    nz = dev[dev["spend_per_1000"] > 0]
    roi_err = (nz["roi"] - nz["gross_revenue_per_1000"] / nz["spend_per_1000"]).abs().max()
    assert roi_err < 1e-6
    checks["dev_roi_identity"] = True

    # 3. Protected correction: original pinned, corrected deterministic from original aggregates.
    meta = json.loads((R / "protected_profit_correction.json").read_text())
    orig = R / meta["source_artifact"]
    orig_sha = hashlib.sha256(orig.read_bytes()).hexdigest()
    assert orig_sha == meta["source_sha256"]
    manifest = json.loads((R / "protected_artifact_hashes.json").read_text())
    if meta["source_artifact"] in manifest:
        assert manifest[meta["source_artifact"]] == orig_sha
    raw = pd.read_csv(orig)
    corr = pd.read_csv(R / "protected_profit_simulation_corrected.csv")
    assert len(raw) == len(corr) == 15
    assert (raw["policy"].to_numpy() == corr["policy"].to_numpy()).all()
    assert (raw["revenue_per_click"].to_numpy() == corr["revenue_per_click"].to_numpy()).all()
    assert (raw["sim_win_rate"] - corr["sim_win_rate"]).abs().max() < 1e-15
    assert (raw["net_surplus_per_1000"] / 1000.0 - corr["net_surplus_per_1000"]).abs().max() < 1e-6
    assert (corr["net_surplus_per_1000"] >= -corr["spend_per_1000"] - 1e-9).all()
    assert (corr["net_surplus_per_1000"] < 1000.0).all()
    raw1 = raw[raw["revenue_per_click"] == 1.0].reset_index(drop=True)
    corr1 = corr[corr["revenue_per_click"] == 1.0].reset_index(drop=True)
    checks["protected_original_pinned_correction_valid"] = True

    # 4. Break-even sanity: positive budgets/clicks and headline summary matches corrected artifact.
    pol = pd.read_csv(R / "policy_replay_summary.csv")
    p1 = pol[pol["revenue_per_click"] == 1.0]
    assert len(p1) == 6
    assert (p1["breakeven_revenue_per_click"] > 0).all()
    assert (p1["breakeven_revenue_per_click"] < 1.0).all(), "click value scenario sensitivity check"
    assert (p1["net_surplus_per_1000_all_requests_if_scaled"] <= p1["net_surplus_per_1000"] + 1e-9).all()
    summary = json.loads((R / "assignment_summary.json").read_text())
    summary_prot = summary["profit_replay"]["protected_R1_corrected"]
    by_policy = {r["policy"]: r for r in corr1.to_dict(orient="records")}
    for row in summary_prot:
        assert abs(row["net_surplus_per_1000"] - by_policy[row["policy"]]["net_surplus_per_1000"]) < 1e-5
    assert max(r["net_surplus_per_1000"] for r in summary_prot) < 100.0
    checks["break_even_and_summary_reconciliation"] = True

    # 5. Required audit artifact scopes.
    for f in ["shopping_feature_audit.json", "validation_regime_summary.json",
              "pricing_uncertainty_monotonicity.json", "policy_replay_diagnostics.json"]:
        d = json.loads((R / f).read_text())
        assert d["scope"].startswith("development_only")
        assert d["protected_rows_used"] is False
    checks["development_audit_scope"] = True

    out = {"status": "pass", "checks": checks, "protected_rows_loaded": False}
    (R / "business_semantics_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
