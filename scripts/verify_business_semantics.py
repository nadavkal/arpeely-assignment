"""Reusable business-semantics gate: units, known-answer oracles, bounds and reconciliation.

Run: .venv/bin/python scripts/verify_business_semantics.py
Optional flags override artifact root, output path, revenues/breakeven threshold and audit list.
Writes results/business_semantics_check.json. Fails loudly on any violation.
Never loads or scores protected rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arpeely import price  # noqa: E402

DEFAULT_AUDIT_FILES = [
    "shopping_feature_audit.json",
    "validation_regime_summary.json",
    "pricing_uncertainty_monotonicity.json",
    "policy_replay_diagnostics.json",
]


def main(results_dir: Path = ROOT / "results",
         output: Path | None = None,
         revenue_scenario: float = 1.0,
         max_breakeven: float = 1.0,
         max_summary_net_per_1000: float | None = None,
         audit_files: list[str] | None = None,
         summary_profit_key: str | None = None) -> dict:
    R = Path(results_dir)
    output = Path(output) if output else R / "business_semantics_check.json"
    audit_files = DEFAULT_AUDIT_FILES if audit_files is None else audit_files
    eps = 1e-6
    checks = {}

    # 1. Known-answer dimensional oracles on replay_profit.
    # One representative row scaled to 1,000 requests, guaranteed win, $2 CPM bid.
    one = price.replay_profit(pd.DataFrame({"feedback_bid": [1.0]}), [0.0], [2.0], 1.0)
    assert abs(one["spend_per_1000"] - 2.0) < 1e-12
    assert abs(one["net_surplus_per_1000"] + 2.0) < 1e-12
    assert abs(one["gross_revenue_per_1000"]) < 1e-12
    one_click = price.replay_profit(pd.DataFrame({"feedback_bid": [1.0]}), [1.0], [2.0], 1.0)
    assert abs(one_click["gross_revenue_per_1000"] - 1000.0) < 1e-12
    assert abs(one_click["spend_per_1000"] - 2.0) < 1e-12
    assert abs(one_click["net_surplus_per_1000"] - 998.0) < 1e-12
    checks["known_answer_oracles"] = True

    # 2. Saved dev replay invariants derived from formulas (per 1,000 rows).
    dev = pd.read_csv(R / "profit_simulation.csv")
    assert len(dev) > 0
    net = (dev["gross_revenue_per_1000"] - dev["spend_per_1000"] - dev["net_surplus_per_1000"]).abs().max()
    assert net < eps
    assert (dev["spend_per_1000"] >= 0).all()
    assert (dev["net_surplus_per_1000"] >= -dev["spend_per_1000"] - 1e-9).all()
    assert (dev["expected_clicks_per_1000"] >= 0).all()
    assert (dev["expected_clicks_per_1000"] <= 1000.0 * dev["sim_win_rate"] + 1e-9).all()
    gross_identity = (dev["gross_revenue_per_1000"]
                      - dev["expected_clicks_per_1000"] * dev["revenue_per_click"]).abs().max()
    assert gross_identity < eps
    # Gross <= 1000 * win rate * R <= 1000 * R; net <= gross.
    bound = 1000.0 * dev["revenue_per_click"]
    assert (dev["gross_revenue_per_1000"] <= bound + 1e-9).all(), "implausible unit scale"
    assert (dev["net_surplus_per_1000"] <= dev["gross_revenue_per_1000"] + 1e-9).all()
    checks["dev_identities_and_bounds"] = True

    nz = dev[dev["spend_per_1000"] > 0]
    roi_err = (nz["roi"] - nz["gross_revenue_per_1000"] / nz["spend_per_1000"]).abs().max()
    assert roi_err < eps
    checks["dev_roi_identity"] = True

    # 3. Protected correction: original pinned, corrected deterministic from original aggregates.
    meta = json.loads((R / "protected_profit_correction.json").read_text())
    orig = R / meta["source_artifact"]
    orig_sha = hashlib.sha256(orig.read_bytes()).hexdigest()
    assert orig_sha == meta["source_sha256"]
    manifest = json.loads((R / "protected_artifact_hashes.json").read_text())
    assert meta["source_artifact"] in manifest, "source artifact missing from hash manifest"
    assert manifest[meta["source_artifact"]] == orig_sha
    raw = pd.read_csv(orig)
    corr = pd.read_csv(R / meta["corrected_artifact"])
    assert len(raw) == len(corr) > 0
    assert (raw["policy"].to_numpy() == corr["policy"].to_numpy()).all()
    assert (raw["revenue_per_click"].to_numpy() == corr["revenue_per_click"].to_numpy()).all()
    assert (raw["sim_win_rate"] - corr["sim_win_rate"]).abs().max() < 1e-15
    assert (raw["spend_per_1000"] / 1000.0 - corr["spend_per_1000"]).abs().max() < eps
    assert (raw["gross_revenue_per_1000"] / 1000.0 - corr["gross_revenue_per_1000"]).abs().max() < eps
    assert (corr["gross_revenue_per_1000"] - corr["spend_per_1000"] - corr["net_surplus_per_1000"]).abs().max() < eps
    assert (corr["net_surplus_per_1000"] >= -corr["spend_per_1000"] - 1e-9).all()
    assert (corr["net_surplus_per_1000"]
            <= 1000.0 * corr["revenue_per_click"] + 1e-9).all()
    corr_scenario = corr[corr["revenue_per_click"] == revenue_scenario].reset_index(drop=True)
    assert len(corr_scenario) > 0
    checks["protected_original_pinned_correction_valid"] = True

    # 4. Break-even sanity: positive budgets/clicks and headline summary matches corrected artifact.
    pol = pd.read_csv(R / "policy_replay_summary.csv")
    p_scenario = pol[pol["revenue_per_click"] == revenue_scenario]
    assert len(p_scenario) > 0
    assert (p_scenario["breakeven_revenue_per_click"] > 0).all()
    assert (p_scenario["breakeven_revenue_per_click"] < max_breakeven).all(), \
        "click value scenario sensitivity check"
    assert (p_scenario["net_surplus_per_1000_all_requests_if_scaled"]
            <= p_scenario["net_surplus_per_1000"] + 1e-9).all()
    summary = json.loads((R / "assignment_summary.json").read_text())
    profit_replay = summary.get("profit_replay", {})
    if summary_profit_key is None:
        candidate = f"protected_R{revenue_scenario:g}_corrected"
        summary_profit_key = candidate if candidate in profit_replay else None
        if revenue_scenario == 1.0:
            assert summary_profit_key is not None, "missing protected_R1_corrected summary block"
    if summary_profit_key is not None:
        assert summary_profit_key in profit_replay, f"unknown summary profit key {summary_profit_key}"
        summary_prot = profit_replay[summary_profit_key]
        by_policy = {r["policy"]: r for r in corr_scenario.to_dict(orient="records")}
        for row in summary_prot:
            assert abs(row["net_surplus_per_1000"] - by_policy[row["policy"]]["net_surplus_per_1000"]) < 1e-5
        max_net = max(r["net_surplus_per_1000"] for r in summary_prot)
        assert max_net <= 1000.0 * revenue_scenario + 1e-9
        if max_summary_net_per_1000 is not None:
            assert max_net <= max_summary_net_per_1000
    checks["break_even_and_summary_reconciliation"] = True

    # 5. Required audit artifact scopes (configurable list).
    for f in audit_files:
        d = json.loads((R / f).read_text())
        assert d["scope"].startswith("development_only")
        assert d["protected_rows_used"] is False
    checks["development_audit_scope"] = True

    try:
        shown_results_dir = str(R.resolve().relative_to(ROOT))
    except ValueError:
        shown_results_dir = R.name
    out = {
        "status": "pass",
        "checks": checks,
        "protected_rows_loaded": False,
        "parameters": {
            "results_dir": shown_results_dir,
            "revenue_scenario": revenue_scenario,
            "max_breakeven": max_breakeven,
            "max_summary_net_per_1000": max_summary_net_per_1000,
            "audit_files": audit_files,
            "summary_profit_key": summary_profit_key,
        },
    }
    output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--revenue-scenario", type=float, default=1.0)
    p.add_argument("--max-breakeven", type=float, default=1.0)
    p.add_argument("--max-summary-net-per-1000", type=float, default=None)
    p.add_argument("--audit-file", action="append", dest="audit_files", default=None,
                   help="Audit JSON filename inside results dir; repeat to override default list.")
    p.add_argument("--summary-profit-key", default=None,
                   help="Summary profit_replay block to reconcile; default auto-matches revenue scenario.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(results_dir=args.results_dir, output=args.output,
         revenue_scenario=args.revenue_scenario, max_breakeven=args.max_breakeven,
         max_summary_net_per_1000=args.max_summary_net_per_1000,
         audit_files=args.audit_files, summary_profit_key=args.summary_profit_key)
