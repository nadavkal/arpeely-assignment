"""Deterministically correct the preserved development profit replay aggregates.

The original ``replay_profit`` multiplied per-row gross and spend by 1000 before
per-1,000 scaling. This script reads the preserved unscaled development aggregate
(``results/legacy/profit_simulation_original_units.csv``) and rescales spend and
gross by 1/1000, recomputing net surplus as gross - spend. Predictions, policies,
win rates, expected clicks and ROI ratios are unchanged; no models are refit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SRC = R / "legacy" / "profit_simulation_original_units.csv"
OUT = R / "profit_simulation.csv"


def main() -> None:
    raw = pd.read_csv(SRC)
    corrected = raw.copy()
    corrected["spend_per_1000"] = raw["spend_per_1000"] / 1000.0
    corrected["gross_revenue_per_1000"] = raw["gross_revenue_per_1000"] / 1000.0
    corrected["net_surplus_per_1000"] = corrected["gross_revenue_per_1000"] - corrected["spend_per_1000"]
    corrected.to_csv(OUT, index=False)
    meta = {
        "scope": "development_only",
        "source_artifact": "results/legacy/profit_simulation_original_units.csv",
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "corrected_artifact": "results/profit_simulation.csv",
        "corrected_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "error": "replay_profit multiplied per-row gross and cost by 1000 before per-1,000 scaling",
        "fix": "gross = won*p_click*R USD; cost = won*bid/1000 USD; aggregate /n*1000",
        "scaling": "spend_per_1000 and gross_revenue_per_1000 divided by 1000; net recomputed",
        "unchanged": ["predictions", "policies", "sim_win_rate", "expected_clicks_per_1000", "roi", "n"],
        "protected_rows_loaded": False,
    }
    (R / "profit_correction.json").write_text(json.dumps(meta, indent=2))
    print(corrected[corrected["revenue_per_click"] == 1.0][
        ["policy", "sim_win_rate", "spend_per_1000", "gross_revenue_per_1000", "net_surplus_per_1000", "roi"]
    ].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
