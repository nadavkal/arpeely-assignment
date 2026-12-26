"""Correct the deterministic 1000x unit error in frozen Stage 11 protected profit aggregates.

The original protected artifact stays untouched and hash-pinned. It stored per-1000-request
USD figures with both revenue and spend multiplied by 1000. Because those aggregates are
deterministic functions of unchanged predictions/policies, the corrected values are exact
scalings of the original columns; no protected rows are loaded or re-scored.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
SRC = R / "protected_profit_simulation.csv"
OUT = R / "protected_profit_simulation_corrected.csv"
META = R / "protected_profit_correction.json"


def main() -> None:
    original = pd.read_csv(SRC)
    corrected = original.copy()
    # Old output multiplied per-row USD gross and cost by 1000 before summing and scaling to 1,000 requests.
    for col in ["spend_per_1000", "gross_revenue_per_1000"]:
        corrected[col] = original[col] / 1000.0
    corrected["net_surplus_per_1000"] = (
        corrected["gross_revenue_per_1000"] - corrected["spend_per_1000"]
    )
    # Invariants: policy/win counts, expected clicks and ROI are dimensionally invariant.
    assert (corrected["n"] == original["n"]).all()
    assert (corrected["policy"] == original["policy"]).all()
    assert np.allclose(corrected["sim_win_rate"], original["sim_win_rate"])
    assert np.allclose(corrected["expected_clicks_per_1000"], original["expected_clicks_per_1000"])
    assert np.allclose(corrected["roi"], original["roi"])
    assert np.allclose(original["gross_revenue_per_1000"] - original["spend_per_1000"],
                       original["net_surplus_per_1000"], atol=1e-6)
    assert np.allclose(corrected["gross_revenue_per_1000"] - corrected["spend_per_1000"],
                       corrected["net_surplus_per_1000"], atol=1e-9)
    assert (corrected["gross_revenue_per_1000"] >= 0).all()
    assert (corrected["spend_per_1000"] >= 0).all()
    assert (corrected["sim_win_rate"].between(0, 1)).all()
    assert (corrected["net_surplus_per_1000"] >= -corrected["spend_per_1000"]).all()
    corrected.to_csv(OUT, index=False)
    payload = {
        "source_artifact": SRC.name,
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "corrected_artifact": OUT.name,
        "corrected_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "error": "replay_profit multiplied both per-row gross and cost by 1000 before per-1,000 scaling",
        "fix": "gross = won*p_click*R USD; cost = won*bid/1000 USD; aggregate /n*1000",
        "scaling": "spend_per_1000 and gross_revenue_per_1000 divided by 1000; net recomputed as gross - spend",
        "unchanged": ["predictions", "policies", "sim_win_rate", "expected_clicks_per_1000", "roi", "n"],
        "protected_rows_loaded": False,
    }
    META.write_text(json.dumps(payload, indent=2))
    print(corrected[corrected["revenue_per_click"] == 1.0][
        ["policy", "sim_win_rate", "spend_per_1000", "gross_revenue_per_1000",
         "net_surplus_per_1000", "roi"]].round(4).to_string(index=False))
    print("wrote", OUT, "and", META)


if __name__ == "__main__":
    main()
