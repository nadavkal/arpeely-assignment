"""Plot corrected profit replay and break-even economics from saved dev/protected aggregates."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
FIG = ROOT / "figures"


def main() -> None:
    dev = pd.read_csv(R / "profit_simulation.csv")
    d1 = dev[dev["revenue_per_click"] == 1.0].sort_values("net_surplus_per_1000")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    labels = [p.replace("_", " ") for p in d1["policy"]]
    axes[0].barh(labels, d1["net_surplus_per_1000"], color="#3b7ea1")
    axes[0].set_xlabel("Simulated net surplus, USD per 1,000 eligible rows (R=$1/click)")
    axes[0].set_title("Dev temporal replay (corrected units)")
    for i, v in enumerate(d1["net_surplus_per_1000"]):
        axes[0].text(v + 0.5, i, f"${v:.2f}", va="center", fontsize=8)
    be = []
    for p in d1["policy"]:
        r = d1[d1["policy"] == p].iloc[0]
        be.append(r["spend_per_1000"] / r["expected_clicks_per_1000"] if r["expected_clicks_per_1000"] > 0 else float("nan"))
    axes[1].barh(labels, be, color="#c26a3d")
    axes[1].axvline(1.0, color="black", linestyle="--", lw=1, label="R=$1 scenario")
    axes[1].set_xlabel("Break-even revenue per click, USD")
    axes[1].set_title("Break-even click value (same policies)")
    axes[1].legend(fontsize=8)
    for i, v in enumerate(be):
        if pd.notna(v):
            axes[1].text(v + 0.002, i, f"${v:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    out = FIG / "profit_economics.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
