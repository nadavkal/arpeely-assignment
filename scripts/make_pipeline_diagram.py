"""Render end-to-end final pipeline diagram (PNG + SVG) into figures/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

fig, ax = plt.subplots(figsize=(16, 11))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

C = {
    "data": "#dbeafe", "split": "#e0e7ff", "feat": "#dcfce7", "ctr": "#fef3c7",
    "price": "#fce7f3", "profit": "#ede9fe", "eval": "#fee2e2", "gov": "#f1f5f9",
}
EDGE = "#334155"


def box(x, y, w, h, text, color, size=8.2, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                                linewidth=1.1, edgecolor=EDGE, facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight,
            wrap=True)


def arrow(x1, y1, x2, y2, label="", style="-|>", color=EDGE, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 linewidth=1.3, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.4, label, fontsize=7.3, ha="center", color="#0f172a")


def lane(y, title, color):
    ax.add_patch(FancyBboxPatch((0.8, y), 98.4, 15.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                                linewidth=0.8, edgecolor="#94a3b8", facecolor=color, alpha=0.18, zorder=0))
    ax.text(1.6, y + 13.4, title, fontsize=9.5, weight="bold", color="#0f172a")


ax.text(50, 97.0, "Arpeely RTB — Final End-to-End Pipeline (AIE-MDLC Stages 1–11)",
        ha="center", fontsize=15, weight="bold")
ax.text(50, 93.8, "Frozen finalist flow · protected test scored once after human approval · offline/simulation evidence only",
        ha="center", fontsize=8.8, color="#334155")

# Lane 1: data & splits
lane(76, "1 · Data, governance & splits  (Stage 1–5)", C["data"])
box(2, 78.5, 17, 9.5, "Raw data\n249,232 rows × 27 cols\n1 UTC day (2021-02-01)\nSHA-256 7a435e…c43c", C["data"], 7.6)
box(22, 78.5, 20, 9.5, "Deterministic split (seed 42, domain-disjoint)\nProtected 20% unseen domains:\n1,727 domains · 52,976 rows\nsealed → Stage 11 only", C["split"], 7.4)
box(45, 78.5, 21, 9.5, "Dev domains (80%) chronological\n70/15/15:\ndev_train 137,379 · dev_val 29,438\ndev_temporal 29,439", C["split"], 7.4)
box(69, 78.5, 28.5, 9.5, "Pre-bid features · leakage guards (Stages 6–9)\nParsed user history (12 interest multi-hot) · cookie age ·\nviewability/session depth + missing flags · hour · UA/OS/\ndevice/geo · inventory (domain/url/ad_slot/props)\nExcluded: bid, won_bid, feedback_bid, conversion, IDs, time", C["feat"], 7.2)
arrow(19, 83.2, 22, 83.2)
arrow(42, 83.2, 45, 83.2)
arrow(66, 83.2, 69, 83.2)

# Lane 2: CTR track
lane(57, "2 · CTR track  (Q1–Q3)  — trained only on served wins (won_bid=1), label=conversion", C["ctr"])
box(2, 59.5, 17.5, 9.5, "Logistic Regression\nα=30, one-hot categoricals,\nraw probabilities\n(threshold from dev_val)", C["ctr"], 7.5)
box(21, 59.5, 17.5, 9.5, "CatBoost\n200 trees (val best_iteration),\ndepth 6, lr 0.05\nno early stop in refit", C["ctr"], 7.5)
box(40, 59.5, 19, 9.5, "Vowpal Wabbit FTRL adapter\nnamespaces u/i/c/d/t · hash all\nbit 22 · α 0.02 · L2 1e-4 ·\n10 passes · importance weights\n(no interactions in finalist)", C["ctr"], 7.2)
box(63, 59.5, 16.5, 9.5, "Blend\n0.5 × LR + 0.5 × CatBoost\nraw probabilities", C["ctr"], 7.5)
box(82, 59.5, 15.5, 9.5, "Validation & selection\nrolling-origin folds ·\ndomain bootstrap CI ·\nECE/calibration · Shopping vs\nNon-Shopping slices · negative control", C["ctr"], 7.0)
arrow(19.5, 64.2, 21, 64.2, "")
arrow(38.5, 64.2, 40, 64.2, "")
arrow(59, 64.2, 63, 64.2, "")
arrow(79.5, 64.2, 82, 64.2, "")
ax.text(63, 58.1, "all 4 CTR candidates frozen (hashes verified 6/6; CatBoost tree_count_=200)",
        fontsize=7.3, ha="center", color="#7c2d12", style="italic")

# Lane 3: price track
lane(38, "3 · Win-price / bid track  (Q4)  — FIRST_PRICE + bidded=1 + observed feedback_bid (noisy threshold proxy)", C["price"])
box(2, 40.5, 20, 9.5, "Target & baselines\nTarget: feedback_bid proxy\nq = 0.80 fixed business coverage\nBaselines: fixed bids (1, 2),\nglobal q80 quantile", C["price"], 7.3)
box(24.5, 40.5, 24, 9.5, "Hierarchical empirical quantile\nslot → url → domain → global\nmin support 20 per level\n(dev_train+dev_val fits frozen)", C["price"], 7.4)
box(51, 40.5, 22, 9.5, "LightGBM quantile regression\nq=0.80, 300 trees, 31 leaves\nsame pre-bid features + inventory\n(state serialized in artifact)", C["price"], 7.4)
box(75.5, 40.5, 22, 9.5, "Price evaluation\ncoverage at q=0.80 · pinball loss\nper-URL-slot coverage (≥20 rows)\nsparse/unseen fallback pooled\ncold-start inner-dev check", C["price"], 7.2)
arrow(22, 45.2, 24.5, 45.2)
arrow(48.5, 45.2, 51, 45.2)
arrow(73, 45.2, 75.5, 45.2)

# Lane 4: join + evaluation
lane(19, "4 · Join, profit simulation & Stage 11 protected evaluation", C["profit"])
box(2, 21.5, 21, 9.5, "Expected-profit simulation\ninputs: p_click (CTR track) + bid (Q4)\nwin × (1000 × p_click × R − bid)\nR ∈ {$0.50, $1.00, $2.00} · replay first-price\nscenario only — no revenue fields", C["profit"], 7.3)
box(25.5, 21.5, 22, 9.5, "Stage 11 — single protected exposure\nhuman approval gate testset_exposure\nrun run_9f0771f1ec29 (cost 0)\nfrozen models + thresholds only\nno protected fitting/recalibration", C["eval"], 7.3)
box(50, 21.5, 23.5, 9.5, "Protected outcomes (52,976 rows)\nCTR: AP 0.66–0.69 · LL 0.148–0.153\nECE 0.005–0.009; LR/blend lead\nPrice: coverage 0.766 (hier=global)\n0.740 (LGBM) vs 0.80 target", C["eval"], 7.2)
box(76, 21.5, 21.5, 9.5, "Verdict: Conditionally accepted\nScientific / business / risk /\noperational — offline only\nNext: shadow/online test, cold-start\nrecalibration, segment thresholds", C["gov"], 7.2)
arrow(23, 26.2, 25.5, 26.2)
arrow(47.5, 26.2, 50, 26.2)
arrow(73.5, 26.2, 76, 26.2)

# Cross-lane arrows: features -> CTR, CTR -> profit, price -> profit, protected split -> Stage 11
arrow(83.2, 78.5, 83.2, 69.0, "")
ax.text(84.2, 74.2, "features", fontsize=7, color="#0f172a", rotation=90, va="center")

# Footer note on reproducibility/evidence
ax.add_patch(FancyBboxPatch((2, 2.3), 95.5, 10.2, boxstyle="round,pad=0.35,rounding_size=0.7",
                            linewidth=0.8, edgecolor="#64748b", facecolor=C["gov"], alpha=0.55))
ax.text(49.8, 10.5, "Reproducibility & evidence trail", ha="center", fontsize=9, weight="bold")
ax.text(49.8, 6.4, "Pipeline: scripts/prepare_and_eda.py → run_ctr_experiments.py → run_ctr_analysis.py → run_price_and_profit.py → fit_finalists.py → verify_finalists.py → evaluate_protected.py\n"
                 "Artifacts: frozen finalists + finalists_meta.json (hashes ALL_MATCH) · 11 passing tests · MLflow-compatible logs .mdlc/mlflow · MDLC stage docs 01–11 · REPORT.md / notebook\n"
                 "Caveats: early v1 full-file aggregate exposure (disclosed, accepted with caveat) · Shopping feature provenance unverified · single-day/single-split · profit = simulated scenario only",
        ha="center", fontsize=7.4, color="#0f172a")

plt.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "final_pipeline_end_to_end.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "final_pipeline_end_to_end.svg", bbox_inches="tight", facecolor="white")
print("wrote", OUT / "final_pipeline_end_to_end.png", "and .svg")
