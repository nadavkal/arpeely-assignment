# Arpeely RTB Assignment

Offline research on click prediction, win-price estimation, and simulated bidding profit.

**Headline:** CTR is mainly a Shopping-interest signal; win-price coverage is an inventory-support problem. Empirical quantiles hit the 80% target on supported inventory and fall back to global q80 on unseen domains. Profit replay is a scenario model, not a production forecast.

**Held-out status:** Protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain unmet for honest dev-selected candidates; see [`SUMMARY.md`](SUMMARY.md) and `results/domain_shift_diagnostics.json`. No further protected tuning.

![Arpeely RTB pipeline: from auction data to the final evaluation](figures/final-pipeline.png)

[Executable notebook](Arpeely_Home_Assignment.ipynb) · [HTML report](REPORT.html) · [Project summary](SUMMARY.md) · [Technical report](REPORT.md) · [Editable Mermaid diagram](docs/final-pipeline.md)
