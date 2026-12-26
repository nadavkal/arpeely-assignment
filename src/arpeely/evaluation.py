"""Metric, calibration and cluster-bootstrap utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def select_threshold(y_true, y_prob, metric: str = "f1") -> float:
    """Choose an operating threshold on validation data only."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    grid = np.unique(np.quantile(y_prob, np.linspace(0.50, 0.9995, 400)))
    best_t, best_score = 0.5, -1.0
    for t in grid:
        pred = (y_prob >= t).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
        score = {"f1": f1, "precision": pr, "recall": rc}[metric]
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)
    pred = (y_prob >= threshold).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = 0, 0, 0, 0
    for yt, yp in zip(y_true, pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        elif yt == 0 and yp == 1:
            fp += 1
        else:
            tn += 1
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()) if len(y_true) else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "ap": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "precision": float(pr),
        "recall": float(rc),
        "f1": float(f1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def calibration_table(y_true, y_prob, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.clip(np.asarray(y_prob), 1e-7, 1 - 1e-7)})
    df["bin"] = pd.qcut(df["p"], q=min(bins, df["p"].nunique()), duplicates="drop")
    agg = df.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")
    ).reset_index(drop=True)
    agg["abs_gap"] = (agg["mean_pred"] - agg["observed"]).abs()
    return agg


def expected_calibration_error(y_true, y_prob, bins: int = 10) -> float:
    tab = calibration_table(y_true, y_prob, bins=bins)
    return float((tab["abs_gap"] * tab["n"]).sum() / tab["n"].sum())


def cluster_bootstrap_metrics(
    df: pd.DataFrame,
    y_col: str,
    p_col: str,
    cluster_col: str = "domain",
    threshold: float | None = None,
    n_boot: int = 200,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap by domain; returns mean and 2.5/97.5 percentiles."""
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].dropna().unique()
    rows = []
    for _ in range(n_boot):
        sample = rng.choice(clusters, size=len(clusters), replace=True)
        parts = [df[df[cluster_col] == c] for c in sample]
        boot = pd.concat(parts, ignore_index=True)
        if boot[y_col].nunique() < 2:
            continue
        m = binary_metrics(
            boot[y_col].to_numpy(), boot[p_col].to_numpy(),
            threshold if threshold is not None else 0.5,
        )
        rows.append({k: m[k] for k in ["roc_auc", "ap", "log_loss", "brier", "precision", "recall", "f1"]})
    out = {}
    if rows:
        b = pd.DataFrame(rows)
        for c in b.columns:
            out[c] = {
                "mean": float(b[c].mean()),
                "lo": float(b[c].quantile(0.025)),
                "hi": float(b[c].quantile(0.975)),
            }
    return out
