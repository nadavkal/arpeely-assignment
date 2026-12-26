"""Win-price / bid-threshold track (Q4) and expected-profit replay."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss

from . import data


def fp_threshold_rows(df: pd.DataFrame, include_protected: bool = False) -> pd.DataFrame:
    """First-price participated rows with an observed feedback_bid threshold proxy."""
    m = (
        (df["auction_type"] == "FIRST_PRICE")
        & (df["bidded"] == 1)
        & df["feedback_bid"].notna()
    )
    if not include_protected:
        m &= df["split"] != "protected_test"
    out = df[m].copy()
    for c in ["domain", "url", "ad_slot"]:
        out[c] = out[c].fillna("MISSING").astype(str)
    return out


def fit_group_quantiles(frame: pd.DataFrame, keys: list[str], q: float, min_support: int = 20) -> dict:
    """Empirical quantile lookup with fallback to global if group support is too low."""
    global_q = float(frame["feedback_bid"].quantile(q))
    g = frame.groupby(keys)["feedback_bid"].quantile(q)
    counts = frame.groupby(keys)["feedback_bid"].size()
    lookup = {k: float(v) for k, v in g.items() if counts.loc[k] >= min_support}
    return {"global": global_q, "lookup": lookup, "q": q, "min_support": min_support}


def predict_group_quantile(frame: pd.DataFrame, model: dict, keys: list[str], fallback: dict | None = None) -> np.ndarray:
    """Predict bid for each row with hierarchical fallback: key -> fallback chain -> global."""
    out = np.full(len(frame), model["global"], dtype=float)
    vals = frame[keys].astype(str).itertuples(index=False, name=None)
    lookup = model["lookup"]
    fb = fallback
    for i, k in enumerate(vals):
        kk = k[0] if len(keys) == 1 else tuple(k)
        if kk in lookup:
            out[i] = lookup[kk]
            continue
        if fb is not None:
            fv = fb["lookup"].get(kk)
            if fv is not None:
                out[i] = fv
                continue
        # Row-wise fallback to progressively shorter keys is handled by caller when keys vary;
        # for the standard chain slot -> url -> domain -> global, fallback model handles lower level.
    return out


def hierarchical_predict(
    frame: pd.DataFrame,
    models: dict[str, dict],
    q: float,
) -> np.ndarray:
    """models has optional keys 'url_slot', 'url', 'domain' with respective lookups."""
    n = len(frame)
    out = np.full(n, np.nan)
    prior = np.ones(n, dtype=bool)
    for level, cols in [("url_slot", ["url", "ad_slot"]), ("url", ["url"]), ("domain", ["domain"])]:
        m = models.get(level)
        if not m or not m["lookup"]:
            continue
        keys = list(frame[cols].astype(str).itertuples(index=False, name=None))
        pred = np.array([m["lookup"].get(k[0] if len(k) == 1 else k, np.nan) for k in keys], dtype=float)
        take = prior & np.isfinite(pred)
        out[take] = pred[take]
        prior &= ~take
    if prior.any():
        out[prior] = models["global"]["global"]
    return out


def quantile_metrics(y: np.ndarray, bid: np.ndarray, q: float) -> dict:
    y = np.asarray(y, dtype=float)
    bid = np.asarray(bid, dtype=float)
    return {
        "n": int(len(y)),
        "q": float(q),
        "coverage": float((bid >= y).mean()),
        "coverage_gap": float((bid >= y).mean() - q),
        "pinball_loss": float(mean_pinball_loss(y, bid, alpha=q)),
        "mean_bid": float(bid.mean()),
        "median_bid": float(np.median(bid)),
    }


def per_slot_coverage(eval_frame: pd.DataFrame, bid: np.ndarray, q: float, min_rows: int = 20) -> dict:
    """Per-URL-slot coverage on held-out rows and pooled sparse/unseen fallback."""
    tmp = eval_frame[["url", "ad_slot", "feedback_bid"]].copy()
    tmp["bid"] = bid
    tmp["won"] = tmp["bid"] >= tmp["feedback_bid"]
    counts = tmp.groupby(["url", "ad_slot"]).size()
    supported = set(counts[counts >= min_rows].index)
    if supported:
        sup = tmp[tmp.set_index(["url", "ad_slot"]).index.isin(supported)]
    else:
        sup = tmp.iloc[0:0]
    sparse = tmp[~tmp.set_index(["url", "ad_slot"]).index.isin(supported)] if len(tmp) else tmp
    per = []
    if len(sup):
        g = sup.groupby(["url", "ad_slot"]).agg(n=("won", "size"), coverage=("won", "mean"))
        per = [{"url": str(k[0]), "ad_slot": str(k[1]), "n": int(v["n"]), "coverage": float(v["coverage"])}
               for k, v in g.iterrows()]
    covs = np.array([r["coverage"] for r in per]) if per else np.array([])
    return {
        "target_q": float(q),
        "min_rows": int(min_rows),
        "n_supported_slots": int(len(per)),
        "supported_rows": int(len(sup)),
        "supported_coverage": float(sup["won"].mean()) if len(sup) else None,
        "supported_per_slot_coverage_mean": float(covs.mean()) if len(covs) else None,
        "supported_per_slot_coverage_median": float(np.median(covs)) if len(covs) else None,
        "supported_per_slot_abs_gap_mean": float(np.abs(covs - q).mean()) if len(covs) else None,
        "supported_slots_within_0_05": int((np.abs(covs - q) <= 0.05).sum()) if len(covs) else 0,
        "sparse_rows": int(len(sparse)),
        "sparse_coverage": float(sparse["won"].mean()) if len(sparse) else None,
        "per_slot": per,
    }


def replay_profit(frame: pd.DataFrame, p_click: np.ndarray, bid: np.ndarray,
                  revenue_per_click: float) -> dict:
    """Deterministic expected-surplus replay on rows with observed feedback_bid threshold proxy.

    Units: ``bid`` and ``feedback_bid`` are CPM (USD per 1,000 impressions); p_click is a
    probability per won impression; revenue_per_click is USD per click. Per row, expected
    gross is ``win * p_click * revenue_per_click`` USD and cost is ``win * bid / 1000`` USD.
    Outputs are USD (or counts) per 1,000 requests.
    """
    y = frame["feedback_bid"].to_numpy(dtype=float)
    won = (np.asarray(bid) >= y).astype(float)
    p = np.asarray(p_click, dtype=float)
    b = np.asarray(bid, dtype=float)
    gross = won * p * revenue_per_click
    cost = won * b / 1000.0
    surplus = gross - cost
    n = max(len(frame), 1)
    return {
        "n": int(len(frame)),
        "revenue_per_click": float(revenue_per_click),
        "sim_win_rate": float(won.mean()),
        "expected_clicks_per_1000": float((won * p).sum() / n * 1000.0),
        "spend_per_1000": float(cost.sum() / n * 1000.0),
        "gross_revenue_per_1000": float(gross.sum() / n * 1000.0),
        "net_surplus_per_1000": float(surplus.sum() / n * 1000.0),
        "roi": float(gross.sum() / cost.sum()) if cost.sum() > 0 else None,
        "mean_bid": float(b.mean()),
    }


def lightgbm_quantile_model(train: pd.DataFrame, q: float, num_cols, cat_cols,
                            n_estimators: int = 300, learning_rate: float = 0.05,
                            num_leaves: int = 31, seed: int = 42):
    import lightgbm as lgb

    Xtr = encode_lightgbm_frame(train, num_cols, cat_cols, fit_state=None)
    X = Xtr[0]
    cats = Xtr[1]
    state = Xtr[2]
    y = train["feedback_bid"].to_numpy(dtype=float)
    model = lgb.LGBMRegressor(
        objective="quantile", alpha=float(q), n_estimators=n_estimators,
        learning_rate=learning_rate, num_leaves=num_leaves, subsample=1.0,
        colsample_bytree=1.0, min_child_samples=30, random_state=seed,
        n_jobs=6, verbose=-1,
    )
    model.fit(X, y, categorical_feature=cats)
    return {"model": model, "cats": cats, "num_cols": list(num_cols), "cat_cols": list(cat_cols), "state": state}


def encode_lightgbm_frame(frame: pd.DataFrame, num_cols, cat_cols, fit_state=None):
    state = fit_state or {"categories": {}}
    X = pd.DataFrame(index=frame.index)
    for c in num_cols:
        X[c] = pd.to_numeric(frame[c], errors="coerce").astype(float)
    for c in cat_cols:
        s = frame[c].fillna("MISSING").astype(str)
        if "categories" not in state:
            state["categories"] = {}
        if c not in state["categories"]:
            cats = sorted(s.unique())
            state["categories"][c] = {v: i for i, v in enumerate(cats)}
        mp = state["categories"][c]
        X[c] = s.map(mp).fillna(-1).astype(int)
    return X, list(cat_cols), state


def predict_lightgbm_quantile(model_bundle: dict, frame: pd.DataFrame, fit_state: dict | None = None) -> np.ndarray:
    state = fit_state if fit_state is not None else model_bundle.get("state")
    if state is None:
        raise ValueError("LightGBM category state missing; fit via lightgbm_quantile_model or pass fit_state.")
    X, _, _ = encode_lightgbm_frame(frame, model_bundle["num_cols"], model_bundle["cat_cols"], fit_state=state)
    return model_bundle["model"].predict(X)


def price_feature_cols() -> tuple[list[str], list[str]]:
    num = data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS
    cat = data.CAT_CONTEXT
    return num, cat
