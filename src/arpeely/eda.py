"""Stage 4/6/7 EDA and feature-target diagnostics (development data only)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
RESULTS = ROOT / "results"
FIG.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def _py(x):
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) or np.isinf(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return str(x)
    return x


def run_eda(df: pd.DataFrame, split_meta: dict) -> dict:
    """df is engineered with splits; all target analyses use non-protected dev rows."""
    dev = df[df["split"] != "protected_test"].copy()
    raw = df  # schema/coverage only
    out: dict = {"split_meta": split_meta}

    raw_schema_cols = [
        "time", "user_id", "domain", "url", "ad_slot", "publisher_properties",
        "detected_language", "device_type", "device_brand", "device_model",
        "screen_orientation", "state_code", "city", "postal_code", "country",
        "user_agent", "is_wifi", "viewability", "session_depth", "auction_type",
        "bidded", "bid", "won_bid", "feedback_bid", "conversion", "user_history",
        "cookie_age_seconds",
    ]
    non_outcome = [c for c in raw_schema_cols if c not in {"bidded", "bid", "won_bid", "feedback_bid", "conversion"}]
    out["raw_profile"] = {
        "rows": int(len(raw)),
        "columns": 27,
        "raw_columns": 27,
        "time_min": str(raw["time"].min()),
        "time_max": str(raw["time"].max()),
        "unique_user_id": int(raw["user_id"].nunique()),
        "constant_columns": [c for c in ["country", "screen_orientation"] if raw[c].nunique() == 1],
        "missing_rate_full_schema_non_outcome": {c: float(raw[c].isna().mean()) for c in non_outcome if raw[c].isna().any()},
        "outcome_columns_excluded_from_full_profile": ["bidded", "bid", "won_bid", "feedback_bid", "conversion"],
    }

    funnel = {}
    funnel["requests"] = int(len(dev))
    funnel["bidded"] = int(dev["bidded"].sum())
    funnel["participation_rate"] = float(dev["bidded"].mean())
    part = dev[dev["bidded"] == 1]
    funnel["wins"] = int((part["won_bid"] == 1).sum())
    funnel["win_rate_given_bidded"] = float((part["won_bid"] == 1).mean())
    wins = dev[dev["won_bid"] == 1]
    funnel["clicks"] = int(wins["conversion"].sum())
    funnel["ctr_given_win"] = float(wins["conversion"].mean())
    funnel["wins_share_all_requests"] = float(len(wins) / len(dev))
    funnel["structural_missing"] = {
        "bidded_0_feedback_missing": float(dev.loc[dev["bidded"] == 0, "feedback_bid"].isna().mean()),
        "bidded_0_conversion_missing": float(dev.loc[dev["bidded"] == 0, "conversion"].isna().mean()),
        "lost_bid_conversion_zero_rate": float((dev.loc[(dev["bidded"] == 1) & (dev["won_bid"] == 0), "conversion"] == 0).mean()),
    }
    funnel["by_auction"] = {}
    for at, g in dev[dev["bidded"] == 1].groupby("auction_type"):
        w = g[g["won_bid"] == 1]
        funnel["by_auction"][at] = {
            "requests": int((dev["auction_type"] == at).sum()),
            "bidded": int(len(g)),
            "wins": int(len(w)),
            "win_rate": float((g["won_bid"] == 1).mean()),
            "clicks": int(w["conversion"].sum()),
            "ctr_given_win": float(w["conversion"].mean()) if len(w) else None,
        }
    out["funnel_dev"] = funnel

    # Numeric distributions.
    num_cols = ["bid", "feedback_bid", "viewability", "session_depth", "cookie_age_seconds"]
    out["numeric_summary_dev"] = {}
    for c in num_cols:
        s = pd.to_numeric(dev[c], errors="coerce").dropna()
        out["numeric_summary_dev"][c] = {
            "count": int(len(s)), "mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "p25": float(s.quantile(.25)), "median": float(s.median()),
            "p75": float(s.quantile(.75)), "p95": float(s.quantile(.95)), "max": float(s.max()),
        }

    history = pd.DataFrame({
        "past_30d_impressions": dev["hist_impressions"],
        "past_30d_clicks": dev["hist_clicks"],
        "last_seen_days_ago": dev["last_seen_days_ago"],
        "interest_count": dev["interest_count"],
    })
    out["user_history_summary_dev"] = {
        c: {
            "min": float(history[c].min()), "median": float(history[c].median()),
            "mean": float(history[c].mean()), "p95": float(history[c].quantile(.95)),
            "max": float(history[c].max()),
        } for c in history.columns
    }
    out["cookie_age_zero_rate_dev"] = float((dev["cookie_age_seconds"] == 0).mean())
    out["category_prevalence_dev"] = {
        c: float(dev[f"cat_{c}"].mean()) for c in
        ["shopping", "travel", "gaming", "auto", "sports", "food",
         "entertainment", "beauty", "health", "news", "education", "finance"]
    }

    # Missingness table on dev.
    miss = dev.isna().mean().sort_values(ascending=False)
    out["missingness_dev"] = {k: float(v) for k, v in miss.items() if v > 0}

    # Cardinality and concentration.
    raw_cols = ["user_id", "domain", "url", "ad_slot", "publisher_properties", "user_agent"]
    conc = {}
    n = len(dev)
    for c in raw_cols:
        vc = dev[c].value_counts(dropna=False)
        conc[c] = {
            "distinct": int(dev[c].nunique(dropna=True)),
            "singleton_share_values": float((vc == 1).mean()),
            "top10_row_share": float(vc.head(10).sum() / n),
            "max_rows": int(vc.iloc[0]),
        }
    pair = dev.groupby(["url", "ad_slot"]).size()
    conc["url_ad_slot_pair"] = {
        "distinct": int(len(pair)), "singleton_share": float((pair == 1).mean()),
        "pairs_with_20plus_requests": int((pair >= 20).sum()),
    }
    top_domains_clicks = wins.groupby("domain")["conversion"].sum().sort_values(ascending=False)
    conc["click_share_top10_domains"] = float(top_domains_clicks.head(10).sum() / max(wins["conversion"].sum(), 1))
    out["concentration_dev"] = conc

    # Entity-weighted vs record-weighted view of CTR (dev wins).
    d = wins.groupby("domain").agg(wins=("conversion", "size"), clicks=("conversion", "sum"))
    d["ctr"] = d["clicks"] / d["wins"]
    pw = (d["wins"] / d["wins"].sum()).to_numpy()
    # Effective number of domains under request-weighted and click-weighted views.
    click_other = (wins["conversion"].sum() - d["clicks"].sum())
    pc_full = np.append(d["clicks"].to_numpy(dtype=float), [float(max(click_other, 0))])
    pc_full = pc_full / max(pc_full.sum(), 1)
    out["entity_weighting_dev"] = {
        "n_domains_with_wins": int(len(d)),
        "record_weighted_ctr": float(wins["conversion"].mean()),
        "entity_weighted_ctr_mean": float(d["ctr"].mean()),
        "entity_weighted_ctr_median": float(d["ctr"].median()),
        "entity_weighted_ctr_p90": float(d["ctr"].quantile(0.90)),
        "effective_domains_request_weighted": float(1.0 / np.sum(pw ** 2)),
        "effective_domains_click_weighted": float(1.0 / np.sum(pc_full ** 2)),
        "click_share_top10_domains": float(d.sort_values("clicks", ascending=False)["clicks"].head(10).sum() / max(wins["conversion"].sum(), 1)),
        "click_share_top1_domain": float(d["clicks"].max() / max(wins["conversion"].sum(), 1)),
        "domains_with_single_win_share": float((d["wins"] == 1).mean()),
    }

    # First-price participated feedback_bid threshold profile (dev only).
    fp = dev[(dev["auction_type"] == "FIRST_PRICE") & (dev["bidded"] == 1) & dev["feedback_bid"].notna()]
    fb = fp["feedback_bid"].astype(float)
    out["first_price_feedback_profile_dev"] = {
        "n": int(len(fp)),
        "mean": float(fb.mean()),
        "min": float(fb.min()),
        "p25": float(fb.quantile(0.25)),
        "median": float(fb.median()),
        "p75": float(fb.quantile(0.75)),
        "p95": float(fb.quantile(0.95)),
        "max": float(fb.max()),
    }

    # Shopping diagnostic.
    seg = {}
    for name, mask in [("shopping_present", wins["cat_shopping"] == 1), ("shopping_absent", wins["cat_shopping"] == 0)]:
        g = wins[mask]
        seg[name] = {
            "wins": int(len(g)), "clicks": int(g["conversion"].sum()),
            "ctr": float(g["conversion"].mean()) if len(g) else None,
        }
    out["shopping_diagnostic_dev"] = {
        "wins_segments": seg,
        "request_presence_rate": float(dev["cat_shopping"].mean()),
        "participation_rate_present": float(dev.loc[dev["cat_shopping"] == 1, "bidded"].mean()),
        "participation_rate_absent": float(dev.loc[dev["cat_shopping"] == 0, "bidded"].mean()),
        "win_rate_given_bidded_present": float(dev.loc[(dev["cat_shopping"] == 1) & (dev["bidded"] == 1), "won_bid"].mean()),
        "win_rate_given_bidded_absent": float(dev.loc[(dev["cat_shopping"] == 0) & (dev["bidded"] == 1), "won_bid"].mean()),
        "click_share_from_shopping": float(wins.loc[wins["cat_shopping"] == 1, "conversion"].sum() / max(wins["conversion"].sum(), 1)),
    }

    # Temporal, device, state stability.
    wins = wins.copy()
    wins["hour"] = wins["time"].dt.hour
    hourly = wins.groupby("hour").agg(wins=("conversion", "size"), clicks=("conversion", "sum"))
    hourly["ctr"] = hourly["clicks"] / hourly["wins"]
    out["hourly_ctr_dev"] = {int(k): {"wins": int(v["wins"]), "clicks": int(v["clicks"]), "ctr": float(v["ctr"])} for k, v in hourly.iterrows()}
    out["shopping_ctr_consistency_hours"] = {
        "hours_shopping_higher": int(sum(
            wins[wins["hour"] == h].groupby("cat_shopping")["conversion"].mean().get(1, 0) >
            wins[wins["hour"] == h].groupby("cat_shopping")["conversion"].mean().get(0, 0)
            for h in sorted(wins["hour"].unique())
        )),
        "hours_total": int(wins["hour"].nunique()),
    }
    out["device_ctr_dev"] = {}
    for dt in sorted(wins["device_type"].unique()):
        g = wins[wins["device_type"] == dt]
        out["device_ctr_dev"][dt] = {"wins": int(len(g)), "ctr": float(g["conversion"].mean())}
    out["shopping_by_device_dev"] = {}
    for dt in sorted(wins["device_type"].unique()):
        g = wins[wins["device_type"] == dt]
        out["shopping_by_device_dev"][dt] = {
            "shopping_wins": int((g["cat_shopping"] == 1).sum()),
            "shopping_ctr": float(g.loc[g["cat_shopping"] == 1, "conversion"].mean()) if (g["cat_shopping"] == 1).any() else None,
            "nonshopping_ctr": float(g.loc[g["cat_shopping"] == 0, "conversion"].mean()) if (g["cat_shopping"] == 0).any() else None,
        }
    out["shopping_by_auction_dev"] = {}
    for at in sorted(wins["auction_type"].unique()):
        g = wins[wins["auction_type"] == at]
        out["shopping_by_auction_dev"][at] = {
            "shopping_wins": int((g["cat_shopping"] == 1).sum()),
            "shopping_ctr": float(g.loc[g["cat_shopping"] == 1, "conversion"].mean()) if (g["cat_shopping"] == 1).any() else None,
            "nonshopping_ctr": float(g.loc[g["cat_shopping"] == 0, "conversion"].mean()) if (g["cat_shopping"] == 0).any() else None,
        }

    # Leakage/suspicious checks.
    out["integrity_checks_dev"] = {
        "user_id_unique_rate": float(dev["user_id"].nunique() / len(dev)),
        "cookie_age_zero_rate": float((dev["cookie_age_seconds"] == 0).mean()),
        "cookie_age_zero_with_history_rate": float(dev.loc[dev["cookie_age_seconds"] == 0, "hist_impressions"].gt(0).mean()),
        "hist_clicks_max": float(dev["hist_clicks"].max()),
        "hist_impressions_min": float(dev["hist_impressions"].min()),
        "category_prevalence_min": float(min(out["category_prevalence_dev"].values())),
        "category_prevalence_max": float(max(out["category_prevalence_dev"].values())),
        "feedback_missing_nonbidded_only_rate": float(dev.loc[dev["bidded"] == 0, "feedback_bid"].isna().mean()),
        "hist_impressions_zero_rows_dev": int((dev["hist_impressions"] == 0).sum()),
        "cookie_age_zero_contrast_note": "all dev rows have hist_impressions >= 1, so zero-age with stored history rate 1.0 has no non-zero-age contrast population without history",
        "first_price_bid_ge_feedback_win_agreement": float(
            ((dev.loc[(dev["auction_type"] == "FIRST_PRICE") & (dev["bidded"] == 1) & dev["feedback_bid"].notna(), "bid"] >=
              dev.loc[(dev["auction_type"] == "FIRST_PRICE") & (dev["bidded"] == 1) & dev["feedback_bid"].notna(), "feedback_bid"]) ==
             (dev.loc[(dev["auction_type"] == "FIRST_PRICE") & (dev["bidded"] == 1) & dev["feedback_bid"].notna(), "won_bid"] == 1)).mean()
        ),
    }

    _plots_dev(dev, wins, hourly)
    return _py(out)


def _plots_dev(dev: pd.DataFrame, wins: pd.DataFrame, hourly: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    # hourly requests/wins/CTR
    req_h = dev.assign(hour=dev["time"].dt.hour).groupby("hour").size()
    ax = axes[0, 0]
    ax.bar(req_h.index, req_h.values, color="#9ecae1", label="requests")
    ax2 = ax.twinx()
    ax2.plot(hourly.index, hourly["ctr"] * 100, color="#d95f0e", marker="o", label="CTR (wins)")
    ax.set_title("Volume and CTR by UTC hour (dev)")
    ax.set_xlabel("UTC hour"); ax.set_ylabel("Requests")
    ax2.set_ylabel("CTR %", color="#d95f0e")
    # category CTR
    cats = ["shopping", "travel", "gaming", "auto", "sports", "food", "entertainment", "beauty", "health", "news", "education", "finance"]
    cat_ctr = [wins.loc[wins[f"cat_{c}"] == 1, "conversion"].mean() for c in cats]
    cat_vol = [int(dev[f"cat_{c}"].sum()) for c in cats]
    ax = axes[0, 1]
    order = np.argsort(cat_ctr)
    ax.barh([cats[i] for i in order], [cat_ctr[i] * 100 for i in order], color="#31a354")
    for i in order[:3]:
        ax.text(cat_ctr[i] * 100 + 0.5, cats.index(cats[i]), f"n={cat_vol[i]:,}", va="center", fontsize=8)
    ax.set_title("CTR by declared interest category (dev wins)")
    ax.set_xlabel("CTR %")
    # device CTR
    dt = wins.groupby("device_type").agg(n=("conversion", "size"), ctr=("conversion", "mean")).sort_values("n", ascending=False)
    ax = axes[1, 0]
    ax.bar(dt.index, dt["ctr"] * 100, color="#756bb1")
    for i, (name, row) in enumerate(dt.iterrows()):
        ax.text(i, row["ctr"] * 100 + 0.3, f"n={int(row['n']):,}", ha="center", fontsize=8)
    ax.set_title("CTR by device type (dev wins)")
    ax.set_ylabel("CTR %"); ax.tick_params(axis="x", rotation=20)
    # domain cumulative concentration
    vc = dev["domain"].value_counts()
    cum = vc.cumsum() / vc.sum()
    ax = axes[1, 1]
    ax.plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum.values * 100, color="#3182bd")
    ax.set_title("Domain request concentration (Lorenz curve, dev)")
    ax.set_xlabel("% of domains"); ax.set_ylabel("Cumulative % requests")
    plt.tight_layout()
    fig.savefig(FIG / "q1_overview.png", dpi=130)
    plt.close(fig)

    # Shopping vs non shopping by hour + segment CTR bar
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sub = wins.groupby(["hour", "cat_shopping"])["conversion"].mean().unstack()
    for col, label, color in [(0, "Non-Shopping", "#3182bd"), (1, "Shopping", "#e6550d")]:
        if col in sub:
            axes[0].plot(sub.index, sub[col] * 100, marker="o", ms=3, label=label, color=color)
    axes[0].set_title("Hourly CTR by Shopping interest (dev wins)")
    axes[0].set_xlabel("UTC hour"); axes[0].set_ylabel("CTR %"); axes[0].legend()
    labels = ["Shopping present", "Shopping absent"]
    vals = [wins.loc[wins["cat_shopping"] == 1, "conversion"].mean() * 100,
            wins.loc[wins["cat_shopping"] == 0, "conversion"].mean() * 100]
    counts = [int((wins["cat_shopping"] == 1).sum()), int((wins["cat_shopping"] == 0).sum())]
    axes[1].bar(labels, vals, color=["#e6550d", "#3182bd"])
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.8, f"{v:.2f}%\n(n={counts[i]:,})", ha="center", fontsize=9)
    axes[1].set_title("CTR disparity: Shopping vs Non-Shopping")
    axes[1].set_ylabel("CTR %")
    plt.tight_layout()
    fig.savefig(FIG / "q1_shopping.png", dpi=130)
    plt.close(fig)


def feature_target_eda(df: pd.DataFrame) -> dict:
    """Univariate feature-target diagnostics on dev_train only."""
    tr = df[df["split"] == "dev_train"].copy()
    wins = tr[tr["won_bid"] == 1].copy()
    y = wins["conversion"].astype(int)
    out: dict = {"n_train_requests": int(len(tr)), "n_train_wins": int(len(wins)), "train_ctr": float(y.mean())}

    num = ["hist_impressions", "hist_clicks", "hist_ctr_raw", "hist_ctr_smooth",
           "last_seen_days_ago", "interest_count", "cookie_age_seconds",
           "viewability_clean", "session_depth_clean", "is_wifi", "hour_sin", "hour_cos"]
    num_out = {}
    from sklearn.metrics import roc_auc_score
    for c in num:
        s = pd.to_numeric(wins[c], errors="coerce")
        if s.notna().sum() < 10 or s.nunique() < 2:
            continue
        m = s.notna() & y.notna()
        auc = roc_auc_score(y[m], s[m]) if y[m].nunique() > 1 else np.nan
        num_out[c] = {
            "pearson": float(np.corrcoef(s[m], y[m])[0, 1]) if s[m].std() > 0 else None,
            "univariate_auc": float(auc),
            "missing_rate_wins": float(s.isna().mean()),
        }
    out["numeric_univariate_wins"] = num_out

    cat_rows = {}
    for c in ["cat_shopping", "device_type", "auction_type", "detected_language", "browser_family", "os_family"]:
        g = wins.groupby(c)["conversion"].agg(["size", "sum", "mean"]).sort_values("size", ascending=False).head(15)
        cat_rows[c] = {str(k): {"wins": int(v["size"]), "clicks": int(v["sum"]), "ctr": float(v["mean"])} for k, v in g.iterrows()}
    out["categorical_ctr"] = cat_rows

    # Missingness signal on wins.
    miss_sig = {}
    for c in ["device_brand", "device_model", "postal_code", "city", "state_code"]:
        is_m = wins[c].isna() | (wins[c].astype(str) == "MISSING")
        miss_sig[c] = {
            "ctr_missing": float(wins.loc[is_m, "conversion"].mean()),
            "ctr_present": float(wins.loc[~is_m, "conversion"].mean()),
            "missing_rate": float(is_m.mean()),
        }
    out["missingness_signal"] = miss_sig
    return _py(out)


def feature_catalog() -> list[dict]:
    """Structured feature catalog: every implemented feature plus excluded raw columns."""
    C = data
    import math
    def rec(feature, family, grain, computation, window, as_of, lineage, hypothesis, cost, availability, ftype, notes):
        return {
            "feature": feature, "family": family, "grain": grain, "computation": computation,
            "aggregation_window": window, "as_of_rule": as_of, "lineage": lineage,
            "hypothesis": hypothesis, "cost": cost, "availability": availability,
            "type": ftype, "notes": notes,
        }
    rows = []
    # User-history numeric features.
    user_specs = {
        "hist_impressions": ("past_30d_impressions", "30d stored history", "H-002 user history weak alone; volume may modulate intent.", "low"),
        "hist_clicks": ("past_30d_clicks (capped 10)", "30d stored history", "H-002; click count may indicate engagement.", "low"),
        "hist_impressions_log": ("log1p(hist_impressions)", "derived from 30d history", "H-002; stabilize heavy tail.", "low"),
        "hist_clicks_log": ("log1p(hist_clicks)", "derived from 30d history", "H-002; tame cap compression.", "low"),
        "hist_ctr_raw": ("hist_clicks / max(hist_impressions,1)", "derived from 30d history", "H-002; noisy raw CTR baseline.", "low"),
        "hist_ctr_smooth": ("(hist_clicks+2)/(hist_impressions+20)", "derived from 30d history", "H-002; fixed prior 0.10 avoids label leakage.", "low"),
        "hist_clicks_zero": ("hist_clicks == 0", "derived from 30d history", "H-002; zero-click indicator.", "low"),
        "last_seen_days_ago": ("last_seen_days_ago", "stored history recency", "H-002; recency signal.", "low"),
        "activity_per_day": ("hist_impressions / 30", "derived from 30d history", "H-002; normalized activity rate.", "low"),
        "interest_count": ("len(top_categories)", "stored history", "H-002; interest breadth.", "low"),
        "cookie_age_days": ("cookie_age_seconds / 86400", "request identity", "H-006; cookie age anomalies flagged.", "low"),
        "cookie_age_log": ("log1p(cookie_age_seconds)", "request identity", "H-006; heavy-tail transform.", "low"),
        "cookie_age_zero": ("cookie_age_seconds == 0", "request identity", "H-006; 46.2% zero-age anomaly indicator.", "low"),
        "cookie_history_contradiction": ("cookie_age_seconds==0 AND hist_impressions>0", "derived", "H-006; contradiction flag.", "low"),
    }
    for col in C.NUM_USER:
        comp, window, hyp, cost = user_specs[col]
        rows.append(rec(col, "user_history/cookie", "ad_request", comp, window, "pre-bid request time using stored user history (assumed available)", "raw.user_history JSON / cookie_age_seconds", hyp, cost, "assumed pre-bid stored history (verify provenance)", "numeric", ""))
    ctx_specs = {
        "viewability_clean": ("viewability where >=0 else NaN", "current placement estimate", "H-005/H-006; placement quality estimate.", "low"),
        "viewability_missing": ("viewability == -1", "current placement estimate", "H-006; missingness signal.", "low"),
        "session_depth_clean": ("session_depth where >=0 else NaN", "session estimate", "H-005/H-006; session depth estimate.", "low"),
        "session_depth_missing": ("session_depth == -1", "session estimate", "H-006; missingness signal.", "low"),
        "hour_sin": ("sin(2*pi*hour/24)", "request time (UTC)", "H-006; cyclical hour baseline.", "low"),
        "hour_cos": ("cos(2*pi*hour/24)", "request time (UTC)", "H-006; cyclical hour baseline.", "low"),
        "is_wifi": ("raw is_wifi", "request context", "H-005; connectivity context.", "low"),
        "has_postal_code": ("postal_code notna", "request context", "H-006; geo missingness signal.", "low"),
        "has_city": ("city notna", "request context", "H-006; geo missingness signal.", "low"),
        "has_state_code": ("state_code notna", "request context", "H-006; geo missingness signal.", "low"),
    }
    ctx_lineage = {
        "viewability_clean": "raw.viewability", "viewability_missing": "raw.viewability",
        "session_depth_clean": "raw.session_depth", "session_depth_missing": "raw.session_depth",
        "hour_sin": "raw.time", "hour_cos": "raw.time", "is_wifi": "raw.is_wifi",
        "has_postal_code": "raw.postal_code", "has_city": "raw.city", "has_state_code": "raw.state_code",
    }
    for col in C.NUM_CONTEXT:
        comp, window, hyp, cost = ctx_specs[col]
        avail = "request context supplied in bid request; timing of viewability/session_depth ambiguous per assignment text"
        rows.append(rec(col, "request_context", "ad_request", comp, window, "request time (see availability caveat)", ctx_lineage[col], hyp, cost, avail, "numeric", ""))
    for cat in C.CATEGORIES:
        rows.append(rec(f"cat_{cat}", "interest_multihot", "ad_request", f"'{cat}' in user_history.top_categories", "stored history", "pre-bid request time (assumed)", "raw.user_history.top_categories", "H-001/H-002; interest identity; Shopping dominance/provenance risk.", "low", "assumed pre-bid stored history (verify provenance)", "binary", ""))
    cat_meta = {
        "domain": ("raw domain or MISSING", "H-005; publisher identity/cold-start."),
        "url": ("raw url or MISSING", "H-005/H-007; page-level inventory, high cardinality."),
        "ad_slot": ("raw ad_slot or MISSING", "H-005/Q4; slot-level inventory."),
        "publisher_properties": ("raw obfuscated publisher properties", "H-005; publisher grouping."),
        "detected_language": ("raw detected_language or MISSING", "H-005; audience context."),
        "device_type": ("raw device_type or MISSING", "H-005; device CTR differences."),
        "device_brand": ("raw device_brand or MISSING", "H-006; missingness signal."),
        "device_model": ("raw device_model or MISSING", "H-006; missingness signal."),
        "state_code": ("raw state_code or MISSING", "H-005; geo context."),
        "city": ("raw city or MISSING", "H-005; geo context."),
        "postal_code": ("raw postal_code normalized (strip .0) or MISSING", "H-005; geo context."),
        "browser_family": ("regex family from user_agent", "H-005/H-007; generalizes sparse raw UA."),
        "os_family": ("regex OS family from user_agent", "H-005/H-007; generalizes sparse raw UA."),
        "auction_type": ("raw FIRST_PRICE/SECOND_PRICE", "R11; auction mechanism differs."),
    }
    for col in C.CAT_CONTEXT:
        comp, hyp = cat_meta[col]
        rows.append(rec(col, "request_context_categorical", "ad_request", comp, "request", "request time", "raw." + ("user_agent" if col in ("browser_family", "os_family") else col), hyp, "low" if col not in ("url", "ad_slot", "publisher_properties") else "medium/high-card", "request context", "categorical", "unseen -> infrequent/native/-1/hash policy"))
    rows.append(rec("user_agent", "optional_raw_ua", "ad_request", "raw UA string (optional candidate)", "request", "request time", "raw.user_agent", "H-002/H-007; raw UA tested only in combined_plus_raw_ua.", "very high-card", "request context", "categorical", "not in finalists"))
    for col in ["bidded", "bid", "won_bid", "feedback_bid", "conversion"]:
        rows.append(rec(col, "EXCLUDED_outcome_or_action", "ad_request", "drop", "n/a", "post-outcome", "raw." + col, "leakage; never a CTR predictor", "n/a", "post-outcome", "excluded", "leakage/action gate"))
    for col, why in [("top_categories", "source JSON parsed into cat_*; raw string excluded"), ("time", "raw timestamp excluded; splits + hour_sin/cos only"), ("user_id", "unique identifier"), ("country", "constant US"), ("screen_orientation", "constant UNKNOWN_ORIENTATION"), ("is_protected_domain", "split membership leakage guard"), ("split", "split assignment leakage guard")]:
        rows.append(rec(col, "EXCLUDED_id_or_constant", "ad_request", "drop", "n/a", "n/a", "raw." + col, why, "n/a", "not usable", "excluded", why))
    return rows
