"""Data loading, feature engineering and leakage-safe split construction."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "data_assignment_v2.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

CATEGORIES = [
    "shopping", "travel", "gaming", "auto", "sports", "food",
    "entertainment", "beauty", "health", "news", "education", "finance",
]

# Numeric fields derived from user_history + cookie age.
NUM_USER = [
    "hist_impressions", "hist_clicks", "hist_impressions_log", "hist_clicks_log",
    "hist_ctr_raw", "hist_ctr_smooth", "hist_clicks_zero", "last_seen_days_ago",
    "activity_per_day", "interest_count", "cookie_age_days", "cookie_age_log",
    "cookie_age_zero", "cookie_history_contradiction",
]

# Context numeric fields available at request time.
NUM_CONTEXT = [
    "viewability_clean", "viewability_missing", "session_depth_clean",
    "session_depth_missing", "hour_sin", "hour_cos", "is_wifi",
    "has_postal_code", "has_city", "has_state_code",
]

CAT_CONTEXT = [
    "domain", "url", "ad_slot", "publisher_properties", "detected_language",
    "device_type", "device_brand", "device_model", "state_code", "city",
    "postal_code", "browser_family", "os_family", "auction_type",
]

# Raw UA is retained only as an optional candidate; derive browser/OS instead.
CAT_RAW_OPTIONAL = ["user_agent"]
CAT_INTERESTS = [f"cat_{c}" for c in CATEGORIES]

CAT_COLS = CAT_CONTEXT + CAT_INTERESTS

LEAK_OR_ID_COLS = [
    "time", "user_id", "country", "screen_orientation", "bidded", "bid",
    "won_bid", "feedback_bid", "conversion", "top_categories", "is_protected_domain", "split",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time", kind="mergesort").reset_index(drop=True)
    return df


def _browser_family(ua: str) -> str:
    u = str(ua)
    for key, pat in [
        ("edge", r"Edg/|Edge/"), ("opera", r"OPR/|Opera"), ("chrome", r"Chrome/|CriOS/"),
        ("firefox", r"Firefox/|FxiOS/"), ("safari", r"Safari/"), ("ie", r"MSIE |Trident/"),
    ]:
        if re.search(pat, u):
            return key
    return "other"


def _os_family(ua: str) -> str:
    u = str(ua)
    for key, pat in [
        ("ios", r"iPhone|iPad|iPod"), ("android", r"Android"), ("windows", r"Windows"),
        ("macos", r"Mac OS X|Macintosh"), ("chromeos", r"CrOS"), ("linux", r"Linux"),
    ]:
        if re.search(pat, u):
            return key
    return "other"


def add_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Create request-time features from the raw table without using outcomes."""
    df = raw.copy()
    uh = pd.json_normalize(df["user_history"].map(json.loads))
    df["hist_impressions"] = uh["past_30d_impressions"].astype(float)
    df["hist_clicks"] = uh["past_30d_clicks"].astype(float)
    df["last_seen_days_ago"] = uh["last_seen_days_ago"].astype(float)
    cats = uh["top_categories"].map(lambda x: list(x) if isinstance(x, list) else [])
    df["top_categories"] = cats.map(lambda x: "|".join(sorted(x)) if x else "NONE")
    df["interest_count"] = cats.map(len).astype(float)

    df["hist_impressions_log"] = np.log1p(df["hist_impressions"])
    df["hist_clicks_log"] = np.log1p(df["hist_clicks"])
    df["hist_ctr_raw"] = df["hist_clicks"] / df["hist_impressions"].clip(lower=1)
    # Fixed Empirical-Bayes prior (0.10) avoids using the outcome; equivalent to (clicks+2)/(imp+20).
    df["hist_ctr_smooth"] = (df["hist_clicks"] + 2.0) / (df["hist_impressions"] + 20.0)
    df["hist_clicks_zero"] = (df["hist_clicks"] == 0).astype(int)
    df["activity_per_day"] = df["hist_impressions"] / 30.0

    for c in CATEGORIES:
        df[f"cat_{c}"] = cats.map(lambda x, c=c: int(c in x)).astype(int)

    df["cookie_age_days"] = df["cookie_age_seconds"] / 86400.0
    df["cookie_age_log"] = np.log1p(df["cookie_age_seconds"])
    df["cookie_age_zero"] = (df["cookie_age_seconds"] == 0).astype(int)
    df["cookie_history_contradiction"] = (
        (df["cookie_age_seconds"] == 0) & (df["hist_impressions"] > 0)
    ).astype(int)

    df["viewability_missing"] = (df["viewability"] == -1).astype(int)
    df["viewability_clean"] = df["viewability"].where(df["viewability"] >= 0)
    df["session_depth_missing"] = (df["session_depth"] == -1).astype(int)
    df["session_depth_clean"] = df["session_depth"].where(df["session_depth"] >= 0)
    hour = df["time"].dt.hour + df["time"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["is_wifi"] = df["is_wifi"].astype(int)

    df["has_postal_code"] = df["postal_code"].notna().astype(int)
    df["has_city"] = df["city"].notna().astype(int)
    df["has_state_code"] = df["state_code"].notna().astype(int)

    df["browser_family"] = df["user_agent"].map(_browser_family)
    df["os_family"] = df["user_agent"].map(_os_family)

    for c in CAT_CONTEXT + CAT_RAW_OPTIONAL:
        df[c] = df[c].fillna("MISSING").astype(str)
    # ZIP codes were parsed as floats ("64131.0"); normalise to integer-looking strings.
    pc = df["postal_code"].astype(str).str.strip()
    pc = pc.str.replace(r"^([0-9]+)\.0$", r"\1", regex=True)
    df["postal_code"] = pc
    return df


def make_splits(
    df: pd.DataFrame,
    seed: int = SEED,
    protected_domain_frac: float = 0.20,
    time_fracs: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> tuple[pd.DataFrame, dict]:
    """Entity-separated protected test (unseen domains) + chronological dev splits.

    The preparation document already explored the chronological final 15% holdout.
    To create a genuinely fresh independent boundary, the protected test is a
    deterministic random 20% of domains (all of their requests) untouched by
    development tuning; remaining domains are split chronologically 70/15/15.
    """
    out = df.copy()
    domains = np.array(sorted(out["domain"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(domains)
    n_prot = int(round(len(domains) * protected_domain_frac))
    protected = set(domains[:n_prot])

    out["is_protected_domain"] = out["domain"].isin(protected)
    out["split"] = "protected_test"
    dev_mask = ~out["is_protected_domain"]
    dev = out[dev_mask].sort_values("time", kind="mergesort")
    n = len(dev)
    cut1 = int(n * time_fracs[0])
    cut2 = int(n * (time_fracs[0] + time_fracs[1]))
    idx = dev.index.to_numpy()
    out.loc[idx[:cut1], "split"] = "dev_train"
    out.loc[idx[cut1:cut2], "split"] = "dev_val"
    out.loc[idx[cut2:], "split"] = "dev_temporal"
    meta = {
        "seed": seed,
        "protected_domain_frac": protected_domain_frac,
        "time_fracs": list(time_fracs),
        "n_domains_total": int(len(domains)),
        "n_domains_protected": int(n_prot),
        "n_rows": int(len(out)),
        "split_counts": {k: int(v) for k, v in out["split"].value_counts().items()},
        "split_time_ranges": {
            k: [str(g["time"].min()), str(g["time"].max())]
            for k, g in out.groupby("split", sort=False)
        },
    }
    return out, meta


def save_protected_test(df: pd.DataFrame) -> Path:
    """Save only the protected rows (features + labels) for Stage 11 evaluation."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "protected_test.csv"
    cols = [c for c in df.columns if c not in {"is_protected_domain"}]
    df[df["split"] == "protected_test"][cols].to_csv(path, index=False)
    return path
