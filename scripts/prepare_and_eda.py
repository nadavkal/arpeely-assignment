"""Stage 4-7 pipeline: load raw, split, EDA, feature catalog and protected test file."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arpeely import data, eda  # noqa: E402

def main() -> None:
    raw = data.load_raw(data.RAW_PATH)
    df = data.add_features(raw)
    df, split_meta = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"].copy()
    # v2: target/action aggregates are computed on DEV ONLY; protected outcomes are excluded.
    integrity = {
        "raw_path": str(data.RAW_PATH.relative_to(ROOT)),
        "raw_sha256": data.sha256_file(data.RAW_PATH),
        "raw_bytes": data.RAW_PATH.stat().st_size,
        "target_aggregates_scope": "dev_only (protected_test outcomes excluded; v2 after Stage 3 review_id 8)",
        "integrity_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "unique_user_id": int(raw["user_id"].nunique()),
        "unique_domains_raw_nonnull": int(raw["domain"].nunique()),
        "raw_missing_domain_rows": int(raw["domain"].isna().sum()),
        "unique_domains_after_missing_sentinel": int(raw["domain"].fillna("MISSING").nunique()),
        "dev_bidded": int((dev["bidded"] == 1).sum()),
        "dev_wins": int((dev["won_bid"] == 1).sum()),
        "dev_clicks": int(dev["conversion"].sum()),
        "dev_bidded_missing_feedback": int(dev.loc[dev["bidded"] == 1, "feedback_bid"].isna().sum()),
        "raw_country_values_scope": "schema_only_non_target",
        "raw_country_values": raw["country"].value_counts(dropna=False).astype(int).to_dict(),
        "raw_screen_orientation_values": raw["screen_orientation"].value_counts(dropna=False).astype(int).to_dict(),
        "dev_shopping_present": int(dev["user_history"].map(
            lambda v: "shopping" in (json.loads(v).get("top_categories") or [])
        ).sum()),
    }
    split_meta["n_domains_total"] = int(split_meta["n_domains_total"])
    protected_path = data.save_protected_test(df)
    split_meta["protected_test_path"] = str(protected_path.relative_to(ROOT))
    split_meta["protected_test_sha256"] = data.sha256_file(protected_path)

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "data_integrity.json").write_text(json.dumps(integrity, indent=2))
    (results_dir / "split_meta.json").write_text(json.dumps(split_meta, indent=2))
    # Persist domain membership + code/raw references for split reproducibility.
    protected_domains = sorted(df.loc[df["is_protected_domain"], "domain"].astype(str).unique().tolist())
    dev_domains = sorted(df.loc[~df["is_protected_domain"], "domain"].astype(str).unique().tolist())
    (results_dir / "split_domains.json").write_text(json.dumps({
        "seed": data.SEED,
        "raw_sha256": integrity["raw_sha256"],
        "split_code_sha256": data.sha256_file(ROOT / "src" / "arpeely" / "data.py"),
        "n_domains_protected": len(protected_domains),
        "n_domains_dev": len(dev_domains),
        "protected_domains": protected_domains,
        "dev_domains": dev_domains,
        "note": "protected_test = all rows of protected_domains; dev domains split chronologically 70/15/15.",
    }, indent=2))

    eda_summary = eda.run_eda(df, split_meta)
    (results_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2))
    feature_eda = eda.feature_target_eda(df)
    feature_eda["_meta"] = {
        "scope": "dev_train wins only (n=24708); protected_test target never profiled",
        "producer": "agent:stage07-producer", "version": "v2",
        "raw_sha256": integrity["raw_sha256"], "timestamp": "2026-12-26",
    }
    (results_dir / "feature_target_eda.json").write_text(json.dumps(feature_eda, indent=2))
    catalog = eda.feature_catalog()
    (results_dir / "feature_catalog.json").write_text(json.dumps({
        "catalog_id": "stage06-feature-catalog", "version": "v2",
        "scope": "all implemented candidate features and individually excluded raw columns; dev=196256 rows, raw=249232 rows",
        "producer": "agent:stage06-producer", "timestamp": "2026-12-26",
        "data_integrity_scope": integrity["target_aggregates_scope"],
        "raw_sha256": integrity["raw_sha256"],
        "features": catalog,
    }, indent=2))

    print("integrity:", {k: v for k, v in integrity.items() if k.startswith(("raw_rows", "raw_columns", "dev_", "target_"))})
    print("splits:", split_meta["split_counts"])
    print("dev funnel:", eda_summary["funnel_dev"])
    print("shopping:", eda_summary["shopping_diagnostic_dev"])
    print("wrote results/eda_summary.json, feature_target_eda.json, feature_catalog.json, split_meta.json, split_domains.json")

if __name__ == "__main__":
    main()
