"""Group-level backward elimination with checkpoints, patience and recovery (dev only).

Retains the best checkpoint state; never overwrites it with an inferior subset.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from arpeely import ctr, data, evaluation, tracking  # noqa: E402

RESULTS = ROOT / "results"
ALPHA = 30.0
PATIENCE = 3  # spec default is 10; reduced to 3 for local CPU budget (documented limitation)


def metric(frame, pipe, cols):
    p = pipe.predict_proba(frame[cols])[:, 1]
    m = evaluation.binary_metrics(frame["conversion"].astype(int), p, 0.5)
    return m["log_loss"], m["ap"]


def fit_eval(tr, va, num, cat):
    cols = num + cat
    pipe = ctr.make_lr_pipeline(num, cat, alpha=ALPHA).fit(tr[cols], tr["conversion"].astype(int))
    return metric(va, pipe, cols)


def main():
    raw = data.load_raw(data.RAW_PATH); df = data.add_features(raw); df, _ = data.make_splits(df, seed=data.SEED)
    dev = df[df["split"] != "protected_test"]; wins = dev[dev["won_bid"] == 1]
    tr = wins[wins["split"] == "dev_train"]; va = wins[wins["split"] == "dev_val"]
    groups = {
        "hist_volume": ["hist_impressions", "hist_clicks", "hist_impressions_log", "hist_clicks_log", "activity_per_day"],
        "hist_ctr": ["hist_ctr_raw", "hist_ctr_smooth", "hist_clicks_zero"],
        "recency_breadth": ["last_seen_days_ago", "interest_count"],
        "cookie": ["cookie_age_days", "cookie_age_log", "cookie_age_zero", "cookie_history_contradiction"],
        "cat_shopping": ["cat_shopping"],
        "other_interests": [c for c in data.CAT_INTERESTS if c != "cat_shopping"],
        "viewability": ["viewability_clean", "viewability_missing"],
        "session_depth": ["session_depth_clean", "session_depth_missing"],
        "hour": ["hour_sin", "hour_cos"],
        "connectivity_geo_flags": ["is_wifi", "has_postal_code", "has_city", "has_state_code"],
        "inventory_ids": ["domain", "url", "ad_slot", "publisher_properties"],
        "device": ["device_type", "device_brand", "device_model"],
        "geo_text": ["state_code", "city", "postal_code"],
        "ua_lang_auction": ["browser_family", "os_family", "detected_language", "auction_type"],
    }
    # retained best state
    best_num, best_cat = list(ctr.NUM_ALL), list(ctr.CAT_ALL)
    best_ll, best_ap = fit_eval(tr, va, best_num, best_cat)
    path = [{"step": 0, "action": "start", "candidate_group": None, "removed_group": None,
             "val_log_loss": best_ll, "val_ap": best_ap, "n_num": len(best_num), "n_cat": len(best_cat),
             "retained_val_log_loss": best_ll, "elapsed_s": 0.0}]
    t0 = time.time(); no_improve = 0; active = list(groups.keys()); removed = []
    while active and no_improve < PATIENCE:
        best = None
        for g in active:
            n_num = [c for c in best_num if c not in groups[g]]
            n_cat = [c for c in best_cat if c not in groups[g]]
            ll, ap = fit_eval(tr, va, n_num, n_cat)
            if best is None or ll < best[0]:
                best = (ll, ap, g, n_num, n_cat)
        ll, ap, g, n_num, n_cat = best
        if ll < best_ll - 1e-6:
            best_num, best_cat = n_num, n_cat; best_ll, best_ap = ll, ap
            active.remove(g); removed.append(g); no_improve = 0; action = "remove"
            path.append({"step": len(path), "action": action, "candidate_group": g, "removed_group": g,
                         "val_log_loss": ll, "val_ap": ap, "n_num": len(best_num), "n_cat": len(best_cat),
                         "retained_val_log_loss": best_ll, "elapsed_s": round(time.time() - t0, 1)})
        else:
            no_improve += 1
            path.append({"step": len(path), "action": "reject_removal", "candidate_group": g, "removed_group": None,
                         "val_log_loss": ll, "val_ap": ap, "n_num": len(best_num), "n_cat": len(best_cat),
                         "retained_val_log_loss": best_ll, "elapsed_s": round(time.time() - t0, 1)})
        pd.DataFrame(path).to_csv(RESULTS / "feature_selection_backward_checkpoints.csv", index=False)
    # Recovery: try re-adding each removed group to the retained best state; keep only strict improvements.
    recovery = []
    for g in list(removed):
        n_num = best_num + [c for c in groups[g] if c in ctr.NUM_ALL]
        n_cat = best_cat + [c for c in groups[g] if c in ctr.CAT_ALL]
        ll, ap = fit_eval(tr, va, n_num, n_cat)
        reintro = ll < best_ll - 1e-6
        rec = {"group": g, "val_log_loss_readd": ll, "val_ap_readd": ap,
               "retained_val_log_loss_before": best_ll, "reintroduced": bool(reintro)}
        if reintro:
            best_num, best_cat = n_num, n_cat; best_ll, best_ap = ll, ap
            removed.remove(g)
        recovery.append(rec)
        path.append({"step": len(path), "action": "recovery_try", "candidate_group": g, "removed_group": None,
                     "val_log_loss": ll, "val_ap": ap, "n_num": len(best_num), "n_cat": len(best_cat),
                     "retained_val_log_loss": best_ll, "elapsed_s": round(time.time() - t0, 1)})
    pd.DataFrame(path).to_csv(RESULTS / "feature_selection_backward_path.csv", index=False)
    (RESULTS / "feature_selection_backward_summary.json").write_text(json.dumps({
        "alpha": ALPHA, "patience": PATIENCE,
        "baseline_val_log_loss": path[0]["val_log_loss"], "baseline_val_ap": path[0]["val_ap"],
        "best_removed_checkpoint_val_log_loss": min(r["val_log_loss"] for r in path if r["action"] == "remove"),
        "final_val_log_loss": best_ll, "final_val_ap": best_ap,
        "final_n_num": len(best_num), "final_n_cat": len(best_cat),
        "removed_groups": removed, "recovery": recovery, "n_steps": len(path) - 1,
    }, indent=2))
    tracking.log_run("arpeely-ctr-analysis", "backward_elimination_groups",
                     {"alpha": ALPHA, "patience": PATIENCE, "n_steps": len(path) - 1},
                     {"baseline_val_log_loss": path[0]["val_log_loss"], "final_val_log_loss": best_ll})
    print("backward done steps", len(path) - 1, "removed", removed, "final", best_ll, "n", len(best_num), len(best_cat))


if __name__ == "__main__":
    main()
