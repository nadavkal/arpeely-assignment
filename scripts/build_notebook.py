"""Build and execute the deliverable Jupyter notebook (dev splits only; no protected test access)."""
from __future__ import annotations

import nbformat as nbf
from nbclient import NotebookClient
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Arpeely_Home_Assignment.ipynb"

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("# Arpeely Senior Data Scientist Home Assignment — RTB CTR, Win-Price and Profit Simulation\n\n"
   "Reproducible analysis for Q1–Q4 + bonus on `data/data_assignment_v2.csv` (249,232 requests, 2021-02-01 UTC).\n"
   "Run from the project root (or any project subdirectory); the setup cell locates the project root from `src/arpeely/` and `data/`. Saved outputs are retained here so the notebook can be reviewed without rerunning; rerunning repeats development-only computations.\n"
   "All model, feature and threshold choices use development splits only; the protected 20% unseen-domain test was scored once from frozen artifacts and is summarized in §8 from saved outputs, not recomputed here. Early full-file aggregate counts were inspected before the holdout was locked and remain a disclosed caveat.\n"
   "Code modules live in `src/arpeely/`, experiment scripts in `scripts/`, results in `results/`. Final summary metrics are reconciled in the single source JSON `results/assignment_summary.json` (built by `scripts/build_assignment_summary.py`).")
code("""import os, sys, json, warnings, base64
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display, Image

def find_project_root(start=Path.cwd()):
    for p in (start, *start.parents):
        if (p / 'src/arpeely/data.py').exists() and (p / 'data/data_assignment_v2.csv').exists():
            return p
    return None

ROOT = find_project_root()
HAS_REPO = ROOT is not None
if HAS_REPO:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / 'src'))
    warnings.filterwarnings('ignore')
    from arpeely import data, ctr, evaluation, price, eda, ctr as ctr_mod
    print('project root:', ROOT.name)
    print('raw exists:', data.RAW_PATH.exists())
else:
    print('project root not found: showing embedded summary snapshot; live cells will be skipped.')""")
md("### Code walkthrough\n"
   "- **Split:** `src/arpeely/data.py::make_splits` assigns 20% of domains to unseen-domain holdout, then splits remaining rows chronologically 70/15/15 (`dev_train`/`dev_val`/`dev_temporal`).\n"
   "- **Features:** `src/arpeely/data.py::add_features` parses `user_history`, builds history/category features, cookie-age contradiction flags, missingness sentinels, time and browser/OS families. Outcome fields are excluded.\n"
   "- **CTR:** `src/arpeely/ctr.py::make_lr_pipeline` builds the fitted logistic pipeline; `evaluate_predictions` picks the threshold on `dev_val` and reports temporal ROC-AUC, AP, log loss, calibration and F1.\n"
   "- **Win price:** `src/arpeely/price.py::fit_group_quantiles` fits empirical quantiles with minimum support; `hierarchical_predict` uses slot→url→domain→global fallback; `quantile_metrics` reports coverage, gap and pinball loss. The notebook fits and evaluates the core pieces live below.")

md("## 1. Data loading, integrity and funnel (Q1/Q3 groundwork)")
code("""raw = data.load_raw(data.RAW_PATH)
print('raw shape:', raw.shape)
print('time range:', raw.time.min(), 'to', raw.time.max())
print('unique users:', raw.user_id.nunique(), 'unique non-null domains:', raw.domain.nunique())
print('columns:', list(raw.columns))
print('country:', raw.country.unique(), 'screen_orientation:', raw.screen_orientation.unique())
display(raw[['domain','url','ad_slot','auction_type','bidded','bid','won_bid','feedback_bid','conversion']].head(3))""")
code("""df = data.add_features(raw)
df, split_meta = data.make_splits(df, seed=data.SEED)
dev = df[df.split != 'protected_test'].copy()
print({k:v for k,v in split_meta['split_counts'].items()})
funnel = {
 'requests': len(dev),
 'bidded': int(dev.bidded.sum()),
 'wins': int((dev.won_bid==1).sum()),
 'clicks': int(dev.conversion.sum()),
}
funnel['participation_rate'] = funnel['bidded']/funnel['requests']
funnel['win_rate_given_bid'] = funnel['wins']/funnel['bidded']
funnel['ctr_given_win'] = funnel['clicks']/funnel['wins']
display(pd.Series(funnel).to_frame('value'))
display(dev[dev.bidded==1].groupby('auction_type').agg(requests=('bidded','size'), wins=('won_bid','sum'), clicks=('conversion','sum')))""")
code("""# How labels are observed: structural selection and threshold-proxy behavior (dev only).
obs = dev.groupby(['auction_type', 'bidded']).agg(
    rows=('feedback_bid', 'size'), feedback_bid_present=('feedback_bid', 'count'),
    wins=('won_bid', 'sum'), clicks=('conversion', 'sum'))
display(obs)
fp_dev = dev[(dev.auction_type == 'FIRST_PRICE') & (dev.bidded == 1) & dev.feedback_bid.notna()]
agree = ((fp_dev.bid >= fp_dev.feedback_bid).astype(int) == fp_dev.won_bid.astype(int)).mean()
print('first-price threshold rows:', len(fp_dev), '| bid >= feedback_bid agrees with won_bid:', round(agree, 4))
print('feedback_bid is observed only on participated rows; lost bids expose the winning threshold proxy, so click/win models are conditional on historical participation and serving.')""")
md("**Statistical intuition.** CTR labels exist only for served wins; lost bids have no counterfactual click. For Q4, `feedback_bid` is a selected first-price threshold proxy, not a realized counterfactual price: it agrees with the win rule 99.76% of the time, but is censored by participation and by the historical bid. Quantile checks should therefore report coverage against the proxy, pinball loss, and per-slot/support breakdowns rather than treat it as a clean market price.")
code("""# Shopping vs Non-Shopping diagnostic
wins = dev[dev.won_bid==1].copy()
seg = wins.groupby('cat_shopping').agg(wins=('conversion','size'), clicks=('conversion','sum'), ctr=('conversion','mean'))
display(seg)
display(pd.DataFrame({
    'hours_shopping_higher': [sum(wins[wins.time.dt.hour==h].groupby('cat_shopping').conversion.mean().get(1,0) >
                                    wins[wins.time.dt.hour==h].groupby('cat_shopping').conversion.mean().get(0,0)
                                    for h in sorted(wins.time.dt.hour.unique()))],
    'hours_total': [wins.time.dt.hour.nunique()],
}))
display(Image(filename='figures/q1_overview.png'))""")
code("""# Provenance / anomaly audit (development wins only)
audit = wins.groupby('cookie_history_contradiction').agg(
    wins=('conversion', 'size'), clicks=('conversion', 'sum'), ctr=('conversion', 'mean'))
audit['share_of_wins'] = audit['wins'] / len(wins)
display(audit.round(4))
print('all dev rows with zero cookie age + stored history:', round(dev.cookie_history_contradiction.mean(), 4))
print('wins with past_30d_clicks at cap=10:', round((wins.hist_clicks == 10).mean(), 4))
print('Shopping share of clicks:', round(wins.loc[wins.cat_shopping == 1, 'conversion'].sum() / wins.conversion.sum(), 4))""")
md("**Audit readout.** Zero-age cookies with stored history are common but have similar CTR to other wins, so the anomaly is a provenance warning rather than the source of the Shopping gap. Shopping supplies about 90% of clicks; its request-time availability must be verified before production use. Hypothesis: the combination of zero-age cookies with stored history, capped click counts, near-uniform categories and 100% unique user IDs suggests synthetic or misjoined profile history; verify source lineage and the as-of history join. If Shopping/user history is unavailable, the context-only LR fallback reaches temporal AP 0.235 / AUC 0.729, well below the combined model's 0.704 / 0.947.")

md("## 2. Feature engineering and leakage controls (Q3)\n"
   "Features are pre-bid only: user_history JSON parsed into history/category features, cookie age, viewability/session depth with `-1` sentinel flags, hour cyclical encoding, browser/OS families. Outcome/action/ID fields are excluded.")
code("""# Verify excluded fields and feature-set ablations from saved results
best = pd.read_csv('results/ctr_feature_set_best.csv')
display(best[['feature_set','alpha','val_log_loss','val_roc_auc','val_ap','temporal_ap','temporal_f1']].sort_values('val_log_loss'))
display(pd.read_csv('results/feature_target_eda.json' if False else 'results/ctr_feature_set_best.csv').shape)
ft = json.loads(open('results/feature_target_eda.json').read())
display(pd.DataFrame(ft['numeric_univariate_wins']).T[['pearson','univariate_auc','missing_rate_wins']].round(3))
display(pd.DataFrame(ft['missingness_signal']).T.round(3))""")

md("## 3. CTR models: Logistic Regression, CatBoost, Vowpal Wabbit (Q1/Q2/Q3)\n"
   "Live logistic regression fit + saved comparison including CatBoost and project VW adapter (namespaces, hashing, interactions, FTRL, L2).")
code("""tr = wins[wins.split=='dev_train']; va = wins[wins.split=='dev_val']; te = wins[wins.split=='dev_temporal']
cfg = ctr.feature_config('combined'); cols = cfg['num'] + cfg['cat']
sel = json.loads(open('results/ctr_selected_config.json').read())
pipe = ctr.make_lr_pipeline(cfg['num'], cfg['cat'], alpha=sel['lr_alpha']).fit(tr[cols], tr.conversion.astype(int))
pv = pipe.predict_proba(va[cols])[:,1]; pt = pipe.predict_proba(te[cols])[:,1]
lr_res = ctr.evaluate_predictions('logistic_regression_live', va.conversion.astype(int).to_numpy(), pv,
                                  te.conversion.astype(int).to_numpy(), pt)
print({k: round(lr_res[k],4) for k in ['val_log_loss','val_ap','temporal_ap','temporal_roc_auc','temporal_f1']})
comp = pd.read_csv('results/ctr_model_comparison.csv')
display(comp[['model','val_log_loss','val_ap','temporal_roc_auc','temporal_ap','temporal_log_loss','temporal_ece','temporal_precision','temporal_recall','temporal_f1']].round(4))""")
code("""# Shopping-only baseline: how much ranking comes from the single provenance-risk feature?
shop_pipe = ctr.make_lr_pipeline(['cat_shopping'], [], alpha=30).fit(tr[['cat_shopping']], tr.conversion.astype(int))
shop_res = ctr.evaluate_predictions(
    'shopping_only_lr',
    va.conversion.astype(int).to_numpy(), shop_pipe.predict_proba(va[['cat_shopping']])[:, 1],
    te.conversion.astype(int).to_numpy(), shop_pipe.predict_proba(te[['cat_shopping']])[:, 1])
print('Shopping-only temporal AP/AUC/log loss:', {k: round(shop_res[k], 4) for k in ['temporal_ap', 'temporal_roc_auc', 'temporal_log_loss']})""")
code("""# Clean calibration check: decile reliability on held-out temporal wins (blend probabilities).
pred = pd.read_csv('results/ctr_predictions_temporal.csv')
pred['bin'] = pd.qcut(pred.p_blend.rank(method='first'), 10, labels=False)
rel = pred.groupby('bin').agg(n=('conversion', 'size'), mean_pred=('p_blend', 'mean'), observed=('conversion', 'mean'))
rel['gap'] = rel.mean_pred - rel.observed
print('blend temporal ECE:', round(evaluation.expected_calibration_error(pred.conversion.to_numpy(), pred.p_blend.to_numpy()), 4))
display(rel.round(4))""")
code("""# Calibration, segments and class weighting results
display(pd.read_csv('results/ctr_calibration_results.csv')[['model','raw_temporal_log_loss','raw_temporal_ece','isotonic_temporal_log_loss','isotonic_temporal_ece','raw_temporal_f1']].round(4))
display(pd.read_csv('results/ctr_segment_results.csv')[['model_family','model_type','segment','ap','log_loss','f1','temporal_positives']].sort_values(['segment','ap'], ascending=[True,False]).head(14).round(4))
display(pd.read_csv('results/ctr_class_weight_results.csv')[['model_family','positive_weight','val_f1','temporal_precision','temporal_recall','temporal_f1','temporal_ap']].round(4))
display(Image(filename='figures/ctr_calibration.png'))
display(Image(filename='figures/ctr_feature_importance.png'))""")
code("""# Vowpal Wabbit adapter configuration actually run (project-specific wrapper)
sel = json.loads(open('results/ctr_selected_config.json').read())
print(json.dumps(sel['vw'], indent=2))
print('VW adapter:', 'src/arpeely/vw_adapter.py')""")

md("## 4. Win-price / bid threshold track (Q4)\n"
   "Target: first-price participated rows with observed `feedback_bid` threshold proxy. Methods: global/domain/url-slot empirical quantiles and hierarchical fallback slot→url→domain→global, plus LightGBM quantile regression. Evaluation: coverage at target q, pinball loss, per-URL-slot coverage and inner-dev cold-start domains. A five-seed development-only check below tests support shrinkage and a calibration multiplier; the protected holdout is not used.")
code("""fp = price.fp_threshold_rows(df)
fp_tr, fp_va, fp_te = fp[fp.split=='dev_train'], fp[fp.split=='dev_val'], fp[fp.split=='dev_temporal']
q = 0.8
def fit_emp(frame):
    return {
      'global': {'global': float(frame.feedback_bid.quantile(q)), 'lookup': {}, 'q': q},
      'domain': price.fit_group_quantiles(frame, ['domain'], q, 20),
      'url_slot': price.fit_group_quantiles(frame, ['url','ad_slot'], q, 20),
      'url': price.fit_group_quantiles(frame, ['url'], q, 20),
    }
emp = fit_emp(fp_tr)
rows = []
for name, bid in {
  'global_q80': np.full(len(fp_te), emp['global']['global']),
  'domain_q80': price.predict_group_quantile(fp_te, emp['domain'], ['domain']),
  'url_slot_q80': price.predict_group_quantile(fp_te, emp['url_slot'], ['url','ad_slot']),
  'hierarchical_q80': price.hierarchical_predict(fp_te, emp, q),
}.items():
    rows.append({'method': name, **price.quantile_metrics(fp_te.feedback_bid.to_numpy(), bid, q)})
display(pd.DataFrame(rows).round(4))
main_res = pd.read_csv('results/win_price_quantile_results.csv')
display(main_res[(main_res['q']==0.8)&(main_res['split']=='temporal')][['method','coverage','coverage_gap','pinball_loss','mean_bid']].round(4))
display(pd.read_csv('results/win_price_cold_start.csv').round(4))
ps = json.loads(open('results/win_price_per_slot_coverage.json').read())['hierarchical_q']
print({k: ps[k] for k in ['n_supported_slots','supported_coverage','supported_per_slot_abs_gap_mean','sparse_rows','sparse_coverage']})""")
code("""# Quantile calibration over the q grid (saved temporal results): coverage should track target q.
qgrid = main_res[main_res.split == 'temporal'][main_res.method.isin(['hierarchical_q', 'lightgbm_quantile_q'])]
display(qgrid.pivot(index='q', columns='method', values=['coverage', 'pinball_loss']).round(4))""")
code("""# Development-only cold-start robustness check on dev_train (5 domain-holdout seeds).
trd = fp[fp.split == 'dev_train'].copy()
domains = np.array(sorted(trd.domain.unique()))
ms_rows = []
for seed in [42, 43, 44, 45, 46]:
    order = domains.copy(); np.random.default_rng(seed).shuffle(order)
    fit_d = set(order[:round(len(order) * .60)])
    cal_d = set(order[round(len(order) * .60):round(len(order) * .80)])
    test_d = set(order[round(len(order) * .80):])
    fit, cal, test = [trd[trd.domain.isin(d)] for d in (fit_d, cal_d, test_d)]
    g = float(fit.feedback_bid.quantile(q))
    dq = fit.groupby('device_type').feedback_bid.agg(n='size', q80=lambda x: x.quantile(q))
    mult = float(np.quantile(cal.feedback_bid.to_numpy() / g, q, method='higher'))
    def bids(frame):
        cnt = frame.device_type.map(dq['n']).fillna(0).to_numpy()
        seg = frame.device_type.map(dq['q80']).fillna(g).to_numpy()
        w = cnt / (cnt + 100.0)
        return {'global_q80': np.full(len(frame), g),
                'device_shrink_k100': w * seg + (1.0 - w) * g,
                'calibrated_multiplier': np.full(len(frame), g * mult)}
    for split_name, frame in [('cal', cal), ('test', test)]:
        for method, bid in bids(frame).items():
            ms_rows.append({'seed': seed, 'split': split_name, 'method': method,
                            **price.quantile_metrics(frame.feedback_bid.to_numpy(), bid, q)})
ms = pd.DataFrame(ms_rows)
ms_summary = ms[ms.split == 'test'].groupby('method').agg(
    coverage_mean=('coverage', 'mean'), coverage_min=('coverage', 'min'), coverage_max=('coverage', 'max'),
    gap_mean=('coverage_gap', 'mean'), pinball_mean=('pinball_loss', 'mean'), mean_bid=('mean_bid', 'mean'))
print('q=0.8 fit on 60% dev_train domains, multiplier calibrated on 20%, tested on 20% unseen domains (5 seeds):')
display(ms_summary.round(4))""")
md("**Cold-start readout.** Across five unseen-domain samples, global q80 averages near the 0.80 target but has a wide per-seed range; device-type shrinkage does not remove that spread. A multiplier calibrated on held-out seen domains lifts average coverage at the cost of worse pinball loss and still varies by domain draw. None of these is a reliable fix. Operationally, treat unseen or low-support inventory as a separate policy: use a conservative buffer or lower nominal quantile, or decline to bid when support is insufficient; verify coverage on fresh data.")

md("## 4b. Development-only challenger: segment calibration, thresholds, Q3 ablation, shrunk price\n"
   "These challenger results use development splits only (`split != protected_test`) and do not modify frozen finalists or protected artifacts. Calibration is fit on dev_val with 4h recency weights; thresholds are selected on dev_val; dev_temporal is confirmation. Price config is selected on dev_val. Read from `results/assignment_summary.json` (single source) and `results/challenger_metrics.json`.")
code("""summary = json.loads(open('results/assignment_summary.json').read())
ch = json.loads(open('results/challenger_metrics.json').read())
ctr_rows = [
    {'state': 'raw_blend_dev_temporal', **summary['q2_ctr']['dev_temporal_raw_blend']},
    {'state': 'calibrated_blend_dev_temporal', **summary['q2_ctr']['dev_temporal_calibrated_blend']},
]
display(pd.DataFrame(ctr_rows).round(4))
print('selected thresholds:', {k: round(v, 4) if isinstance(v, float) else v for k, v in summary['q2_ctr']['dev_thresholds'].items()})
display(pd.DataFrame(summary['q2_ctr']['dev_segment_policy_temporal']).T.round(4))
print('paired blend-LR AP diff:', {k: round(v, 4) if isinstance(v, float) else v for k, v in summary['q2_ctr']['dev_paired_bootstrap_blend_minus_lr'].items()})
print('penalized dev composite:', round(summary['q2_ctr']['dev_penalized_composite'], 4))
print('dev hard gates:', summary['hard_gates_dev'])
q3 = summary['q3_user_history']
display(pd.DataFrame(q3['dev_temporal_models']).T.round(4))
print('Q3 no-Shopping ablation AP lift (minus_shopping - context_only):',
      {k: round(v, 4) if isinstance(v, float) else v for k, v in q3['no_shopping_ablation_lift'].items()})
q4c = summary['q4_win_price']['dev_temporal_challenger']
print('Q4 challenger config:', q4c['config'], '| rule:', q4c['selection_rule'])
display(pd.DataFrame([q4c['metrics']]).round(4))
print('Q4 challenger per-slot temporal:', {k: round(v, 4) if isinstance(v, float) else v for k, v in q4c['per_slot'].items()})
display(pd.DataFrame(summary['q4_win_price']['inner_dev_unseen_domain_5seed']).T.round(4))""")
md("**Challenger readout.** Development-only segment calibration plus a Non-Shopping threshold restores rare-segment recall (0.268) while keeping overall ECE 0.0063 and Shopping ECE 0.0199 on dev_temporal; overall F1 trades down to 0.615 from 0.704 at the single global threshold. The shrunk price hierarchy reaches 80.08% pooled dev-temporal coverage (pinball 1.456) but still collapses to global on unseen inner-dev domains, where 5-seed coverage remains unstable. Protected results below are the original Stage 11 artifacts and remain unchanged; a separate user-authorized post-hoc challenger revalidation is summarized in the standalone snapshot and is not used for tuning.")

md("## 5. Expected-profit simulation joining CTR and win-price (Q3/Q4 decision value)\n"
   "Simulation only. Unit convention: `bid`/`feedback_bid` are CPM USD per 1,000 impressions; `p_click` is probability per won impression; `R` is USD per click. Per-row expected surplus is `win × (p_click × R − bid/1000)` USD, reported per 1,000 rows as `1000 × mean(...)`. The earlier replay accidentally multiplied both gross and spend by 1,000 before scaling (1000× error); `scripts/correct_protected_profit.py` exactly corrects the preserved protected aggregates via deterministic scaling, leaving predictions/policies untouched. Break-even click value = spend / expected clicks; at R=$1/click it is only ~$0.01–$0.08 depending on policy, so profitability claims are scenario-sensitive. Development aggregates are corrected deterministically from preserved predictions (`scripts/correct_dev_profit.py`); the original unscaled aggregate is kept in `results/legacy/profit_simulation_original_units.csv`.")
code("""prof = pd.read_csv('results/profit_simulation.csv')
display(prof[['revenue_per_click','policy','sim_win_rate','spend_per_1000','gross_revenue_per_1000','net_surplus_per_1000','roi']].round(2).sort_values(['revenue_per_click','net_surplus_per_1000'], ascending=[True,False]).head(18))
print(json.loads(open('results/profit_policy_config.json').read())['notes'])
display(Image(filename='figures/profit_economics.png'))
pol = pd.read_csv('results/policy_replay_summary.csv')
display(pol[pol.revenue_per_click == 1.0][['policy','sim_win_rate','net_surplus_per_1000','net_surplus_per_1000_all_requests_if_scaled','breakeven_revenue_per_click','roi']].round(4))
print(json.loads(open('results/policy_replay_diagnostics.json').read())['online_exploration_proposal'])""")
md("## 5b. Shopping, feature-selection, evaluation, pricing, policy and production audits\n"
   "Development-only audits (`scripts/extended_shopping_feature_audit.py`, `extended_evaluation_policy_audit.py`, `extended_pricing_audit.py`, `business_value_audit.py`, `production_benchmark.py`) address Shopping provenance/ablations, LR selection limits, warm/cold/temporal validation, calibration after refit, pricing support uncertainty and monotonicity, policy-replay selection bias, and local production costs. Results are embedded in the standalone snapshot and summarized below.")
code("""audit = json.loads(open('results/shopping_feature_audit.json').read())
display(pd.read_csv('results/shopping_ablation_models.csv')[['model','temporal_ap','temporal_ece','shopping_ap','shopping_ece','nonshopping_ap']].round(4))
print('Shopping provenance:', {k: audit['provenance_audit'][k] for k in ['shopping_vs_nonshopping_ctr_dev','hours_shopping_higher','hours_total','domains_mixed']})
print('Group ablation deltas (AP/logloss vs combined):')
display(pd.read_csv('results/feature_group_ablation.csv')[['group_dropped','delta_ap_vs_combined','delta_log_loss_vs_combined','temporal_ece']].round(4))
print('Smoothing:', pd.read_csv('results/history_ctr_smoothing.csv')[['smoothing','temporal_ap','temporal_log_loss','temporal_ece']].round(4).to_dict('records'))
print('Split stability:', audit['feature_selection']['split_stability'])
display(pd.read_csv('results/validation_regimes.csv')[['regime','seed','n','ap','log_loss','ece']].round(4))
print('Calibration after refit:', json.loads(open('results/calibration_refit_check.json').read())['interpretation'])
display(pd.read_csv('results/pricing_support_bins.csv').query("method == 'hierarchical_q80'")[['support_type','support_bin','n','coverage','pinball_loss']].round(4))
display(pd.read_csv('results/pricing_slot_uncertainty.csv').query("method == 'hierarchical_q80'")[['slot_train_support_bin','n_slots','pooled_coverage','mean_per_slot_coverage','sd_per_slot_coverage','mean_binomial_se']].round(4))
print('Quantile monotonicity violations:', pd.read_csv('results/pricing_quantile_monotonicity.csv').groupby('method')['violation_fraction_high_lt_low'].max().round(4).to_dict())
print('Policy replay R1 break-even click value:', pd.read_csv('results/policy_replay_summary.csv').query('revenue_per_click == 1.0').set_index('policy')['breakeven_revenue_per_click'].round(4).to_dict())
display(pd.read_csv('results/business_calibration_expected_clicks.csv').round(4))
display(pd.read_csv('results/production_benchmark.csv')[['model','task','median_latency_s','throughput_rows_per_s','peak_traced_memory_mb','model_size_mb']].round(4))
print('business semantics gate:', json.loads(open('results/business_semantics_check.json').read()))
print('R1 threshold reassessment top:', pd.read_csv('results/business_threshold_reassessment.csv').query('revenue_per_click == 1.0').sort_values('net_surplus_per_1000').tail(5).to_dict('records'))
print('policy replay selection:', json.loads(open('results/policy_replay_diagnostics.json').read())['selection'])
print('pricing auction mechanics:', json.loads(open('results/pricing_uncertainty_monotonicity.json').read())['auction_mechanics'])
print('pricing slot uncertainty (hier):', pd.read_csv('results/pricing_slot_uncertainty.csv').query("method == 'hierarchical_q80'")[['slot_train_support_bin','n_slots','pooled_coverage','sd_per_slot_coverage','mean_binomial_se']].round(4).to_dict('records'))
print('interest category CTR top:', pd.read_csv('results/interest_category_ctr.csv').sort_values('dev_ctr_present', ascending=False).head(5).round(4).to_dict('records'))
print('feature interaction test:', json.loads(open('results/shopping_feature_audit.json').read())['feature_selection']['lr_interaction_test'])
print('interest_count identity:', json.loads(open('results/shopping_feature_audit.json').read())['feature_selection']['interest_count_identity_note'])
print('validation regimes:', json.loads(open('results/validation_regime_summary.json').read())['regimes'])""")

md("## 6. Bonus — multi-bidder ecosystem design\n"
   "Full design: `docs/bonus_ecosystem.md` (design only; no budget/propensity/revenue logs in data). Components: **shared point-in-time feature service** with versioned features and fallback/no-bid on stale or unverified fields; **bidder specialists** (CTR, value/ROI, win-price quantile with uncertainty, cold-start fallback, no-bid) returning candidate bids to a **single router/arbiter**; **arbiter** enforcing one eligible bid per auction, duplicate suppression, reserve/floor checks, expected-surplus objective, first-price vs second-price paths, and budget/pacing shadow price; **budget/pacing controller** with atomic reservation ledger, probabilistic throttling and per-campaign caps; **exploration controller** with stratified randomized/shadow policies, logged propensities, IPS/SNIPS/doubly-robust OPE, overlap/ESS checks, switchback when interference couples requests; **logging schema** for decision context, candidate bids, propensity, model/feature versions, auction outcome and delayed labels; **monitoring** of calibration by segment/support, coverage, spend/ROI, latency, drift and propensity balance; **rollback** via version pinning, canary/shadow→5%→staged ramp, guardrail alerts, kill switch to incumbent/no-bid and replayable logs. Failure modes and mitigations are tabulated in the design doc.")

md("## 7. Key findings, limitations and recommendations\n"
   "**Headline:** On this one-day sample, CTR is mainly a Shopping-interest signal, while Q4 is an inventory-support problem: empirical quantiles hit the coverage target on supported inventory and collapse to the global threshold on unseen domains. The profit numbers are a scenario model of that trade-off, not a production forecast.\n\n"
   "- Shopping segment is extreme (dev CTR ~53% vs ~1.1% Non-Shopping; 89.8% of clicks) and dominates CTR; provenance is unverified. A Shopping-only LR reaches temporal AP ~0.51, and ablation without Shopping drops the combined LR temporal AP ~0.70→0.41, so verify availability/provenance before production. In the no-Shopping ablation, user-history/non-Shopping interest features still add positive temporal AP lift (+0.180, bootstrap CI 0.144–0.216) versus context-only.\n"
   "- Combined LR/CatBoost/VW models reach temporal ROC-AUC ~0.95, AP ~0.70–0.73; blend best validation log loss. Raw calibration is good overall but Shopping miscalibrated (ECE 0.059). Dev-only challenger: per-segment recency-weighted isotonic + segment threshold gives overall ECE 0.0063, Shopping ECE 0.0199, AP 0.7247, Non-Shopping recall 0.268 (F1 trade-off 0.615 vs 0.704 global).\n"
   "- **Baseline choice:** start with LR, not the blend. On protected data LR has slightly higher AP (0.6912 vs 0.6889) and better ECE (0.0054 vs 0.0073), while the AP difference is statistically unresolved; LR also has one model, lower latency and less drift surface. Add the blend only if fresh data shows a stable log-loss or calibration gain.\n"
   "- Shared models beat separate Shopping/Non-Shopping specialists on the rare Non-Shopping segment; class weighting improves F1 at selected threshold for LR but not ranking.\n"
   "- Q4: hierarchical empirical quantiles hit ~80% temporal coverage with pinball ~1.59; a dev-only support-shrunk hierarchy (min_support 5, k 5) reaches 80.08% pooled temporal coverage with pinball 1.456 and per-slot coverage ~0.797 (mean abs gap 0.082). LightGBM quantile has lower pinball (~1.49) but undercovers (~0.75/0.78); cold-start unseen domains undercover (~0.67–0.70) and shrinkage/multiplier checks show unstable coverage across domain draws. Frozen protected coverage stays 0.7659 (hierarchical/global) and 0.7398 (LightGBM).\n"
   "- **Profit replay (corrected):** fixed CPM/USD unit error (`replay_profit` was 1000× too large). Corrected dev R=$1 from preserved predictions: global q80 $42.47, hierarchy $42.00, LightGBM $40.51, fixed 2.0 $33.73, fixed 1.0 $21.55, value-aware grid $46.94 per 1,000 rows. Corrected protected R=$1 (deterministic from frozen aggregates; originals hash-pinned): global/hier $46.06, LightGBM $42.65, fixed 1.0 $22.43, fixed 2.0 $36.69. Break-even click value is $0.0117–$0.0819, so R=$1 profit is scenario-dependent, not measured. Policy replay uses only 50.1% of temporal requests (first-price participated rows) and compares against a censored threshold proxy; no causal claim.\n"
   "- **Audits:** Shopping provenance is suspicious (~50× CTR in 24/24 hours and inside 535 mixed domains; ablation models in §5b); LR dropping only `cat_shopping` is invalid because `interest_count = sum(cat_*)` lets LR reconstruct it linearly — dropping both collapses temporal AP to 0.408. Conditional calibration cuts Shopping ECE on temporal from 0.062 to 0.020; adding explicit LR interactions does not improve AP/log loss. Warm/cold/temporal regimes differ (cold unseen-domain AP 0.656), and applying a stale isotonic calibrator after refit hurts ECE (0.0050→0.0108). Expected clicks are biased low ~7–14% raw; F1 thresholds are not economic thresholds (break-even click probability = bid/(1000R)). Price support bins expose severe sparse/domain cold-start gaps, and the multi-q LightGBM audit refit violates monotonicity on 4.5–9.5% of rows; hierarchical empirical quantiles are monotone. Local throughput/memory benchmark (no deployment) shows LR fastest CTR model and hierarchical price fastest; VW subprocess adapter is ~2.6k rows/s. Bonus design extended in `docs/bonus_ecosystem.md`.\n"
   "- **MDLC missed-error review:** independent verification checked code-to-summary consistency, not units/economic bounds. Added `scripts/verify_business_semantics.py`, dimensional/bounds tests, corrected protected artifact protocol, and reusable plugin gate recommendations in `docs/mdlc_missed_error_review.md`.\n"
   "- Limitations: one-day data, no revenue/creative/fee/propensity logs, structural missingness, 46% zero-cookie-age anomaly, Non-Shopping rare positives, original protected test scored once in Stage 11 and summarized below without rerunning. Dev-only domain-shift diagnostics show protected Q2 Shopping ECE ≤0.02 and Q4 coverage near 0.80 remain unmet for dev-selected candidates (`results/domain_shift_diagnostics.json`); fresh unseen-domain data is required.")

md("## 8. Frozen protected-test summary (saved Stage 11 artifacts; no live protected rescoring)\n"
   "The 20% unseen-domain holdout was scored once after human approval. These tables read the saved outputs only; the notebook does not load protected rows or refit models. Protected profit shown here is the exact deterministic unit correction (`protected_profit_simulation_corrected.csv`); the original erroneous aggregate remains hash-pinned untouched. A separate user-authorized post-hoc revalidation of the development challenger is recorded in `results/protected_challenger_metrics.json` and summarized in the standalone snapshot above; original Stage 11 artifacts remain unchanged.")
code("""pc = pd.read_csv('results/protected_ctr_metrics.csv')
pp = pd.read_csv('results/protected_price_metrics.csv')
pseg = pd.read_csv('results/protected_ctr_segment_metrics.csv')
prof_p = pd.read_csv('results/protected_profit_simulation_corrected.csv')
pi = json.loads(open('results/protected_integrity.json').read())
pb = json.loads(open('results/protected_ctr_domain_bootstrap.json').read())
print('protected profile:', {k: pi['profile'][k] for k in ['rows', 'bidded', 'wins', 'clicks']})
print('artifact hash matches:', sum(v['match'] for v in pi['artifact_hashes'].values()), '/', len(pi['artifact_hashes']))
display(pc[['model', 'n', 'positives', 'roc_auc', 'ap', 'log_loss', 'ece', 'precision', 'recall', 'f1']].round(4))
display(pp[['method', 'n', 'coverage', 'coverage_gap', 'pinball_loss', 'mean_bid']].round(4))
display(prof_p[prof_p.revenue_per_click == 1.0][['policy', 'sim_win_rate', 'net_surplus_per_1000', 'roi']].round(4))
display(pseg[pseg.model == 'blend_lr_cat'][['segment', 'wins', 'clicks', 'prevalence', 'ap', 'ece', 'recall', 'fn']].round(4))
print('blend AP 95% domain-bootstrap CI:', tuple(round(x, 4) for x in [pb['blend']['ap']['lo'], pb['blend']['ap']['hi']]))
print('paired blend-CatBoost AP CI:', tuple(round(x, 4) for x in [pb['paired']['blend_minus_catboost']['ap']['lo'], pb['paired']['blend_minus_catboost']['ap']['hi']]))
slot_p = json.loads(open('results/protected_price_per_slot.json').read())['global_q80']
print('supported slots:', slot_p['n_supported_slots'], 'mean abs per-slot gap:', round(slot_p['supported_per_slot_abs_gap_mean'], 4), 'slots within 0.05:', slot_p['supported_slots_within_0_05'])""")
md("**Decision: offline analysis complete; production use requires fresh-data validation.** CTR ranking transfers, but frozen global thresholds miss all Non-Shopping clicks, Shopping calibration is weak, and price coverage falls on unseen domains. The next steps are segment-specific thresholds and a cold-start price recalibration measured on new data; this single-day holdout is spent.")

# Wrap every live analysis cell so an isolated/standalone run skips repo-bound work cleanly.
for i in range(2, len(cells)):
    if cells[i].cell_type == "code":
        src = cells[i].source
        wrapped = ["if HAS_REPO:"] + [("    " + ln if ln.strip() else "") for ln in src.splitlines()] + [
            "else:", "    print('Live computation skipped (repo data not found); embedded summary snapshot is above.')"]
        cells[i].source = "\n".join(wrapped)

summary_json_text = (ROOT / "results" / "assignment_summary.json").read_text()
static_md = nbf.v4.new_markdown_cell(
    "## 0. Standalone summary snapshot (embedded; needs no repo files)\n"
    "This cell embeds the single-source `results/assignment_summary.json` payload (metrics, tables and figure images). "
    "All live analysis cells below run when the notebook is opened inside the project repository; otherwise they skip cleanly and this snapshot remains inspectable."
)
static_code = nbf.v4.new_code_cell(
    "EMBEDDED_SUMMARY = json.loads(" + repr(summary_json_text) + ")\n"
    "es = EMBEDDED_SUMMARY\n"
    "print('Q1 split counts:', es['q1_dataset']['split_counts'])\n"
    "print('Q1 dev funnel:', es['q1_dataset']['dev_funnel'])\n"
    "print('Q2 dev calibrated:', {k: round(v, 4) if isinstance(v, float) else v for k, v in es['q2_ctr']['dev_temporal_calibrated_blend'].items()})\n"
    "print('Q2 dev segment policy:', {k: round(v, 4) if isinstance(v, float) else v for k, v in es['q2_ctr']['dev_segment_policy_temporal']['overall'].items()})\n"
    "print('Q2 dev hard gates:', es['hard_gates_dev'])\n"
    "print('Q2 protected saved:', {k: es['q2_ctr']['protected_saved'][k] for k in ['lr_ap', 'lr_ece', 'blend_ap', 'blend_ece', 'blend_shopping_ece', 'blend_nonshopping_recall']})\n"
    "print('Q2 protected challenger:', {k: es['protected_challenger_revalidation']['ctr']['calibrated_blend'][k] for k in ['ap', 'ece', 'ece_shopping', 'ece_nonshopping']})\n"
    "print('Q2 protected challenger gates:', es['protected_challenger_revalidation']['gates'])\n"
    "print('Q3 dev no-Shopping ablation lift:', {k: round(v, 4) if isinstance(v, float) else v for k, v in es['q3_user_history']['no_shopping_ablation_lift'].items()})\n"
    "print('Q3 protected no-Shopping lift:', {k: round(v, 4) if isinstance(v, float) else v for k, v in es['protected_challenger_revalidation']['q3_no_shopping_ablation']['models'].items()})\n"
    "print('Q4 dev challenger temporal:', {k: round(v, 4) if isinstance(v, float) else v for k, v in es['q4_win_price']['dev_temporal_challenger']['metrics'].items()})\n"
    "print('Q4 protected saved:', es['q4_win_price']['protected_saved'])\n"
    "print('Q4 protected challenger:', es['protected_challenger_revalidation']['q4']['shrunk_hierarchy_min_support5_k5_trainval'])\n"
    "print('Profit dev R1 (corrected):', [(r['policy'], r['net_surplus_per_1000']) for r in es['profit_replay']['dev_R1'][:4]])\n"
    "print('Profit protected R1 corrected:', [(r['policy'], r['net_surplus_per_1000']) for r in es['profit_replay']['protected_R1_corrected']])\n"
    "print('Validation regimes:', {k: {m: round(v[m], 4) for m in ['ap','log_loss','ece'] if v.get(m) is not None} for k, v in es['evaluation_audit']['regimes']['regimes'].items()})\n"
    "print('Pricing mechanics:', es['pricing_diagnostics']['auction_mechanics']['first_price_threshold_agreement_with_win'])\n"
    "print('Policy R1 break-even:', {r['policy']: round(r['breakeven_revenue_per_click'], 4) for r in es['policy_replay']['R1_summary']})\n"
    "print('Prod benchmark throughput:', {r['model']: round(r['throughput_rows_per_s'], 1) for r in es['production_benchmark']['results']})\n"
    "print('embedded tables:', list(es['embedded']['tables']), '| figures:', list(es['embedded']['figures']))\n"
    "import hashlib\n"
    "for t, rows in es['embedded']['tables'].items():\n"
    "    print('\\nTABLE:', t)\n"
    "    display(pd.DataFrame(rows).round(4))\n"
    "for fname, fig in es['embedded']['figures'].items():\n"
    "    raw = base64.b64decode(fig['png_base64'])\n"
    "    assert hashlib.sha256(raw).hexdigest() == fig['sha256'], fname\n"
    "    print('\\nFIGURE:', fig['path'], 'sha256:', fig['sha256'])\n"
    "    display(Image(data=raw))"
)
cells[2:2] = [static_md, static_code]

nb.cells = cells
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata.language_info = {"name": "python", "version": "3.12"}

client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
client.execute()
nbf.write(nb, OUT)
print("wrote", OUT, "cells", len(nb.cells))
