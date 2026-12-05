SLUG = "explanations_and_false_positives"
OBJECTIVES = [
    "explain a single alert with counterfactual attributions",
    "compute DIFFI-style path attributions from a from-scratch forest and compare them",
    "aggregate attributions over false positives to find what is wrong with the features",
    "use leave-one-feature-out ablation to confirm the diagnosis",
]
PAPER = ("whitepaper §6.3 (ablations), §6.5 (explaining alerts); Carletti et al. 2020 (DIFFI), Arcudi et al. 2023 (ExIFFI). "
         "Code: `course/explain.py`.")

CELLS = [
("md", r"""
## 1. Score the payments and pick alerts

Each alert must come with a reason, and in regulated settings this is required. We fit
scikit-learn's iForest and look at the top 2%.
"""),
("code", r"""
from sklearn.ensemble import IsolationForest
from features import FEATURES
from course.datasets import load_payments
from course.metrics import top_k_mask
from course.explain import counterfactual_attribution, path_attribution, lofo
ev = load_payments(eval_only=True)
X, y = ev[FEATURES].to_numpy(), ev.is_anomaly.to_numpy()
iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=-1).fit(X)
score = lambda Z: -iso.score_samples(Z)
s = score(X)
alerts = np.flatnonzero(top_k_mask(s, int(0.02 * len(s))))
print(f"{len(alerts)} alerts, {y[alerts].mean():.1%} true anomalies, {1 - y[alerts].mean():.1%} false positives")
"""),
("md", r"""
## 2. Counterfactual attribution: "the score is high because of j"

For each alert and each feature j, reset x_j to the population median and measure how far the
score drops. This works with any model and reads naturally.
"""),
("code", r"""
cf = counterfactual_attribution(score, X, alerts, feature_names=FEATURES)
cf["top_feature"] = cf[FEATURES].idxmax(axis=1)
cf["is_anomaly"] = y[alerts]; cf["anomaly_type"] = ev.anomaly_type.to_numpy()[alerts]
one = cf[cf.anomaly_type == "structuring"].index[0]
row = cf.loc[one, FEATURES].astype(float).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(row.index, row.values, color=[ANOMALY if v > 0 else NORMAL for v in row.values], height=0.65)
ax.axvline(0, color=INK2, lw=0.8)
ax.set(xlabel="score drop when feature is reset to median", title=f"Why payment {ev.txn_id[one]} (structuring) was alerted"); plt.show()
ev.loc[one, ["amount_usd", "near_threshold_48h", "distinct_benef_24h", "txn_count_24h", "new_beneficiary"]].to_frame().T
"""),
("md", r"""
## 3. DIFFI-style path attributions

DIFFI (Carletti et al., 2020) asks which features *isolated* the point, and how early. Our
simplified version walks each tree and credits the split feature with imbalance/h(x): a split
high in the tree that cuts x off from most of the sample earns the most. It needs access to the
trees, so we use the from-scratch forest, fitted on a 20k-row sample for speed.
"""),
("code", r"""
from course.iforest import IsolationForestScratch
rng = np.random.default_rng(0)
fit_idx = rng.choice(len(X), 20_000, replace=False)
fs = IsolationForestScratch(n_trees=150, psi=256, seed=0).fit(X[fit_idx])
sub = alerts[:300]
pa = path_attribution(fs, X[sub], feature_names=FEATURES)
agree = (pa.idxmax(axis=1).to_numpy() == cf.loc[sub, "top_feature"].to_numpy()).mean()
print(f"top feature agrees between path attribution and counterfactual for {agree:.0%} of 300 alerts")
fig, ax = plt.subplots(figsize=(9, 3.8))
mean_pa = pa.mean().sort_values(ascending=False)
cf_norm = cf.loc[sub, FEATURES].clip(lower=0); cf_norm = cf_norm.div(cf_norm.sum(1) + 1e-12, axis=0).mean()[mean_pa.index]
xx = np.arange(len(mean_pa))
ax.bar(xx - 0.2, mean_pa.values, 0.4, color=SERIES[0], label="path attribution (DIFFI-style)")
ax.bar(xx + 0.2, cf_norm.values, 0.4, color=SERIES[2], label="counterfactual (normalised)")
ax.set_xticks(xx, mean_pa.index, rotation=45, ha="right"); ax.set(ylabel="mean share of credit", title="Global importance over 300 alerts")
ax.legend(); plt.show()
"""),
("md", r"""
## 4. What drives the false positives?

Group the false-positive alerts by their top counterfactual feature.
"""),
("code", r"""
fp = cf[cf.is_anomaly == 0]
tp = cf[cf.is_anomaly == 1]
tab = pd.DataFrame({"false positives": fp.top_feature.value_counts(), "true positives": tp.top_feature.value_counts()}).fillna(0).astype(int)
tab = tab.sort_values("false positives", ascending=False)
fig, ax = plt.subplots(figsize=(9, 3.8))
xx = np.arange(len(tab))
ax.bar(xx - 0.2, tab["false positives"], 0.4, color=SERIES[0], label="false positives")
ax.bar(xx + 0.2, tab["true positives"], 0.4, color=SERIES[1], label="true positives")
ax.set_xticks(xx, tab.index, rotation=45, ha="right"); ax.set(ylabel="alerts", title="Top attributed feature of each alert")
ax.legend(); plt.show()
share = tab.loc[["new_device", "new_country"], "false positives"].sum() / len(fp)
print(f"new_device + new_country are the top reason for {share:.0%} of {len(fp)} false positives")
"""),
("md", r"""
Novelty flags are cheap to compute and look suspicious, but normal customers produce them all
the time: new phones, holidays, first payments to new suppliers. Each flag gives a normal row an
extra direction in which it is easy to isolate.

## 5. Confirm with leave-one-feature-out
"""),
("code", r"""
fit_score = lambda A: -IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(A).score_samples(A)
delta = lofo(fit_score, ev[FEATURES], y)
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(delta.index[::-1], delta.values[::-1], color=[SERIES[2] if v > 0 else SERIES[1] for v in delta.values[::-1]], height=0.65)
ax.axvline(0, color=INK2, lw=0.8)
ax.set(xlabel="change in AP when the feature is dropped (positive = feature was hurting)", title="Leave-one-feature-out ablation"); plt.show()
"""),
("code", r"""
pruned = [f for f in FEATURES if f not in ("new_device", "new_country")]
from sklearn.metrics import average_precision_score
ap = lambda cols: average_precision_score(y, fit_score(ev[cols].to_numpy()))
pd.Series({"all 15 features": ap(FEATURES), "without new_device, new_country": ap(pruned)}, name="iForest AP").to_frame()
"""),
("md", r"""
The two analyses agree: the novelty flags hurt the unsupervised detector. The whitepaper's
pruned Extended IF reached AP 0.804. Pruning has a cost, though, covered in M07: without
`new_country`, recall on high-risk corridors collapses. A better design keeps novelty as *triage
context* shown to the analyst, or combines it with amount, for example
"new country AND amount above the customer's 90th percentile".

### Key points
* Counterfactual attributions work with any model and are easy to read. Path attributions
  (DIFFI) look inside the trees. The two methods agree on the top feature for only about half
  of the alerts: path attribution spreads credit over every feature split on the way down,
  while the counterfactual credits the feature whose *value* is unusual. Use the
  counterfactual for analyst-facing reasons.
* Aggregate the explanations over false positives: they show which features need fixing.
* Check per-family recall before dropping a feature.
"""),
]
