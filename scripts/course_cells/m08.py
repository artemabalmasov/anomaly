SLUG = "aggregates_rows_to_entities"
OBJECTIVES = [
    "turn rows into groups (customer-days) and describe each group by a profile vector",
    "detect collective anomalies by scoring the groups themselves",
    "compare group-level, case-level (max of row scores) and hybrid alerting at the same workload",
    "choose an aggregation window, and see what happens when it is too short or too long",
    "handle the small-group problem",
]
PAPER = ("whitepaper §4.2 (structuring, velocity), §6.6 (case-level alerting), §7 (deployment). "
         "Background: group anomaly detection (Muandet & Schölkopf 2013; Xiong et al. 2011). "
         "Code: `course/aggregates.py::group_profile`.")

CELLS = [
("md", r"""
## 1. Why aggregate?

Structuring is eight payments of about $9,500 to new beneficiaries within two days. Each row is
unremarkable. What is anomalous is a property of the **set**: its count, its total, how many
amounts sit just under the $10k reporting threshold, how many distinct beneficiaries it reaches.
Row-level detectors only see these through hand-built rolling features (`near_threshold_48h`,
`txn_count_24h`). A **group-level** detector makes the set the unit of analysis.

| level | unit | example statistics |
|---|---|---|
| row | payment | amount, hour, FX deviation |
| entity × window | customer-day, merchant-week | count, total, CV, share near threshold, distinct beneficiaries |
| segment × time | corridor-day | volume, value, mix (M09 to M11) |
"""),
("code", r"""
from features import FEATURES
from course.datasets import load_payments
from course.aggregates import group_profile
df = load_payments()
ev = df[df.in_eval_window].reset_index(drop=True)
ev["day"] = ev.timestamp.dt.floor("D")
prof = group_profile(ev, ["customer_id", "day"], "amount_usd", threshold=10_000, extra={
    "distinct_benef": ("beneficiary_id", "nunique"),
    "distinct_countries": ("receiver_country", "nunique"),
    "new_benef_share": ("new_beneficiary", "mean"),
    "night_share": ("is_night_local", "mean"),
    "max_fx_dev": ("fx_deviation", "max"),
    "max_risk": ("receiver_risk", "max"),
    "max_amount_z": ("amount_z_cust", "max"),
})
lab = ev.groupby(["customer_id", "day"]).agg(is_anom=("is_anomaly", "max"),
        family=("anomaly_type", lambda s: next((t for t in s if t != "normal"), "normal")))
prof = prof.join(lab)
print(f"{len(ev):,} payments -> {len(prof):,} customer-days; {prof.is_anom.mean():.2%} contain an anomaly")
prof.groupby("family")[["n", "cv", "share_near_threshold", "distinct_benef", "log_total"]].median().round(2)
"""),
("code", r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
norm, st, vb = prof[prof.family == "normal"], prof[prof.family == "structuring"], prof[prof.family == "velocity_burst"]
j = np.random.default_rng(0).normal(0, 0.12, len(norm))
ax[0].scatter(norm.n + j, norm.share_near_threshold, s=4, c=NORMAL, alpha=0.3, label="normal days")
ax[0].scatter(st.n, st.share_near_threshold, s=26, c=ANOMALY, label="structuring days", edgecolors="white")
ax[0].scatter(vb.n, vb.share_near_threshold, s=26, c=SERIES[2], label="velocity-burst days", edgecolors="white")
ax[0].set(xscale="log", xlabel="payments in the customer-day (log)", ylabel="share in [$8k, $10k)", title="Collective signatures in a 2-D group profile")
ax[0].legend()
ax[1].scatter(norm.n + j, norm.cv, s=4, c=NORMAL, alpha=0.3, label="normal days")
ax[1].scatter(st.n, st.cv, s=26, c=ANOMALY, label="structuring days", edgecolors="white")
ax[1].set(xscale="log", xlabel="payments in the customer-day (log)", ylabel="coefficient of variation", title="Structuring: many similar amounts (low CV)")
ax[1].legend(); plt.show()
"""),
("md", r"""
## 2. Scoring the groups

We fit Extended IF on the 14-dimensional customer-day profiles and compare three ways of filling
the same **1,756 alert slots** (one slot = one customer-day):

* **case-level**: max of row-level Extended IF scores per customer-day (M07), using all 15 features;
* **case-level, no window features**: the same, without the five rolling-window features
  (`txn_count_1h`, `txn_count_24h`, `log_sum_usd_24h`, `distinct_benef_24h`, `near_threshold_48h`).
  This is a row model with no aggregation at all;
* **group-level**: Extended IF on the group profiles;
* **hybrid**: max-rank of the group score and the no-window case score.
"""),
("code", r"""
from isotree import IsolationForest as IsoTree
from course.fusion import max_rank, top_case_flags
from course.metrics import event_recall_from_flags
cols = [c for c in prof.columns if c not in ("is_anom", "family")]
G = prof[cols].to_numpy()
iso = lambda: IsoTree(ndim=3, sample_size=256, ntrees=300, missing_action="fail", random_seed=0, nthreads=-1)
prof["group_score"] = iso().fit(G).predict(G)
row_score = iso().fit(ev[FEATURES].to_numpy()).predict(ev[FEATURES].to_numpy())
prof["case_score"] = pd.Series(row_score).groupby([ev.customer_id, ev.day]).max().reindex(prof.index).to_numpy()
WINDOW = ["txn_count_1h", "txn_count_24h", "log_sum_usd_24h", "distinct_benef_24h", "near_threshold_48h"]
POINT = [f for f in FEATURES if f not in WINDOW]
row_nowin = iso().fit(ev[POINT].to_numpy()).predict(ev[POINT].to_numpy())
prof["case_nowin"] = pd.Series(row_nowin).groupby([ev.customer_id, ev.day]).max().reindex(prof.index).to_numpy()
prof["hybrid"] = max_rank(prof.group_score, prof.case_nowin)

K = int(round(0.02 * len(ev)))
key = ev.customer_id + "|" + ev.day.astype(str)
pkey = pd.Series(prof.index.get_level_values(0) + "|" + prof.index.get_level_values(1).astype(str))
res = {}
for name in ["case_score", "case_nowin", "group_score", "hybrid"]:
    top = set(pkey[np.argsort(-prof[name].to_numpy())[:K]])
    res[name] = event_recall_from_flags(ev.event_id, key.isin(top), ev.anomaly_type)
res = pd.DataFrame(res).rename(columns={"case_score": "case, 15 row features", "case_nowin": "case, no window features",
                                       "group_score": "group profile EIF", "hybrid": "hybrid: group + no-window case"})
res.loc["macro mean"] = res.mean()
res.round(2)
"""),
("code", r"""
fig, ax = plt.subplots(figsize=(10, 4))
r = res.drop("macro mean")
xx = np.arange(len(r))
for i, c in enumerate(r.columns):
    ax.bar(xx + (i - 1.5) * 0.2, r[c], 0.2, color=SERIES[i], label=f"{c}  (macro {res.loc['macro mean', c]:.2f})")
ax.set_xticks(xx, r.index, rotation=15); ax.set(ylim=(0, 1.05), ylabel="event recall, 1,756 customer-day alerts", title="Row-derived vs group-derived alerts")
ax.legend(loc="lower left", fontsize=8); plt.show()
"""),
("md", r"""
Read the columns from left to right:

1. **Row features without windows** miss the collective families: structuring and velocity
   recall drop.
2. **Group profiles** recover them, because the group *is* the window. On their own, though, they
   lose row-level detail such as FX and corridor novelty, so they are worse on those families.
3. **Rolling-window row features** (`near_threshold_48h` and similar) are aggregation too, built
   into each row. That is why the full 15-feature model is already strong on collective families
   in this dataset.

The two routes to the same signal are rolling aggregates on rows and group profiles. Use rolling
features when a few known patterns matter (threshold avoidance, bursts). Use group profiles when
you want the detector to find set-level oddities you did not anticipate. In production, **score
rows and groups, and fuse at the case level.**

Note also that most customer-days hold a single payment (median n = 1), so the group profile of
a typical day is just one row. Group-level detection pays off for entities with volume.

## 3. Choosing the window

How long should the window for "payments near the threshold" be? We count each customer's
payments in [$8k, $10k) over trailing windows from 1 hour to 30 days and measure how well that
single feature separates structuring rows from normal rows.
"""),
("code", r"""
from sklearn.metrics import average_precision_score
d = df.sort_values(["customer_id", "timestamp"]).copy()
d["_near"] = d.amount_usd.between(8_000, 10_000, inclusive="left").astype(float)
idx = d.set_index("timestamp").groupby("customer_id", sort=False)["_near"]
wins = ["1h", "6h", "24h", "48h", "7D", "30D"]
for w in wins:
    d[f"near_{w}"] = idx.rolling(w).sum().to_numpy()
de = d[d.in_eval_window]
mask = de.anomaly_type.isin(["normal", "structuring"])
yy = (de.anomaly_type[mask] == "structuring").astype(int)
ap = pd.Series({w: average_precision_score(yy, de.loc[mask, f"near_{w}"] + 1e-6 * de.loc[mask, "amount_usd"]) for w in wins})
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(range(len(wins)), ap.values, "o-", color=SERIES[0])
ax.set_xticks(range(len(wins)), wins); ax.set(xlabel="trailing window", ylabel="AP (structuring vs normal)", title="Too short splits the pattern; too long dilutes it")
plt.show(); ap.round(3).to_frame("AP").T
"""),
("md", r"""
A window much shorter than the pattern (structuring is planted over about 48 hours) sees only a
piece of it. A much longer one adds months of a corporate customer's legitimate $8-10k invoices.
Match the window to the **time scale of the behaviour**, and when in doubt compute several
windows and let the detector use them.

## 4. Group size dominates the score

Groups differ in size, and size interferes in two ways. Statistics from **small** groups are noisy:
a CV from two payments, or "100% near the threshold" from one payment. And **rare sizes** look
anomalous in themselves. Here most customer-days hold a single payment, so any busy day is easy
to isolate.
"""),
("code", r"""
nb = pd.cut(prof.n, [0, 1, 2, 4, 8, 1000], labels=["1", "2", "3-4", "5-8", "9+"])
normal = prof.family == "normal"
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
cats = [b for b in nb.cat.categories if (normal & (nb == b)).any()]
data = [prof.loc[normal & (nb == b), "group_score"] for b in cats]
ax[0].boxplot(data, tick_labels=cats, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#cce3fd", color=INK2), medianprops=dict(color=INK2))
ax[0].set(xlabel="payments in the customer-day", ylabel="group EIF score (normal days only)", title="Normal busy days score high")
share_top = prof.assign(nb=nb).loc[normal].groupby("nb", observed=True).apply(lambda g: (g.group_score > prof.group_score.quantile(0.98)).mean())
ax[1].bar(share_top.index.astype(str), share_top.values, color=NORMAL, width=0.6)
ax[1].set(xlabel="payments in the customer-day", ylabel="share of normal days in top 2%", title="Where the false alerts come from"); plt.show()
"""),
("md", r"""
Almost every normal day with 5 or more payments lands in the top 2%. The detector has learned
"busy is rare", which is true but not useful. We try two remedies:

* **stratify**: rank each group only against groups of a similar size;
* **own-history baseline**: replace absolute size and total with size and total *relative to
  the same customer's typical active day* in the burn-in period. Fifteen payments are routine
  for a payroll account and alarming for a retail sender.
"""),
("code", r"""
df["day"] = df.timestamp.dt.floor("D")
burn = df[~df.in_eval_window]
daily = burn.groupby(["customer_id", "day"]).amount_usd.agg(["size", "sum"])
own_n, own_tot = daily["size"].groupby("customer_id").mean(), daily["sum"].groupby("customer_id").median()
cid = prof.index.get_level_values(0)
prof["log_n_vs_own"] = np.log((prof.n.to_numpy() + 1) / (own_n.reindex(cid).fillna(1).to_numpy() + 1))
prof["log_total_vs_own"] = prof.log_total.to_numpy() - np.log1p(own_tot.reindex(cid).fillna(own_tot.median()).to_numpy())
own_cols = [c for c in cols if c not in ("n", "log_total")] + ["log_n_vs_own", "log_total_vs_own"]
prof["group_own"] = iso().fit(prof[own_cols].to_numpy()).predict(prof[own_cols].to_numpy())
prof["size_bucket"] = nb.astype(str)
prof["group_strat"] = prof.groupby("size_bucket").group_score.rank(pct=True)
for g in ["group_strat", "group_own"]:
    prof[f"hybrid_{g}"] = max_rank(prof[g], prof.case_nowin)
res2 = {}
for name in ["group_score", "group_strat", "group_own", "hybrid", "hybrid_group_strat", "hybrid_group_own"]:
    top = set(pkey[np.argsort(-prof[name].to_numpy(), kind="stable")[:K]])
    res2[name] = event_recall_from_flags(ev.event_id, key.isin(top), ev.anomaly_type)
res2 = pd.DataFrame(res2).rename(columns={"group_score": "group raw", "group_strat": "group stratified", "group_own": "group own-history",
                                          "hybrid": "hybrid raw", "hybrid_group_strat": "hybrid stratified", "hybrid_group_own": "hybrid own-history"})
res2.loc["macro mean"] = res2.mean()
res2.round(2)
"""),
("md", r"""
**Stratification is a trade-off.** It removes the size confound and helps families that are not
about volume (account takeover, FX, corridors), but it destroys velocity-burst recall: when size
*is* the anomaly, comparing busy days only with other busy days hides it. **The own-history
baseline** keeps the signal (velocity and structuring stay near 1.0) and still improves
account-takeover detection, because "busy for *this* customer" is what we actually meant.
Size is both nuisance and signal, so normalise it by the entity's own baseline rather than
removing it.

Further remedies: **shrink** small-group statistics toward the population (empirical Bayes, M10); compare
each entity with its own history rather than with all entities; set a minimum group size per
statistic.

### Key points
* Collective anomalies live in set statistics. Build group profiles for each entity and window.
* Score rows *and* groups, then fuse at the case level.
* The window is a modelling choice: match it to the behaviour's time scale, or offer several.
* Group size confounds group scores: rare sizes look anomalous and tiny groups are noisy.
  Stratify by size, shrink, or compare each entity with its own history.
"""),
]
