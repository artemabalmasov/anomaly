SLUG = "features_beat_algorithms"
OBJECTIVES = [
    "explain why raw columns fail (AP 0.02) and behavioural features succeed (AP 0.70)",
    "build causal, point-in-time features without look-ahead leakage",
    "measure how leaked features inflate offline results",
    "diagnose the amount-spike failure: single-axis dilution and heavy-tailed z-scores",
]
PAPER = "whitepaper §4.3 (causal behavioural features), §6.2-6.3 (spike diagnosis, raw-feature ablation). Code: `src/features.py`."

CELLS = [
("md", r"""
## 1. The same payment, two customers

A $40,000 transfer is routine for a corporate treasury and alarming from a retail account that
usually sends $300. Raw columns (amount, hour, country risk) cannot express *relative to whom*.
Behavioural features can.
"""),
("code", r"""
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from features import FEATURES, RAW_FEATURES
from course.datasets import load_payments
from course.metrics import recall_by_group
df = load_payments()
ev = df[df.in_eval_window].reset_index(drop=True)
y = ev.is_anomaly.to_numpy()
def if_ap(cols, data=ev, seeds=3):
    return np.mean([average_precision_score(y, -IsolationForest(n_estimators=300, random_state=s, n_jobs=-1)
                                            .fit(data[cols]).score_samples(data[cols])) for s in range(seeds)])
pd.Series({"raw columns (amount, hour, risk)": if_ap(RAW_FEATURES), "15 behavioural features": if_ap(FEATURES)}, name="iForest AP").to_frame()
"""),
("code", r"""
spike_cust = ev[ev.anomaly_type == "amount_spike"].customer_id.iloc[3]
h = df[df.customer_id == spike_cust].sort_values("timestamp")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
ax[0].plot(h.timestamp, h.amount_usd, "o-", color=NORMAL, ms=4, lw=1)
sp = h[h.is_anomaly == 1]
ax[0].scatter(sp.timestamp, sp.amount_usd, s=70, color=ANOMALY, zorder=3, label="planted amount spike", edgecolors="white")
ax[0].set(yscale="log", ylabel="amount USD (log)", title=f"Customer {spike_cust} ({h.segment.iloc[0]}): payment history"); ax[0].legend()
ax[1].hist(np.log10(ev.amount_usd), bins=60, color=NORMAL, alpha=0.8)
for v in sp.amount_usd: ax[1].axvline(np.log10(v), color=ANOMALY, lw=2)
ax[1].set(xlabel="log10 amount, all eval payments", title="The same spike among all payments"); plt.show()
print(sp[["amount_usd", "amount_z_cust", "log_sum_usd_24h"]].round(2).to_string())
"""),
("md", r"""
The spike stands out sharply against this customer's own history but sits in the middle of the
global distribution. That gap is why raw columns score AP 0.02.

## 2. Causality: only what is known at scoring time

Every feature in `src/features.py` uses the current payment and **strictly earlier** payments of
the same customer:

* expanding statistics are shifted by one (`shift(1).expanding()`), so a payment never sees itself;
* rolling windows (`1h`, `24h`, `48h`) look backwards and include the current payment, which is known when it is scored;
* novelty flags (`new_device`, `new_country`, `new_beneficiary`) use `cumcount() == 0`;
* a customer with fewer than 3 past payments gets the segment median as baseline (cold start).

To see what leakage does, we build two **non-causal** variants and swap them in:

* `amount_z_full`: z-score against the customer's mean and sd over the *whole* dataset, future included;
* `txn_count_next24h`: payments by the customer in the *next* 24 hours.
"""),
("code", r"""
d = df.sort_values(["customer_id", "timestamp"]).copy()
g = d.groupby("customer_id")["log_amount_usd"]
d["amount_z_full"] = (d.log_amount_usd - g.transform("mean")) / g.transform("std").fillna(1).clip(lower=0.25)
rev = d.iloc[::-1].copy(); rev["ts_rev"] = (rev.timestamp.max() + pd.Timedelta(days=1)) - rev.timestamp
rev["ts_rev"] = pd.Timestamp("2000-01-01") + rev["ts_rev"]          # mirrored time axis: past <-> future
rev["_one"] = 1.0
cnt = rev.set_index("ts_rev").groupby("customer_id", sort=False)["_one"].rolling("24h").sum().to_numpy()
d["txn_count_next24h"] = pd.Series(cnt, index=rev.index).reindex(d.index)
d = d.sort_values("timestamp").reset_index(drop=True)
evl = d[d.in_eval_window].reset_index(drop=True)
assert (evl.txn_id.to_numpy() == ev.txn_id.to_numpy()).all()
leaky = [c for c in FEATURES if c != "amount_z_cust"] + ["amount_z_full", "txn_count_next24h"]
res = pd.Series({"causal (production-feasible)": if_ap(FEATURES, evl),
                 "with 2 leaked features": if_ap(leaky, evl)}, name="iForest AP")
single = pd.Series({c: average_precision_score(y, evl[c]) for c in ["amount_z_cust", "amount_z_full", "txn_count_24h", "txn_count_next24h"]},
                   name="AP of the feature alone")
display(res.to_frame()); display(single.to_frame())
"""),
("md", r"""
Swapping in two leaked columns lifts AP from 0.70 to about 0.80, even though neither leaked
column is better than its causal twin *on its own*. The future reaches the detector through
interactions: a customer-wide mean that already contains the anomaly, and a forward count that
fires with the burst. That offline gain is fake, because a model scoring at 10:00 cannot use
payments made at 11:00. Leakage in anomaly detection is
subtle because there are no labels in the features. The future enters through *aggregation
windows and normalisation statistics*, so audit those first.

## 3. Why amount spikes are hard

Spikes are the easiest family to describe and the hardest to catch here (≤ 5% recall). There
are two reasons, both measurable.
"""),
("code", r"""
z = ev.amount_z_cust
spike = ev.anomaly_type == "amount_spike"
fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.linspace(-4, 12, 81)
ax.hist(z[~spike & (y == 0)], bins=bins, color=NORMAL, alpha=0.8, label="normal", density=True)
ax.hist(z[spike], bins=bins, color=ANOMALY, alpha=0.8, label="amount spikes", density=True)
ax.axvline(3, color=INK2, ls=":", lw=1)
ax.set(yscale="log", xlabel="amount_z_cust", ylabel="density (log)", title="Normal z-scores have heavy tails"); ax.legend(); plt.show()
print(f"normal payments with z > 3: {(z[y == 0] > 3).sum()} ({(z[y == 0] > 3).mean():.2%}); median spike z: {z[spike].median():.2f}")
"""),
("code", r"""
s_if = -IsolationForest(n_estimators=300, random_state=0, n_jobs=-1).fit(ev[FEATURES]).score_samples(ev[FEATURES])
k = int(0.02 * len(ev))
rule = z.rank(ascending=False, method="first") <= k            # same budget, ranked by z alone
flag_if = pd.Series(s_if).rank(ascending=False, method="first") <= k
pd.DataFrame({"iForest, 15 features": [flag_if[spike].mean(), y[flag_if].mean()],
              "amount_z_cust alone": [rule[spike].mean(), y[rule].mean()]},
             index=["spike recall @2%", "precision @2% (all families)"]).round(3)
"""),
("md", r"""
1. **Dilution.** iForest picks the split feature uniformly, so `amount_z_cust` is cut in only
   about 1/15 of nodes. A deviation on one axis of moderate size (z ≈ 3.4) is diluted by 14 other
   features that look normal.
2. **Heavy tails.** Short histories give noisy standard deviations, so hundreds of normal
   payments also reach z > 3. Ranking by z alone does catch about 80% of spikes, but over 90%
   of that queue is false alarms. A z-rule is useful as a small dedicated queue with its own
   threshold, not as a replacement for the forest.

This is the main weakness of random-axis isolation, and the motivation for feature-sensitive
forests such as Anisotropic IF (2026) and for hybrid designs in which a few simple per-feature
rules sit alongside the forest.

### Key points
* Per-entity behavioural features matter more than the choice of algorithm (0.02 to 0.70 AP).
* Make every feature point-in-time and audit windows and normalisers for leakage.
* Single-feature anomalies of moderate size are hard for multivariate isolation. Cover them with dedicated rules or feature weighting.
"""),
]
