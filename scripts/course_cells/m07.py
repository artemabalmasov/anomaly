SLUG = "ensembles_and_case_level"
OBJECTIVES = [
    "measure how complementary detectors are (rank correlation, per-family recall)",
    "fuse detectors with mean-rank (consensus) and max-rank (union), and know when each wins",
    "lift row scores to cases (customer-days) and measure the gain in event recall at fixed workload",
]
PAPER = "whitepaper §6.6 (fusion and case-level alerting), §7 (deployment guidance). Code: `course/fusion.py`."

CELLS = [
("md", r"""
## 1. Four detectors with different blind spots

Extended IF, density-scored IF, ECOD and Deep IF, all on the 15 features. To keep the run short,
Deep IF uses 10 random representations instead of 50. The whitepaper's full run took about 4
minutes per seed.
"""),
("code", r"""
import time
from isotree import IsolationForest as IsoTree
from pyod.models.dif import DIF
from sklearn.preprocessing import StandardScaler
from features import FEATURES
from course.datasets import load_payments
from course.baselines import ecod_scores
from course.metrics import leaderboard, recall_by_group, event_recall
from course.fusion import mean_rank, max_rank
ev = load_payments(eval_only=True)
X, y = ev[FEATURES].to_numpy(), ev.is_anomaly.to_numpy()
t0 = time.time()
S = {
    "Extended IF": IsoTree(ndim=3, sample_size=256, ntrees=300, missing_action="fail", random_seed=0, nthreads=-1).fit(X).predict(X),
    "IF density": IsoTree(ndim=1, sample_size=256, ntrees=300, scoring_metric="density", missing_action="fail", random_seed=0, nthreads=-1).fit(X).predict(X),
    "ECOD": ecod_scores(X),
}
Xs = StandardScaler().fit_transform(X)
S["Deep IF"] = DIF(n_ensemble=10, n_estimators=6, max_samples=256, hidden_neurons=[64, 32], random_state=0, device="cpu").fit(Xs).decision_scores_
print(f"scored in {time.time() - t0:.0f}s")
leaderboard(y, S, 0.02, ev.event_id)
"""),
("code", r"""
from scipy.stats import spearmanr
names = list(S)
rho = pd.DataFrame([[spearmanr(S[a], S[b])[0] for b in names] for a in names], index=names, columns=names)
rec = pd.DataFrame({m: recall_by_group(y, s, ev.anomaly_type) for m, s in S.items()})
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
for a, M, title, cmap, vmin in [(ax[0], rho, "Spearman correlation of scores", "seq_blue", 0), (ax[1], rec, "Row recall at 2% by family", "seq_blue", 0)]:
    im = a.imshow(M.to_numpy(), cmap=cmap, vmin=vmin, vmax=1, aspect="auto")
    a.set_xticks(range(M.shape[1]), M.columns, rotation=20); a.set_yticks(range(M.shape[0]), M.index); a.grid(False); a.set_title(title)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M.iat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M.iat[i, j] > 0.6 else "#191919")
plt.tight_layout(); plt.show()
"""),
("md", r"""
The tree models are highly correlated with each other. Deep IF is the outlier in both panels: weak
overall, strong where the forests are blind. Diversity is what makes fusion worthwhile.

"""),
("md", r"""
## 2. Mean-rank vs max-rank fusion

* **Mean rank** rewards agreement and suits detectors that are similar and individually reliable.
* **Max rank** keeps anything that any detector ranks near the top. It suits complementary
  detectors, because a weak model's few strong catches survive.

Following the whitepaper, the fused models use the **pruned** feature set from M06, without
`new_device` and `new_country`.
"""),
("code", r"""
PRUNED = [f for f in FEATURES if f not in ("new_device", "new_country")]
Xp = ev[PRUNED].to_numpy()
eif_p = IsoTree(ndim=3, sample_size=256, ntrees=300, missing_action="fail", random_seed=0, nthreads=-1).fit(Xp).predict(Xp)
dif_p = DIF(n_ensemble=10, n_estimators=6, max_samples=256, hidden_neurons=[64, 32], random_state=0, device="cpu").fit(
    StandardScaler().fit_transform(Xp)).decision_scores_
F = {
    "Extended IF": S["Extended IF"],
    "Extended IF (pruned)": eif_p,
    "mean-rank EIF+DIF+ECOD (pruned)": mean_rank(eif_p, dif_p, S["ECOD"]),
    "max-rank EIF+DIF (pruned)": max_rank(eif_p, dif_p),
}
leaderboard(y, F, 0.02, ev.event_id)
"""),
("md", r"""
## 3. Case-level alerting

Investigators review cases, not rows. With **case = customer-day**, the alert queue holds the K
customer-days with the highest maximum payment score, where K = 1,756 is the same number of
alerts as the 2% row budget. A 15-payment velocity burst now uses one alert slot instead of
fifteen, which leaves room for single-payment anomalies. An analyst does see a few more
payments per alert (the whole day), which is how case work happens anyway.
"""),
("code", r"""
from course.fusion import top_case_flags
from course.metrics import top_k_mask, event_recall_from_flags
K = int(round(0.02 * len(ev)))
case = ev.customer_id + "|" + ev.timestamp.dt.date.astype(str)
rows, per_family = [], {}
for name, s_row in F.items():
    row_flags, case_flags = top_k_mask(s_row, K), top_case_flags(s_row, case, K)
    r = event_recall_from_flags(ev.event_id, row_flags, ev.anomaly_type)
    c_ = event_recall_from_flags(ev.event_id, case_flags, ev.anomaly_type)
    per_family[(name, "row")], per_family[(name, "case")] = r, c_
    rows.append(dict(model=name, row_level=r.mean(), case_level=c_.mean(), payments_in_case_alerts=int(case_flags.sum())))
lift = pd.DataFrame(rows).set_index("model")
fig, ax = plt.subplots(figsize=(9, 3.8))
xx = np.arange(len(lift))
ax.bar(xx - 0.2, lift.row_level, 0.4, color=SERIES[0], label="row alerts (1,756 payments)")
ax.bar(xx + 0.2, lift.case_level, 0.4, color=SERIES[1], label="case alerts (1,756 customer-days)")
for i, (a, b) in enumerate(lift[["row_level", "case_level"]].to_numpy()):
    ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8, color=INK2); ax.text(i + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8, color=INK2)
ax.set_xticks(xx, lift.index, rotation=10); ax.set(ylim=(0, 1), ylabel="macro event recall", title="Same number of alerts, more events caught")
ax.legend(loc="upper left"); plt.show()
lift.round(3)
"""),
("code", r"""
pf = pd.DataFrame(per_family).round(2)
pf[[("Extended IF", "row"), ("Extended IF", "case"), ("max-rank EIF+DIF (pruned)", "row"), ("max-rank EIF+DIF (pruned)", "case")]]
"""),
("md", r"""
Case-level alerting is the first **aggregate** idea in the course: the unit of detection moves
from a single row to a group of rows. Modules M08 to M12 develop it: scoring the group itself,
time series of aggregates, distributions, cubes and streams.

The per-family table also shows the cost of pruning from M06. Without `new_country`,
high-risk-corridor recall falls to 0.09 for row alerts, and case alerts recover only part of it
(0.68). Account-takeover and FX coverage, on the other hand, improve with fusion. Report coverage per family
alongside AP.

### Key points
* Fuse on ranks. Use max-rank for complementary detectors and mean-rank for similar ones.
* Alert on cases. Here, max-rank EIF+DIF on customer-day cases raises macro event recall from
  0.61 (Extended IF, row alerts) to 0.81 with the same number of alerts. The whitepaper reached
  0.84 with the full 50-representation Deep IF.
* Rank fusion of a strong and a weak-but-different model can *lower* AP (0.55 here) while
  raising coverage. Pick the metric that matches the job: AP for queue quality, per-family
  event recall for typology coverage.
"""),
]
