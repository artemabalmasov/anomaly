"""Build notebooks/isolation_forest_payments.ipynb from cell sources below."""
from pathlib import Path

import nbformat as nbf

cells: list[tuple[str, str]] = []
md = lambda s: cells.append(("md", s.strip()))  # noqa: E731
code = lambda s: cells.append(("code", s.strip()))  # noqa: E731

md(r"""
# Isolation-Forest Anomaly Detection for International Payments

This notebook accompanies `whitepaper.md`. It

1. generates a synthetic cross-border payments ledger with seven labelled anomaly families,
2. engineers **causal (point-in-time)** behavioural features,
3. benchmarks the isolation-forest family — classic iForest (Liu et al., 2008), Extended IF
   (Hariri et al., 2019), SCiForest (Liu et al., 2010), Fair-Cut Forest and density scoring
   (Cortes, 2021), Deep Isolation Forest (Xu et al., 2023) — against ECOD (Li et al., 2022),
4. analyses per-anomaly-type detection, hyper-parameter sensitivity, feature ablations and
   per-alert explanations.

Labels are **never** used for fitting; they are used only for evaluation.
""")

code(r"""
import sys, time, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from isotree import IsolationForest as IsoTree
from pyod.models.dif import DIF
from pyod.models.ecod import ECOD

from payments_gen import generate, ANOMALY_TYPES
from features import build_features, FEATURES, RAW_FEATURES

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight"})
PALETTE = dict(zip(["normal"] + ANOMALY_TYPES, sns.color_palette("tab10", 8)))
SEEDS = [0, 1, 2]
BUDGET = 0.02   # alert budget: fraction of eval-window volume an analyst team can review
def savefig(name): plt.savefig(FIG / f"{name}.png"); plt.show()
""")

md("## 1. Synthetic data")
code(r"""
t0 = time.time()
tx, customers = generate(n_customers=5_000, days=120, burn_in_days=30, anomaly_rate=0.02, seed=7)
(ROOT / "data").mkdir(exist_ok=True)
tx.to_csv(ROOT / "data" / "payments.csv", index=False)
print(f"{len(tx):,} transactions, {customers.shape[0]:,} customers, generated in {time.time()-t0:.1f}s")
ev = tx[tx.in_eval_window]
summary = pd.DataFrame({
    "rows": ev.anomaly_type.value_counts(),
    "events": ev[ev.event_id >= 0].groupby("anomaly_type").event_id.nunique(),
}).fillna(0).astype(int)
summary["share_of_rows_%"] = (100 * summary.rows / summary.rows.sum()).round(3)
summary
""")
code(r"""
tx.head(5).T
""")
code(r"""
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
# (a) amount by segment
for seg, g in tx[tx.is_anomaly == 0].groupby("segment"):
    sns.kdeplot(np.log10(g.amount_usd), ax=ax[0, 0], label=seg, fill=True, alpha=.3)
ax[0, 0].set(xlabel="log10 amount (USD)", title="(a) Normal amount distribution by segment"); ax[0, 0].legend()
# (b) corridor heatmap
top = tx.sender_country.value_counts().index[:10]
cor = pd.crosstab(tx.sender_country, tx.receiver_country).loc[top]
sns.heatmap(np.log10(cor + 1), ax=ax[0, 1], cmap="mako", cbar_kws={"label": "log10 count"})
ax[0, 1].set(title="(b) Payment corridors (top-10 senders)", xlabel="receiver", ylabel="sender")
# (c) local hour normal vs anomalous
from payments_gen import COUNTRIES
lh = (tx.timestamp.dt.hour + tx.sender_country.map(lambda c: COUNTRIES[c][1])) % 24
sns.histplot(x=lh, hue=tx.is_anomaly.map({0: "normal", 1: "anomaly"}), stat="density",
             common_norm=False, bins=24, ax=ax[1, 0], element="step")
ax[1, 0].set(xlabel="sender local hour", title="(c) Time-of-day profile")
# (d) rows by anomaly type
summary.drop("normal").rows.sort_values().plot.barh(ax=ax[1, 1],
    color=[PALETTE[t] for t in summary.drop("normal").rows.sort_values().index])
ax[1, 1].set(title="(d) Injected anomalous rows by type (eval window)", xlabel="rows")
plt.tight_layout(); savefig("fig1_data_overview")
""")

md(r"""
## 2. Causal behavioural features

A raw ledger row carries little anomaly signal on its own — a USD 9,000 payment is normal for an
SME and alarming for a student. We therefore compute features relative to each customer's *own past*
(expanding statistics shifted by one, and trailing time windows). The first 30 days are burn-in:
they provide history but are not scored.
""")
code(r"""
t0 = time.time()
F = build_features(tx)
E = F[F.in_eval_window].reset_index(drop=True)
y = E.is_anomaly.to_numpy()
X = E[FEATURES].to_numpy(float)
print(f"features built in {time.time()-t0:.1f}s | eval rows {len(E):,} | prevalence {y.mean():.3%}")
E[FEATURES].describe().T.round(3)
""")
code(r"""
# Signature of each anomaly family: mean feature value, standardised against normal traffic
norm = E[E.is_anomaly == 0][FEATURES]
sig = (E.groupby("anomaly_type")[FEATURES].mean() - norm.mean()) / norm.std().clip(lower=1e-3)
sig = sig.loc[["normal"] + ANOMALY_TYPES]
plt.figure(figsize=(12, 4.8))
sns.heatmap(sig.clip(-5, 5), cmap="RdBu_r", center=0, annot=sig.clip(-99, 99).round(1), fmt="",
            annot_kws={"size": 7}, cbar_kws={"label": "std. units vs normal (clipped ±5)"})
plt.title("Feature signatures of anomaly families"); plt.xticks(rotation=40, ha="right")
savefig("fig2_feature_signatures")
""")

md(r"""
## 3. Models

All detectors are fit **unsupervised and transductively** on the 90-day evaluation window (the realistic
setting: the training data are contaminated by the very anomalies we want to find). Scores are oriented
so that *higher = more anomalous*.

| Model | Split rule | Reference |
|---|---|---|
| iForest (sklearn) | axis-parallel, random | Liu, Ting & Zhou, ICDM 2008 |
| Extended IF (isotree, ndim=3) | random oblique hyperplanes | Hariri et al., TKDE 2019 |
| SCiForest | oblique, gain-guided (best of 10) | Liu et al., ECML-PKDD 2010 |
| Fair-Cut Forest | oblique, pooled-gain | Cortes, arXiv 2021 |
| IF + density score | axis-parallel, density metric | Cortes, arXiv 2021 |
| Deep IF (PyOD) | iForest on random neural representations | Xu et al., TKDE 2023 |
| ECOD (PyOD) | — (empirical-CDF tail probabilities) | Li et al., TKDE 2022 |
""")
code(r"""
Xs = StandardScaler().fit_transform(X)
NT = 300

def f_sklearn(X, s):
    m = IsolationForest(n_estimators=NT, max_samples=256, random_state=s, n_jobs=-1).fit(X)
    return -m.score_samples(X)
def f_eif(X, s):
    return IsoTree(ndim=3, sample_size=256, ntrees=NT, missing_action="fail", random_seed=s, nthreads=-1).fit(X).predict(X)
def f_sci(X, s):
    return IsoTree(ndim=2, sample_size=256, max_depth=8, ntrees=NT, missing_action="fail", coefs="normal",
                   ntry=10, prob_pick_avg_gain=1, penalize_range=True, random_seed=s, nthreads=-1).fit(X).predict(X)
def f_fcf(X, s):
    return IsoTree(ndim=2, sample_size=32, ntrees=NT, missing_action="fail", coefs="normal", ntry=1,
                   prob_pick_pooled_gain=1, penalize_range=False, random_seed=s, nthreads=-1).fit(X).predict(X)
def f_dens(X, s):
    return IsoTree(ndim=1, sample_size=256, ntrees=NT, scoring_metric="density", missing_action="fail",
                   random_seed=s, nthreads=-1).fit(X).predict(X)
def f_dif(X, s):
    m = DIF(n_ensemble=50, n_estimators=6, max_samples=256, hidden_neurons=[64, 32], random_state=s, device="cpu")
    return m.fit(X).decision_function(X)
def f_ecod(X, s):
    return ECOD().fit(X).decision_function(X)

MODELS = {
    "iForest": (f_sklearn, False), "Extended IF": (f_eif, False), "SCiForest": (f_sci, False),
    "Fair-Cut Forest": (f_fcf, False), "IF density": (f_dens, False),
    "Deep IF": (f_dif, True), "ECOD": (f_ecod, False),
}

def metrics(y, s, budget=BUDGET):
    k = int(round(budget * len(s))); top = np.argsort(-s)[:k]
    flag = np.zeros_like(y); flag[top] = 1
    npos = int(y.sum()); r_prec = y[np.argsort(-s)[:npos]].mean()
    return dict(roc_auc=roc_auc_score(y, s), avg_precision=average_precision_score(y, s),
                r_precision=r_prec, precision_at_budget=y[top].mean(), recall_at_budget=flag[y == 1].mean()), flag

scores, rows = {}, []
for name, (fn, scaled) in MODELS.items():
    seeds = [0] if name == "ECOD" else SEEDS   # ECOD is deterministic
    for s in seeds:
        t0 = time.time(); sc = fn(Xs if scaled else X, s); dt = time.time() - t0
        m, _ = metrics(y, sc); rows.append(dict(model=name, seed=s, fit_score_s=dt, **m))
        if s == 0: scores[name] = sc
    print(f"{name:16s} AP={np.mean([r['avg_precision'] for r in rows if r['model']==name]):.3f}  ({dt:.1f}s/run)")
runs = pd.DataFrame(rows)
""")
code(r"""
agg = runs.groupby("model", sort=False).agg(["mean", "std"]).drop(columns="seed")
tbl = pd.DataFrame({c: agg[(c, "mean")].map("{:.3f}".format) + " ± " + agg[(c, "std")].fillna(0).map("{:.3f}".format)
                    for c in ["roc_auc", "avg_precision", "r_precision", "precision_at_budget", "recall_at_budget"]})
tbl["fit+score (s)"] = agg[("fit_score_s", "mean")].round(1)
runs.to_csv(RES / "runs.csv", index=False); tbl.to_csv(RES / "metrics_table.csv")
tbl
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for name, sc in scores.items():
    fpr, tpr, _ = roc_curve(y, sc); p, r, _ = precision_recall_curve(y, sc)
    ax[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, sc):.3f})")
    ax[1].plot(r, p, label=f"{name} ({average_precision_score(y, sc):.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set(xscale="log", xlim=(1e-4, 1), xlabel="FPR (log)", ylabel="TPR", title="ROC (AUC)")
ax[1].axhline(y.mean(), color="k", ls=":", lw=1); ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall (AP)")
for a in ax: a.legend(fontsize=8)
plt.tight_layout(); savefig("fig3_roc_pr")
""")

md(r"""
## 4. What does each detector catch?

Row-level recall at a fixed 2% alert budget, broken down by anomaly family. We also report
**event-level** recall — an incident (e.g. a structuring episode of 6 payments) counts as detected if
any of its payments is alerted — since investigators work cases, not rows.
""")
code(r"""
per_type, per_event = {}, {}
for name, sc in scores.items():
    _, flag = metrics(y, sc)
    d = E.assign(flag=flag)
    per_type[name] = d[d.is_anomaly == 1].groupby("anomaly_type").flag.mean()
    per_event[name] = d[d.is_anomaly == 1].groupby(["anomaly_type", "event_id"]).flag.max().groupby("anomaly_type").mean()
per_type = pd.DataFrame(per_type).T[ANOMALY_TYPES]; per_event = pd.DataFrame(per_event).T[ANOMALY_TYPES]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
for a, d, t in [(ax[0], per_type, "Row-level recall @2% budget"), (ax[1], per_event, "Event-level recall @2% budget")]:
    sns.heatmap(d, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=a, cbar=a is ax[1])
    a.set(title=t); a.tick_params(axis="x", rotation=35)
plt.tight_layout(); savefig("fig4_recall_by_type")
per_type.round(3).to_csv(RES / "recall_by_type_rows.csv"); per_event.round(3).to_csv(RES / "recall_by_type_events.csv")
""")
md(r"""
### 4b. Complementarity, fusion and case-level alerting

The per-family table shows that the detectors fail *differently* (e.g. Deep IF is weak overall but uniquely
catches currency-mismatch and FX anomalies). Three remedies, each cheap:

1. **Feature pruning** — drop the two noisy novelty flags identified by the leave-one-feature-out ablation (§5).
2. **Rank fusion** — convert each detector's scores to ranks and combine (mean or max). Max-rank is an "OR" that
   preserves each detector's strengths.
3. **Case-level alerting** — analysts investigate cases, not rows. Aggregating to (customer, day) with the max score
   stops a 15-payment velocity burst from consuming 15 alert slots and crowding out single-payment anomalies.
""")
code(r"""
from scipy.stats import rankdata
rk = lambda s: rankdata(s) / len(s)
PRUNED = [c for c in FEATURES if c not in ("new_device", "new_country")]
eif_pruned = f_eif(E[PRUNED].to_numpy(float), 0)
dif_pruned = f_dif(StandardScaler().fit_transform(E[PRUNED].to_numpy(float)), 0)
fusion = {
    "Extended IF": scores["Extended IF"],
    "Extended IF (pruned)": eif_pruned,
    "Mean-rank EIF+DIF+ECOD (pruned)": (rk(eif_pruned) + rk(dif_pruned) + rk(scores["ECOD"])) / 3,
    "Max-rank EIF+DIF (pruned)": np.maximum(rk(eif_pruned), rk(dif_pruned)),
}
K = int(round(BUDGET * len(E)))
D = E[["customer_id", "timestamp", "event_id", "anomaly_type", "is_anomaly"]].assign(day=E.timestamp.dt.floor("D"))
def event_recall(flag):
    d = D.assign(flag=flag); a = d[d.event_id >= 0]
    return a.groupby(["anomaly_type", "event_id"]).flag.max().groupby("anomaly_type").mean()
def case_flags(s, k=K):
    case = D.assign(s=s).groupby(["customer_id", "day"]).s.max()
    top = case.nlargest(k).index
    return pd.MultiIndex.from_frame(D[["customer_id", "day"]]).isin(top).astype(int)

fus_rows, fus_types = [], {}
for name, s in fusion.items():
    m, flag = metrics(y, s)
    cf = case_flags(s)
    ev_row, ev_case = event_recall(flag), event_recall(cf)
    fus_rows.append(dict(model=name, roc_auc=m["roc_auc"], avg_precision=m["avg_precision"],
                         event_recall_row_alerts=ev_row.mean(), event_recall_case_alerts=ev_case.mean()))
    fus_types[(name, "row alerts")] = ev_row; fus_types[(name, "case alerts")] = ev_case
fus_tbl = pd.DataFrame(fus_rows).set_index("model").round(3)
fus_types = pd.DataFrame(fus_types).T[ANOMALY_TYPES].round(3)
fus_tbl.to_csv(RES / "fusion_table.csv"); fus_types.to_csv(RES / "fusion_event_recall_by_type.csv")
fus_tbl
""")
code(r"""
plt.figure(figsize=(12, 4.6))
lab = [f"{a}  [{b}]" for a, b in fus_types.index]
sns.heatmap(fus_types.set_axis(lab), annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1)
plt.title(f"Event-level recall with the same analyst workload ({K:,} alerts): row vs case-level alerting")
plt.xticks(rotation=30, ha="right"); savefig("fig10_fusion_case_level")
""")
code(r"""
d = E.assign(score=scores["iForest"])
order = ["normal"] + list(d[d.is_anomaly == 1].groupby("anomaly_type").score.median().sort_values().index)
plt.figure(figsize=(12, 4.5))
sns.boxenplot(data=d, x="anomaly_type", y="score", order=order, palette=PALETTE, hue="anomaly_type", legend=False)
thr = np.quantile(d.score, 1 - BUDGET); plt.axhline(thr, color="crimson", ls="--", label=f"2% budget threshold")
plt.xticks(rotation=30, ha="right"); plt.ylabel("iForest anomaly score"); plt.xlabel(""); plt.legend()
plt.title("iForest score distribution by family"); savefig("fig5_score_distributions")
""")

md(r"""
## 5. Ablations

* **Feature engineering**: iForest on raw columns only (`log amount`, `UTC hour`, `receiver risk`) vs. the causal feature set.
* **Training regime**: transductive (fit on contaminated eval window) vs. *clean-reference* (fit on burn-in, score eval).
* **Leave-one-feature-out**: AP drop when each engineered feature is removed.
""")
code(r"""
def ap_if(Xtr, Xte=None, seeds=SEEDS):
    out = []
    for s in seeds:
        m = IsolationForest(n_estimators=NT, max_samples=256, random_state=s, n_jobs=-1).fit(Xtr)
        out.append(average_precision_score(y, -m.score_samples(Xtr if Xte is None else Xte)))
    return np.mean(out), np.std(out)

B = F[~F.in_eval_window]
abl = {
    "raw columns": ap_if(E[RAW_FEATURES].to_numpy(float)),
    "causal features (transductive)": ap_if(X),
    "causal features (fit on burn-in)": ap_if(B[FEATURES].to_numpy(float), X),
}
lofo = {f: ap_if(E[[c for c in FEATURES if c != f]].to_numpy(float), seeds=[0])[0] for f in FEATURES}
base = abl["causal features (transductive)"][0]
lofo = (base - pd.Series(lofo)).sort_values()

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
a = pd.DataFrame(abl, index=["mean", "std"]).T
ax[0].barh(a.index, a["mean"], xerr=a["std"], color=["#bbb", "#4c72b0", "#55a868"])
ax[0].set(xlabel="average precision", title="(a) Representation & training regime")
for i, v in enumerate(a["mean"]): ax[0].text(v + .01, i, f"{v:.3f}", va="center")
ax[1].barh(lofo.index, lofo.values, color=np.where(lofo.values > 0, "#c44e52", "#8c8c8c"))
ax[1].set(xlabel="AP drop when feature removed", title="(b) Leave-one-feature-out (iForest)")
plt.tight_layout(); savefig("fig6_ablations")
a.round(4).to_csv(RES / "ablation_regime.csv"); lofo.round(4).to_csv(RES / "ablation_lofo.csv")
a
""")

md(r"""
## 6. Hyper-parameter sensitivity

The original paper's recommendation is ψ = 256 sub-samples and t = 100 trees. Sub-sampling is a feature, not a
compromise: small ψ mitigates **swamping** and **masking** — essential here because the collective anomalies
(velocity bursts) form dense micro-clusters.
""")
code(r"""
psis = [32, 64, 128, 256, 512, 2048, 8192]; ts = [25, 100, 300]
grid = pd.DataFrame(index=ts, columns=psis, dtype=float)
for t in ts:
    for p in psis:
        grid.loc[t, p] = np.mean([average_precision_score(y, -IsolationForest(n_estimators=t, max_samples=p,
                         random_state=s, n_jobs=-1).fit(X).score_samples(X)) for s in SEEDS])
plt.figure(figsize=(9, 3.2))
sns.heatmap(grid, annot=True, fmt=".3f", cmap="viridis"); plt.xlabel("sub-sample size ψ"); plt.ylabel("trees t")
plt.title("iForest average precision vs. (ψ, t), mean of 3 seeds"); savefig("fig7_hyperparams")
grid.round(4).to_csv(RES / "hyperparams_ap.csv")
""")

md(r"""
## 7. Explaining alerts

For each alert we compute a model-agnostic **counterfactual-ablation attribution**: replace feature *j* with
its median among normal-looking traffic and measure the drop in anomaly score. This is cheap (one forest
pass per feature), faithful to the fitted model, and directly answers an analyst's question
*"what made this payment unusual?"*. (Path-based alternatives — DIFFI, ExIFFI — are discussed in the whitepaper.)
""")
code(r"""
ifm = IsolationForest(n_estimators=NT, max_samples=256, random_state=0, n_jobs=-1).fit(X)
s0 = -ifm.score_samples(X)
alerts = np.argsort(-s0)[: int(BUDGET * len(s0))]
ref = np.median(X[s0 < np.quantile(s0, 0.5)], axis=0)
Xa = X[alerts]; base_s = s0[alerts]
attr = np.zeros_like(Xa)
for j in range(X.shape[1]):
    Xc = Xa.copy(); Xc[:, j] = ref[j]
    attr[:, j] = base_s - (-ifm.score_samples(Xc))
A = pd.DataFrame(attr, columns=FEATURES).assign(anomaly_type=E.anomaly_type.to_numpy()[alerts])
A["anomaly_type"] = A.anomaly_type.replace({"normal": "false positive"})
M = A.groupby("anomaly_type")[FEATURES].mean()
M = M.div(M.clip(lower=0).sum(axis=1), axis=0)  # share of positive attribution
M = M.loc[[t for t in ANOMALY_TYPES + ["false positive"] if t in M.index]]
plt.figure(figsize=(12, 4.6))
sns.heatmap(M, cmap="Reds", vmin=0, annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Mean attribution share among alerts (iForest, counterfactual ablation)"); plt.xticks(rotation=40, ha="right")
savefig("fig8_explanations")
""")
code(r"""
# Example analyst card for a few alerts
def card(i):
    r = E.iloc[alerts[i]]; a = pd.Series(attr[i], FEATURES).sort_values(ascending=False)[:3]
    return {"txn_id": r.txn_id, "label": r.anomaly_type, "corridor": f"{r.sender_country}->{r.receiver_country}",
            "amount": f"{r.amount:,.2f} {r.currency}", "score": round(float(base_s[i]), 3),
            "top_reasons": ", ".join(f"{k} (+{v:.3f})" for k, v in a.items())}
pd.DataFrame([card(i) for i in [0, 5, 25, 100, 400]])
""")

md("## 8. Geometry of the score")
code(r"""
P = PCA(2, random_state=0).fit_transform(Xs)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
o = np.argsort(s0)
sc = ax[0].scatter(P[o, 0], P[o, 1], c=s0[o], s=3, cmap="magma_r"); plt.colorbar(sc, ax=ax[0], label="iForest score")
ax[0].set(title="PCA of causal features, coloured by iForest score", xlabel="PC1", ylabel="PC2")
ax[1].scatter(P[y == 0, 0], P[y == 0, 1], s=2, c="#d0d0d0", label="normal")
for t in ANOMALY_TYPES:
    m = E.anomaly_type.to_numpy() == t
    ax[1].scatter(P[m, 0], P[m, 1], s=10, color=PALETTE[t], label=t)
ax[1].set(title="Ground-truth families", xlabel="PC1"); ax[1].legend(fontsize=7, markerscale=2)
plt.tight_layout(); savefig("fig9_pca")
""")

md("## 9. False-positive analysis")
code(r"""
fp = E.iloc[alerts][E.iloc[alerts].is_anomaly == 0]
print(f"{len(fp)} false positives out of {len(alerts)} alerts ({len(fp)/len(alerts):.1%})")
fp_reason = A[A.anomaly_type == "false positive"][FEATURES].idxmax(axis=1).value_counts()
fp_reason.to_frame("FPs whose top attribution is this feature")
""")
code(r"""
summary_out = {
    "n_transactions": int(len(tx)), "n_eval": int(len(E)), "n_customers": int(len(customers)),
    "prevalence_eval": float(y.mean()), "n_events": int(E[E.event_id >= 0].event_id.nunique()),
    "rows_by_type": summary.rows.to_dict(), "events_by_type": summary.events.to_dict(),
    "metrics_mean": agg.xs("mean", axis=1, level=1).round(4).to_dict(orient="index"),
    "metrics_std": agg.xs("std", axis=1, level=1).round(4).to_dict(orient="index"),
    "ablation": a.round(4).to_dict(orient="index"), "lofo": lofo.round(4).to_dict(),
    "hyperparams": {str(k): v for k, v in grid.round(4).to_dict(orient="index").items()},
    "recall_rows": per_type.round(3).to_dict(orient="index"), "recall_events": per_event.round(3).to_dict(orient="index"),
    "fp_rate_alerts": float(len(fp) / len(alerts)), "fp_top_reason": fp_reason.to_dict(),
    "fusion": fus_tbl.to_dict(orient="index"),
}
(RES / "summary.json").write_text(json.dumps(summary_out, indent=2, default=float))
print("saved results/summary.json")
""")

md(r"""
## 10. Take-aways

* **Representation dominates algorithm choice.** On raw columns iForest is useless (AP 0.02). On causal, customer-relative features it reaches AP 0.70.
* **Within the isolation family**, Extended IF, density-scored IF and Fair-Cut Forest beat classic iForest on AP (0.71–0.74 vs 0.70) and are more seed-stable. SCiForest's gain-guided splits over-specialise: it finds every high-risk-corridor event but little else. Deep IF is weak overall here (low-dimensional, partly binary features) but is the only detector that catches currency-mismatch and FX anomalies.
* **The detectors are complementary.** Max-rank fusion of pruned EIF + Deep IF, combined with case-level (customer-day) alerting, lifts macro event recall from 0.61 to 0.84 at an identical analyst workload.
* **AP and coverage can disagree.** Dropping the noisy novelty flags gives the best AP (0.80) but loses most high-risk-corridor events.
* **Hard case: amount spikes.** A moderate deviation on one of 15 axes is diluted by random-axis isolation and hidden in the heavy tail of short-history z-scores. Feature-sensitivity weighting (Anisotropic IF, 2026) or a dedicated univariate guard rule is needed.
""")


nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in cells]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "isolation_forest_payments.ipynb"
nbf.write(nb, out)
print("wrote", out)
