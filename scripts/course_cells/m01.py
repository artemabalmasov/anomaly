SLUG = "framing_and_evaluation"
OBJECTIVES = [
    "tell point, contextual and collective anomalies apart, and say which detector family can see each",
    "explain why precision collapses at low prevalence (the base-rate fallacy)",
    "explain why ROC-AUC flatters detectors at 2% prevalence and AP does not",
    "evaluate a detector the way an analyst team experiences it: recall at an alert budget, by row and by event",
    "choose between transductive and clean-reference fitting",
]
PAPER = "whitepaper §1 (problem), §5 (protocol), §6.1 (overall detection)."

CELLS = [
("md", r"""
## 1. Three kinds of anomaly

| type | definition | payments example | what can see it |
|---|---|---|---|
| **point** | a value that is rare everywhere | a $250k transfer from a retail account | any row-level detector |
| **contextual** | normal globally, rare in *its* context (customer, hour, weekday) | $2k at 03:00 local time from a 9-to-5 customer | detectors on context-aware features |
| **collective** | each row normal; the *set* is rare | eight $9.5k payments in 48h (structuring) | aggregates over windows or entities (M08 to M12) |

Below, the three types are planted in a toy daily series.
"""),
("code", r"""
rng = np.random.default_rng(0)
t = np.arange(140)
base = 100 + 25 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 4, len(t))
y = base.copy()
y[30] = 190                      # point: extreme everywhere
y[75] = 125                      # contextual: a peak-day level on a trough day (75 % 7 == 5)
y[100:110] = 100 + rng.normal(0, 1, 10)  # collective: seasonality vanishes for 10 days

fig, ax = plt.subplots(figsize=(11, 3.4))
ax.plot(t, y, color=NORMAL, lw=1.4)
for idx, lab, col in [([30], "point", SERIES[1]), ([75], "contextual", SERIES[2]), (range(100, 110), "collective", SERIES[6])]:
    ax.scatter(list(idx), y[list(idx)], s=36, color=col, zorder=3, label=lab, edgecolors="white")
ax.set(xlabel="day", ylabel="value", title="Point, contextual and collective anomalies in one series")
ax.legend(ncol=3, loc="upper left"); plt.show()
print("global z of the contextual point:", round((y[75] - y.mean()) / y.std(), 2), "(unremarkable)")
"""),
("md", r"""
The contextual point has an ordinary global z-score; only a baseline that knows the weekday
exposes it. The collective segment has *no* extreme value at all: what is anomalous is that the
variance disappeared.

## 2. The base-rate fallacy

By Bayes' rule, precision = TPR·π / (TPR·π + FPR·(1-π)). When π, the prevalence, is small,
false positives from the huge normal class dominate.
"""),
("code", r"""
from course.metrics import precision_from_rates
prev = np.logspace(-4, -1, 200)
fig, ax = plt.subplots(figsize=(7.5, 4))
for i, fpr in enumerate([0.001, 0.01, 0.05]):
    ax.plot(prev, [precision_from_rates(0.9, fpr, p) for p in prev], color=SERIES[i], label=f"FPR = {fpr:.1%}")
ax.axvline(0.0194, color=INK2, ls=":", lw=1); ax.text(0.021, 0.9, "payments study\n(1.94%)", color=INK2, fontsize=8)
ax.set(xscale="log", xlabel="prevalence (log scale)", ylabel="precision", title="Precision of a TPR = 0.9 detector")
ax.legend(); plt.show()
print(f"TPR 0.9, FPR 1%, prevalence 0.2% -> precision {precision_from_rates(0.9, 0.01, 0.002):.3f}")
"""),
("md", r"""
## 3. ROC-AUC flatters, AP does not

Two simulated detectors on 10,000 cases with 2% positives. Detector A puts a share of the
anomalies at the very top. Detector B ranks nearly all anomalies above the median but rarely at the top.
"""),
("code", r"""
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
rng = np.random.default_rng(1)
n, pi = 10_000, 0.02
yy = (rng.random(n) < pi).astype(int)
sA = rng.normal(0, 1, n); sA[yy == 1] = np.where(rng.random(yy.sum()) < 0.5, rng.normal(4, 0.5, yy.sum()), rng.normal(0.3, 1, yy.sum()))
sB = rng.normal(0, 1, n); sB[yy == 1] = rng.normal(1.6, 0.6, yy.sum())
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, (name, s) in enumerate([("A: sharp top", sA), ("B: broad middle", sB)]):
    f, tp, _ = roc_curve(yy, s); p, r, _ = precision_recall_curve(yy, s)
    ax[0].plot(f, tp, color=SERIES[i], label=f"{name}  ROC-AUC {roc_auc_score(yy, s):.3f}")
    ax[1].plot(r, p, color=SERIES[i], label=f"{name}  AP {average_precision_score(yy, s):.3f}")
ax[0].plot([0, 1], [0, 1], color=INK2, ls=":", lw=1)
ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC: B looks clearly better")
ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall: A owns the top of the list")
for a in ax: a.legend(loc="lower right")
plt.show()
"""),
("md", r"""
B wins on ROC-AUC (0.92 vs 0.76) and loses badly on AP (0.14 vs 0.49). An analyst reviewing B's
top 200 alerts finds mostly normal cases; with A, nearly every one of the top 200 is a real anomaly.
Analysts only ever see the top of the list, so the left part of the PR curve is what matters.
The whitepaper therefore reports **AP, R-precision and recall/precision at a 2% alert budget**.

## 4. Evaluating at an alert budget on the payments benchmark

We load the whitepaper's ledger (87,781 eval-window payments, 454 anomaly events), fit a plain
iForest on the 15 causal features and evaluate it at budgets from 0.25% to 10%. **Row recall**
counts payments. **Event recall** counts an event as caught when any of its rows is alerted;
a structuring event has many rows, an amount spike has one.
"""),
("code", r"""
from sklearn.ensemble import IsolationForest
from features import FEATURES
from course.datasets import load_payments
from course.metrics import recall_at_budget, event_recall, summarize

df = load_payments()
ev = df[df.in_eval_window].reset_index(drop=True)
X, y = ev[FEATURES].to_numpy(), ev.is_anomaly.to_numpy()
iso = IsolationForest(n_estimators=300, max_samples=256, random_state=0, n_jobs=-1).fit(X)
s = -iso.score_samples(X)
pd.Series(summarize(y, s, 0.02, ev.event_id, "iForest")).to_frame("value").T
"""),
("code", r"""
budgets = np.array([0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10])
rr = [recall_at_budget(y, s, b) for b in budgets]
er = [event_recall(ev.event_id, s, b) for b in budgets]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(budgets * 100, rr, "o-", color=SERIES[0], label="row recall")
ax.plot(budgets * 100, er, "o-", color=SERIES[1], label="event recall")
ax.axvline(2, color=INK2, ls=":", lw=1); ax.text(2.1, 0.08, "2% budget\n(1,756 alerts)", color=INK2, fontsize=8)
ax.set(xlabel="alert budget (% of payments reviewed)", ylabel="recall", ylim=(0, 1), title="Recall vs analyst workload")
ax.legend(); plt.show()
"""),
("md", r"""
At 2%, event recall (0.49) is *below* row recall (0.63). Multi-row events such as velocity
bursts and structuring contribute many easy rows, while one-row events (amount spikes, FX
manipulation) are each caught or missed as a whole. A row metric over-weights the families that
happen to have many rows.

## 5. Transductive vs clean-reference fitting

**Transductive** fitting trains on the same (unlabelled, contaminated) rows it scores.
**Inductive** fitting trains on a clean reference: here, the 30-day anomaly-free burn-in.
"""),
("code", r"""
burn = df[~df.in_eval_window]
res = {}
for name, fit_X in [("transductive (fit on eval window)", X), ("clean reference (fit on burn-in)", burn[FEATURES].to_numpy())]:
    aps = [average_precision_score(y, -IsolationForest(n_estimators=300, random_state=sd, n_jobs=-1).fit(fit_X).score_samples(X)) for sd in range(3)]
    res[name] = f"{np.mean(aps):.3f} ± {np.std(aps):.3f}"
pd.Series(res, name="AP over 3 seeds").to_frame()
"""),
("md", r"""
The two protocols are within noise of each other. With about 2% contamination and ψ = 256
sub-samples, each tree sees only around 5 anomalies, so they barely shape the trees. You do not
need a clean reference set to start.

### Key points
* Name the anomaly type before choosing a detector: collective anomalies need aggregates.
* At low prevalence, precision is limited by the FPR more than by the TPR.
* Report AP and recall at the analyst budget, and report event-level recall as well as row-level recall.
"""),
]
