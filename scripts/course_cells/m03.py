SLUG = "forest_variants"
OBJECTIVES = [
    "see the axis-parallel artefacts of iForest and how Extended IF's random hyperplanes remove them",
    "know what SCiForest, Fair-Cut Forest and density scoring change, and when each helps",
    "benchmark the variants on payments and read per-family recall rather than one AP number",
    "recognise over-specialisation from guided splits",
]
PAPER = ("whitepaper §3.1 (isolation-forest family), §6.1-6.2 (results); Hariri et al. 2019 (EIF), "
         "Liu et al. 2010 (SCiForest), Cortes 2021 (Fair-Cut, density). "
         "Implementations: `course/iforest.py` (EIF from scratch) and `isotree`.")

CELLS = [
("md", r"""
## 1. The axis-parallel artefact

iForest cuts are always perpendicular to an axis, so cells are rectangles. On a round blob the
score map shows a bright "cross": regions that share an x-range or y-range with the data look
denser than they are. **Extended IF** (Hariri et al., 2019) cuts with a random hyperplane:
normal vector n ~ N(0, I) and intercept p drawn uniformly inside the node's bounding box, with
x going left if (x-p)·n ≤ 0. The extension level sets how many coordinates of n are non-zero.
Level 0 is iForest and level d-1 is fully oblique.
"""),
("code", r"""
from course.iforest import IsolationForestScratch
from course.datasets import toy_2d
from course.viz import score_map
fig, ax = plt.subplots(2, 2, figsize=(11.5, 9.5))
for r, kind in enumerate(["single", "sine"]):
    X, y = toy_2d(kind, n=600, seed=1)
    for col, ext in enumerate([0, 1]):
        f = IsolationForestScratch(n_trees=200, psi=256, extension_level=ext, seed=0).fit(X)
        score_map(ax[r, col], f.score_samples, X, None, f"{kind}: {'iForest (ext 0)' if ext == 0 else 'Extended IF (ext 1)'}", grid=110, pad=2.5)
plt.tight_layout(); plt.show()
"""),
("md", r"""
With ext 0 the blob grows score "arms" along the axes, and on the sine curve the gaps between
the waves score as normal. With ext 1 the score map follows the data's shape.

## 2. The isotree family

| variant | change | isotree settings used in the whitepaper |
|---|---|---|
| iForest | uniform feature + threshold | `ndim=1` |
| **Extended IF** | random hyperplanes | `ndim=3` |
| **SCiForest** | try 10 random hyperplanes and keep the one with the best *separation gain* (aimed at clustered anomalies) | `ndim=2, ntry=10, prob_pick_avg_gain=1` |
| **Fair-Cut Forest** | choose the threshold that best balances pooled spread on both sides | `ndim=2, sample_size=32, prob_pick_pooled_gain=1` |
| **density scoring** | score by how few sample points share x's leaf relative to the leaf's size, not by depth | `scoring_metric="density"` |

First, the clustered-anomaly toy problem that SCiForest was designed for:
"""),
("code", r"""
from isotree import IsolationForest as IsoTree
from sklearn.metrics import roc_auc_score
VARIANTS = {
    "iForest": dict(ndim=1),
    "Extended IF": dict(ndim=2),
    "SCiForest": dict(ndim=2, ntry=10, prob_pick_avg_gain=1, penalize_range=True, coefs="normal", max_depth=8),
    "Fair-Cut Forest": dict(ndim=2, sample_size=32, prob_pick_pooled_gain=1, coefs="normal"),
    "IF density": dict(ndim=1, scoring_metric="density"),
}
def iso(params, seed=0, ntrees=300):
    base = dict(sample_size=256, ntrees=ntrees, missing_action="fail", random_seed=seed, nthreads=-1)
    return IsoTree(**{**base, **params})
Xc, yc = toy_2d("clustered", n=600, seed=0)
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, (name, p) in zip(ax, VARIANTS.items()):
    m = iso(p).fit(Xc)
    score_map(a, m.predict, Xc, yc, f"{name} (AUC {roc_auc_score(yc, m.predict(Xc)):.2f})", grid=90)
plt.tight_layout(); plt.show()
"""),
("md", r"""
## 3. The variants on the payments benchmark

The same 15 causal features as the whitepaper, three seeds per model.
"""),
("code", r"""
import time
from features import FEATURES
from course.datasets import load_payments
from course.metrics import leaderboard, recall_by_group
ev = load_payments(eval_only=True)
X, y = ev[FEATURES].to_numpy(), ev.is_anomaly.to_numpy()
scores, rows = {}, []
from sklearn.metrics import average_precision_score
for name, p in VARIANTS.items():
    t0 = time.time()
    runs = [iso({**p, "ndim": 3} if name == "Extended IF" else p, seed=s).fit(X).predict(X) for s in range(3)]
    scores[name] = runs[0]
    rows.append(dict(model=name, AP_mean=np.mean([average_precision_score(y, r) for r in runs]),
                     AP_sd=np.std([average_precision_score(y, r) for r in runs]), seconds_per_run=(time.time() - t0) / 3))
pd.DataFrame(rows).set_index("model").round(3).join(leaderboard(y, scores, 0.02, ev.event_id).drop(columns="AP"))
"""),
("code", r"""
rec = pd.DataFrame({m: recall_by_group(y, s, ev.anomaly_type, 0.02) for m, s in scores.items()})
fig, ax = plt.subplots(figsize=(9, 4.2))
im = ax.imshow(rec.to_numpy(), cmap="seq_blue", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(rec.shape[1]), rec.columns, rotation=20); ax.set_yticks(range(rec.shape[0]), rec.index)
for i in range(rec.shape[0]):
    for j in range(rec.shape[1]):
        v = rec.iat[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "#191919")
ax.grid(False); ax.set_title("Row recall at 2% budget by anomaly family")
fig.colorbar(im, ax=ax, shrink=0.8); plt.show()
"""),
("md", r"""
How to read this:

* Here "iForest" is isotree's `ndim=1` model (AP ≈ 0.72); scikit-learn's iForest gets 0.698 (M01).
* **Extended IF and density scoring** add 2-5 AP points over iForest. Extended IF is also the
  only variant that catches FX manipulation (0.78): an FX deviation combined with a normal amount
  is an oblique pattern. In the whitepaper they
  also had about ten times less seed-to-seed variance (AP sd ≤ 0.001 against 0.023).
* **SCiForest's** low AP hides a perfect column. Its gain-guided hyperplanes lock onto the most
  separable direction (`receiver_risk`), so it finds every high-risk corridor and starves the
  other families. Guided splitting trades breadth for depth.
* No variant catches **amount spikes**. M05 explains why.

### Key points
* Prefer oblique or density-scored forests (Extended IF, density IF) as the default. They are
  as fast as iForest, more accurate and more stable.
* Always look at recall per family. One AP number hides over-specialised detectors, and those
  are often useful as fusion partners (M07).
"""),
]
