SLUG = "isolation_forest_from_scratch"
OBJECTIVES = [
    "explain the isolation principle: anomalies are few and different, so random cuts isolate them early",
    "derive c(n), the height limit and the score s(x) = 2^(-E[h]/c(psi))",
    "build an isolation tree by hand and read its partition of the plane",
    "check a 100-line from-scratch iForest against scikit-learn",
    "show how sub-sampling counters swamping and masking",
]
PAPER = ("whitepaper §2 (the isolation principle); Liu, Ting & Zhou, *Isolation Forest*, ICDM 2008 and "
         "*Isolation-based anomaly detection*, TKDD 2012 (`papers/pdf/2008_liu_*.pdf`, `2012_liu_*.pdf`). "
         "Implementation: `course/iforest.py`.")

CELLS = [
("md", r"""
## 1. The isolation principle

Most detectors model *normality* (density, distance, reconstruction) and flag what fits badly.
iForest models nothing. It cuts the data at random (pick a feature, then a threshold uniformly
between that feature's min and max) and counts **how many cuts it takes to isolate a point**.
Anomalies are few and different, so they end up alone after few cuts.

Path lengths are normalised by c(n), the expected path length of an unsuccessful search in a
binary search tree of n points:

$$c(n) = 2H(n-1) - \frac{2(n-1)}{n},\qquad H(i) \approx \ln i + 0.5772,\qquad s(x) = 2^{-E[h(x)]/c(\psi)}$$

* E[h] → 0 gives s → 1 (anomaly). E[h] = c(ψ) gives s = 0.5. E[h] → ψ - 1 gives s → 0.
* Trees stop at height ⌈log₂ ψ⌉. A leaf that still holds `size` points adds c(size) to the
  path, which estimates the depth of the subtree that was never built.
"""),
("code", r"""
from course.iforest import c, score_from_path, IsolationForestScratch, IsolationTree
n = np.arange(2, 4097)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(n, c(n), color=SERIES[0], label="c(n)")
ax[0].plot(n, np.log2(n), color=SERIES[1], ls="--", label="log2(n) (height limit)")
ax[0].set(xscale="log", xlabel="n (log scale)", ylabel="path length", title="c(n) grows like 2 ln n")
ax[0].legend()
eh = np.linspace(0, 25, 300)
for i, psi in enumerate([64, 256, 1024]):
    ax[1].plot(eh, score_from_path(eh, psi), color=SERIES[i], label=f"psi = {psi} (c = {c(psi):.2f})")
ax[1].axhline(0.5, color=INK2, ls=":", lw=1)
ax[1].set(xlabel="mean path length E[h]", ylabel="score s", title="Score as a function of path length")
ax[1].legend(); plt.show()
print(f"c(256) = {c(256):.3f}; height limit for psi=256: {int(np.ceil(np.log2(256)))}")
"""),
("md", r"""
## 2. One isolation tree, drawn

Below is one fully grown tree (no height limit) on two Gaussian clusters plus scattered
outliers. The left panel draws its first seven levels of cuts; darker, thicker lines are cuts
made higher in the tree. Outliers sit in large,
empty cells carved out within a few cuts.
"""),
("code", r"""
from course.datasets import toy_2d
from matplotlib.collections import LineCollection
X, y = toy_2d("blobs", n=600, seed=0)
rng = np.random.default_rng(4)
tree = IsolationTree(height_limit=50, rng=rng).fit(X)
segs = [sg for sg in tree.splits_2d() if sg[4] <= 6]     # first 7 levels of cuts
depth = np.array([sg[4] for sg in segs])
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
lc = LineCollection([[(a, b), (c_, d)] for a, b, c_, d, _ in segs], colors=plt.cm.Greys(0.95 - depth / 6 * 0.6),
                    linewidths=1.6 - depth * 0.2)
ax[0].add_collection(lc)
ax[0].scatter(*X[y == 0].T, s=5, c=NORMAL, label="normal"); ax[0].scatter(*X[y == 1].T, s=18, c=ANOMALY, label="outlier", edgecolors="white")
ax[0].set(title="First 7 levels of cuts of one tree", xlim=(X[:, 0].min(), X[:, 0].max()), ylim=(X[:, 1].min(), X[:, 1].max()))
ax[0].legend(loc="lower right"); ax[0].grid(False)
d = tree.path_length(X, adjust=False)
ax[1].hist(d[y == 0], bins=np.arange(0, d.max() + 2), color=NORMAL, alpha=0.8, label="normal", density=True)
ax[1].hist(d[y == 1], bins=np.arange(0, d.max() + 2), color=ANOMALY, alpha=0.8, label="outlier", density=True)
ax[1].set(xlabel="depth at which the point is isolated", ylabel="share of points", title="Outliers are isolated much earlier")
ax[1].legend(); plt.show()
print(f"median depth: normal {np.median(d[y==0]):.0f}, outliers {np.median(d[y==1]):.0f}")
"""),
("md", r"""
One tree is noisy. Averaging h(x) over many random trees converges quickly, as the next plot shows
for one outlier and one central point.
"""),
("code", r"""
forest = IsolationForestScratch(n_trees=300, psi=256, seed=0).fit(X)
H = forest.path_lengths(X)                          # (trees, points)
i_out = np.flatnonzero(y == 1)[np.argmin(H[:, y == 1].mean(0))]
i_norm = np.argmin(np.linalg.norm(X - X[y == 0].mean(0), axis=1))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for idx, lab, col in [(i_out, "an outlier", ANOMALY), (i_norm, "a central normal point", NORMAL)]:
    run = np.cumsum(H[:, idx]) / np.arange(1, H.shape[0] + 1)
    ax.plot(run, color=col, label=f"{lab}: E[h] -> {run[-1]:.2f}")
ax.axhline(c(256), color=INK2, ls=":", lw=1); ax.text(250, c(256) + 0.2, "c(256)", color=INK2, fontsize=8)
ax.set(xlabel="number of trees", ylabel="running mean of h(x)", title="E[h(x)] stabilises after ~100 trees")
ax.legend(); plt.show()
"""),
("md", r"""
## 3. From-scratch vs scikit-learn

`course/iforest.py` is short enough to read in one sitting. We compare its scores with
`sklearn.ensemble.IsolationForest` on the same data: the rank correlation is high, and the
remaining differences come from the random trees.
"""),
("code", r"""
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from course.viz import score_map
s_scratch = forest.score_samples(X)
sk = IsolationForest(n_estimators=300, max_samples=256, random_state=0).fit(X)
s_sk = -sk.score_samples(X)
print(f"ROC-AUC scratch {roc_auc_score(y, s_scratch):.3f} | sklearn {roc_auc_score(y, s_sk):.3f} | "
      f"Spearman(scratch, sklearn) = {spearmanr(s_scratch, s_sk)[0]:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
cs = score_map(ax[0], forest.score_samples, X, y, "From scratch: s(x)", grid=120)
score_map(ax[1], lambda Z: -sk.score_samples(Z), X, y, "scikit-learn: -score_samples(x)", grid=120)
fig.colorbar(cs, ax=ax, shrink=0.8, label="anomaly score"); plt.show()
"""),
("md", r"""
## 4. Swamping, masking and the role of ψ

* **Masking:** a dense *cluster* of anomalies needs many cuts to separate from itself, so its
  members look normal.
* **Swamping:** normal points next to anomalies get isolated early and look anomalous.

Sub-sampling thins both crowds: with ψ = 64 a tree sees only a few members of the anomaly
cluster. Below, 40 tightly clustered anomalies sit next to a Gaussian of 600 normal points.
"""),
("code", r"""
Xc, yc = toy_2d("clustered", n=600, seed=0)
psis = [16, 32, 64, 128, 256, 640]
auc = {p: np.mean([roc_auc_score(yc, -IsolationForest(n_estimators=200, max_samples=p, random_state=s).fit(Xc).score_samples(Xc)) for s in range(5)]) for p in psis}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1.15, 1.15]})
ax[0].plot(list(auc), list(auc.values()), "o-", color=SERIES[0])
ax[0].set_xscale("log"); ax[0].set_xticks(psis, [str(p) for p in psis]); ax[0].minorticks_off()
ax[0].set(xlabel="sub-sample size psi (log)", ylabel="ROC-AUC (5 seeds)", title="Smaller psi un-masks the cluster")
for a, p in zip(ax[1:], [32, 640]):
    m = IsolationForest(n_estimators=200, max_samples=p, random_state=0).fit(Xc)
    score_map(a, lambda Z: -m.score_samples(Z), Xc, yc, f"psi = {p}  (AUC {auc[p]:.2f})", grid=120)
plt.show()
"""),
("md", r"""
### Key points
* Isolation needs no distance or density model. Training costs O(t·ψ·log ψ) and does not grow with n.
* s(x) = 2^(-E[h]/c(ψ)): 0.5 is average and values near 1 are anomalies. The ψ = 256, t = 100
  defaults from 2008 still hold up (the whitepaper finds t ≈ 300 and ψ ∈ [64, 512] best, §6.4).
* Smaller ψ helps against clustered anomalies (masking) and costs some resolution. Very large
  ψ hurts: in the whitepaper, AP degrades at ψ = 8,192.
"""),
]
