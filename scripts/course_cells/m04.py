SLUG = "deep_if_ecod_and_beyond"
OBJECTIVES = [
    "explain how Deep Isolation Forest gets non-linear cuts from random, untrained networks",
    "implement ECOD from its definition and compare it with PyOD",
    "find the blind spot that ECOD's independence assumption creates",
    "benchmark iForest, EIF, DIF, ECOD, LOF and robust Mahalanobis on a small real dataset",
    "place zero-shot foundation models and LLM detectors (2024-26) in context",
]
PAPER = ("whitepaper §3.2 (wider landscape), §6.2; Xu et al. 2023 (DIF), Li et al. 2022 (ECOD), "
         "Han et al. 2022 (ADBench), Shen et al. 2025 (FoMo-0D), Li et al. 2024 (LLM AD). "
         "Implementations: `course/baselines.py` (ECOD from scratch), `pyod`.")

CELLS = [
("md", r"""
## 1. Deep Isolation Forest

DIF (Xu, Pang, Wang & Wang, TKDE 2023) sends the data through **many randomly initialised
neural networks, which are never trained**, and grows an isolation forest in each random
representation. An axis-parallel cut in a random non-linear space is a curved cut in the original
space. DIF keeps isolation's training-free character and gains flexible boundaries, at a large
compute cost: about 4 minutes per seed on 87k payments, against under a second for EIF.
"""),
("code", r"""
from pyod.models.dif import DIF
from pyod.models.ecod import ECOD
from isotree import IsolationForest as IsoTree
from sklearn.preprocessing import StandardScaler
from course.datasets import toy_2d
from course.viz import score_map
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
X, _ = toy_2d("sine", n=600, seed=1)
Xs = StandardScaler().fit(X)
models = {
    "iForest": IsoTree(ndim=1, ntrees=200, random_seed=0).fit(X).predict,
    "Extended IF": IsoTree(ndim=2, ntrees=200, random_seed=0).fit(X).predict,
}
dif = DIF(n_ensemble=20, n_estimators=6, hidden_neurons=[64, 32], random_state=0, device="cpu").fit(Xs.transform(X))
models["Deep IF"] = lambda Z: dif.decision_function(Xs.transform(Z))
for a, (name, f) in zip(ax, models.items()):
    score_map(a, f, X, None, name, grid=90, pad=2.5)
plt.tight_layout(); plt.show()
"""),
("md", r"""
## 2. ECOD from scratch

ECOD (Li et al., TKDE 2022) treats each feature separately. For every point and feature it
computes the empirical left-tail probability F̂(x) = P(X ≤ x) and right-tail probability
P(X ≥ x). Tail probabilities multiply under an independence assumption, so their -log values add up:

$$O_{left}(x) = -\sum_j \log \hat F_j(x_j),\quad O_{right}(x) = -\sum_j \log(1-\hat F_j(x_j)),\quad O = \max(O_{left}, O_{right}, O_{auto})$$

O_auto uses, for each feature, the tail that its skewness points to. ECOD has no hyperparameters
and no randomness, and each feature's contribution doubles as an explanation.
"""),
("code", r"""
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from course.baselines import ecod_scores, mahalanobis_scores
from course.datasets import load_breast_cancer_ad
Xb, yb, names = load_breast_cancer_ad()
mine, parts = ecod_scores(Xb, return_parts=True)
pyod_s = ECOD().fit(Xb).decision_scores_
print(f"breast cancer: from-scratch ECOD AUC {roc_auc_score(yb, mine):.3f}, PyOD ECOD AUC {roc_auc_score(yb, pyod_s):.3f}, "
      f"Spearman {spearmanr(mine, pyod_s)[0]:.3f}")
print("(PyOD's current release combines the tails slightly differently from the paper's Algorithm 1, hence rho < 1.)")
top = np.argmax(mine)
contrib = pd.Series(parts["per_feature"][top], index=names).sort_values(ascending=False).head(6)
contrib.to_frame("-log tail prob, top-scored sample")
"""),
("md", r"""
### ECOD's blind spot: dependence

ECOD scores each feature's tail separately, so it cannot see a combination in which every value
is common but the *pair* is rare. Here two features are strongly correlated, and the anomalies
lie off the diagonal with ordinary marginal values.
"""),
("code", r"""
rng = np.random.default_rng(0)
cov = [[1, 0.95], [0.95, 1]]
Xn = rng.multivariate_normal([0, 0], cov, 800)
Xa = rng.multivariate_normal([0, 0], [[0.3, -0.25], [-0.25, 0.3]], 25) + np.array([[1.2, -1.2]]) * rng.choice([-1, 1], (25, 1))
Xd, yd = np.vstack([Xn, Xa]), np.r_[np.zeros(800), np.ones(25)].astype(int)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
dets = {"ECOD (marginal tails)": lambda Z: ecod_scores(np.vstack([Xd, Z]))[len(Xd):],
        "Extended IF": IsoTree(ndim=2, ntrees=200, random_seed=0).fit(Xd).predict,
        "robust Mahalanobis": None}
from sklearn.covariance import MinCovDet
mcd = MinCovDet(random_state=0).fit(Xd); dets["robust Mahalanobis"] = mcd.mahalanobis
for a, (name, f) in zip(ax, dets.items()):
    score_map(a, f, Xd, yd, f"{name}: AUC {roc_auc_score(yd, f(Xd)):.2f}", grid=80)
plt.tight_layout(); plt.show()
"""),
("md", r"""
Payments are full of such combinations (amount × segment, hour × country). This is the
whitepaper's argument for keeping a joint, multivariate detector in the stack.

## 3. A small real benchmark: Wisconsin breast cancer

We use the ODDS-style protocol: all 357 benign samples plus 21 malignant ones (5.6%). It is
small, real, and bundled with scikit-learn, so no download is needed. Detectors are fit without
labels, over 5 seeds.
"""),
("code", r"""
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
Xbs = StandardScaler().fit_transform(Xb)
def run(seed):
    return {
        "iForest": -IsolationForest(n_estimators=300, random_state=seed).fit(Xb).score_samples(Xb),
        "Extended IF": IsoTree(ndim=3, ntrees=300, random_seed=seed).fit(Xb).predict(Xb),
        "IF density": IsoTree(ndim=1, ntrees=300, scoring_metric="density", random_seed=seed).fit(Xb).predict(Xb),
        "Deep IF": DIF(n_ensemble=20, random_state=seed, device="cpu").fit(Xbs).decision_scores_,
        "ECOD (scratch)": ecod_scores(Xb),
        "LOF (k=20)": -LocalOutlierFactor(n_neighbors=20).fit(Xbs).negative_outlier_factor_,
        "robust Mahalanobis": mahalanobis_scores(Xbs, robust=True, seed=seed),
    }
res = []
for seed in range(5):
    for name, s in run(seed).items():
        res.append(dict(model=name, seed=seed, AP=average_precision_score(yb, s), ROC_AUC=roc_auc_score(yb, s)))
res = pd.DataFrame(res)
tab = res.groupby("model")[["AP", "ROC_AUC"]].agg(["mean", "std"]).sort_values(("AP", "mean"), ascending=False)
tab.round(3)
"""),
("code", r"""
m = tab[("AP", "mean")]; sd = tab[("AP", "std")].fillna(0)
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(m.index[::-1], m.values[::-1], xerr=sd.values[::-1], color=NORMAL, height=0.6, error_kw=dict(ecolor=INK2, lw=1))
ax.axvline(yb.mean(), color=INK2, ls=":", lw=1); ax.text(yb.mean() + 0.01, -0.45, "random = prevalence", color=INK2, fontsize=8)
ax.set(xlabel="average precision (5 seeds)", title="Breast cancer (ODDS protocol), unsupervised"); plt.show()
"""),
("md", r"""
Density-scored IF and parameter-free ECOD lead here. Deep IF, the most sophisticated model, is
the worst: with 378 samples, 30 correlated features and default settings, its random
representations scramble the signal. The ranking is different from the payments benchmark,
where Extended IF and density IF led and ECOD was mid-table. This matches ADBench (Han et al.,
2022): **no unsupervised detector wins everywhere**. Benchmark on your own data, and do not
assume the most complex model wins.

## 4. Where the field is heading (2024-26)

* **Zero-shot foundation models.** FoMo-0D (Shen, Wen & Akoglu, TMLR 2025) is a transformer
  pre-trained on synthetic outlier-detection tasks. It scores a new table in one forward pass,
  with no fitting and no hyperparameter search.
* **LLMs as detectors.** Li et al. (2024) serialise rows as text and ask an LLM which ones are
  anomalous. ReTabAD (ICLR 2026) restores column semantics such as names and descriptions, so
  that models can use domain knowledge.
* **Model selection.** PyOD 2 uses an LLM to pick a detector from dataset metadata.

These matter most when labels for validation are scarce. They do not remove the need for good
features or for evaluation at the alert budget. Treat them as additional detectors to fuse
(M07), validated on your own data.

### Key points
* DIF gives non-linear boundaries and unusual strengths (currency mismatch and FX on payments)
  at high cost, and it can fail badly on small datasets.
* ECOD is a fast, parameter-free baseline. It is blind to anomalies that only show up in feature combinations.
* Benchmark on several datasets and seeds before trusting a leaderboard.
"""),
]
