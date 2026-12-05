"""Non-tree baselines written from scratch: ECOD, robust z-scores, Mahalanobis."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, skew

MAD_TO_SD = 1.4826  # MAD * 1.4826 estimates the standard deviation under normality


def robust_z(x, center=None, scale=None, eps=1e-9):
    """(x - median) / (1.4826 * MAD). One extreme value cannot inflate the scale."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x) if center is None else center
    mad = np.nanmedian(np.abs(x - med)) * MAD_TO_SD if scale is None else scale
    return (x - med) / max(mad, eps)


def classic_z(x):
    x = np.asarray(x, dtype=float)
    return (x - np.nanmean(x)) / max(np.nanstd(x), 1e-9)


def ecod_scores(X: np.ndarray, return_parts: bool = False):
    """ECOD (Li et al., TKDE 2022), as in Algorithm 1 of the paper.

    For each feature, compute left- and right-tail empirical CDF values of every
    point; the outlier score sums -log tail probabilities across features (a
    naive-Bayes-style independence assumption). Three aggregates are formed:
    left tails, right tails, and a skewness-chosen tail per feature; the final
    score is their maximum. No parameters, no training loop.
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    f_left = rankdata(X, method="max", axis=0) / n           # P(X <= x)
    f_right = rankdata(-X, method="max", axis=0) / n         # P(X >= x)
    u_left, u_right = -np.log(f_left), -np.log(f_right)
    sk = skew(X, axis=0)
    u_auto = np.where(sk < 0, u_left, u_right)
    o_left, o_right, o_auto = u_left.sum(1), u_right.sum(1), u_auto.sum(1)
    score = np.maximum.reduce([o_left, o_right, o_auto])
    if return_parts:
        return score, dict(per_feature=np.maximum(u_left, u_right), left=o_left,
                           right=o_right, auto=o_auto)
    return score


def mahalanobis_scores(X: np.ndarray, robust: bool = True, seed: int = 0) -> np.ndarray:
    """Squared Mahalanobis distance; MCD-based when ``robust`` (sklearn MinCovDet)."""
    from sklearn.covariance import EmpiricalCovariance, MinCovDet
    est = MinCovDet(random_state=seed) if robust else EmpiricalCovariance()
    return est.fit(X).mahalanobis(X)
