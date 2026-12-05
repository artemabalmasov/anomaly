"""Anomalies that only exist in aggregate.

Row-level detectors judge one payment at a time. Many important anomalies are
properties of a *set* of rows:

* collective  - eight payments of $9.5k in two days (structuring); each is normal
* distributional - a merchant's ticket-size distribution changes shape, its mean doesn't
* rate        - a small merchant's chargeback rate is high, but is it noise?
* digit-level - fabricated amounts break Benford's law
* cube-level  - one corridor x channel cell spikes while the grand total looks flat

Tools in this module:

* ``group_profile``      - turn each group (customer-day, merchant-week, ...) into a feature vector
* ``mmd_rbf`` / ``mmd_permutation_test`` - kernel two-sample test between distributions
* ``distribution_shift_table`` - KS and Wasserstein distance of each group vs a reference
* ``benford_*``          - first-digit test with Nigrini's MAD conformity bands
* ``funnel_limits``, ``beta_binomial_eb`` - rates of entities of very different sizes
* ``adtributor``         - root-cause drill-down in a multi-dimensional cube (Bhagwan et al., NSDI 2014)
* ``cube_scan``          - score every slice of a cube at every level of aggregation
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from .baselines import robust_z

# ---------------------------------------------------------------- group profiles


def group_profile(df: pd.DataFrame, group_cols, value_col: str, extra: dict | None = None,
                  threshold: float | None = None) -> pd.DataFrame:
    """Summary-statistic vector per group: size, total, location, spread, shape, tails.

    ``threshold`` adds the share of values in [0.8*threshold, threshold), the
    signature of structuring under a reporting limit. ``extra`` maps output
    name -> (column, aggfunc) for domain features (e.g. distinct beneficiaries).
    """
    v = df[value_col]
    tmp = df.assign(_round=np.isclose(v % 100, 0).astype(float))
    if threshold is not None:
        tmp["_near"] = ((v >= 0.8 * threshold) & (v < threshold)).astype(float)
    g = tmp.groupby(group_cols)
    gv = g[value_col]
    out = pd.DataFrame({
        "n": gv.size(),
        "log_total": np.log1p(gv.sum()),
        "log_mean": np.log1p(gv.mean()),
        "cv": (gv.std() / gv.mean()).fillna(0),
        "log_max_over_median": np.log((gv.max() + 1) / (gv.median() + 1)),
        "share_round_100": g["_round"].mean(),
    })
    if threshold is not None:
        out["share_near_threshold"] = g["_near"].mean()
    for name, (col, fn) in (extra or {}).items():
        out[name] = g[col].agg(fn)
    return out


# ---------------------------------------------------------------- distributions


def _rbf(A, B, gamma):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0))


def median_heuristic_gamma(X, Y) -> float:
    Z = np.vstack([X, Y])
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    med = np.median(d[np.triu_indices(len(Z), 1)])
    return 1.0 / (2 * med ** 2 + 1e-12)


def mmd_rbf(X, Y, gamma: float | None = None) -> float:
    """Unbiased squared Maximum Mean Discrepancy with a Gaussian kernel (Gretton et al. 2012)."""
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    Y = np.asarray(Y, dtype=float).reshape(len(Y), -1)
    gamma = gamma or median_heuristic_gamma(X, Y)
    kxx, kyy, kxy = _rbf(X, X, gamma), _rbf(Y, Y, gamma), _rbf(X, Y, gamma)
    m, n = len(X), len(Y)
    return float((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
                 + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean())


def mmd_permutation_test(X, Y, n_perm: int = 200, seed: int = 0) -> tuple[float, float]:
    """(MMD^2, permutation p-value)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    Y = np.asarray(Y, dtype=float).reshape(len(Y), -1)
    gamma = median_heuristic_gamma(X, Y)
    obs = mmd_rbf(X, Y, gamma)
    Z = np.vstack([X, Y])
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(Z))
        null.append(mmd_rbf(Z[p[:len(X)]], Z[p[len(X):]], gamma))
    return obs, float((1 + np.sum(np.array(null) >= obs)) / (1 + n_perm))


def distribution_shift_table(df: pd.DataFrame, group_col: str, value_col: str,
                             reference: np.ndarray) -> pd.DataFrame:
    """Per-group KS statistic, KS p-value and Wasserstein distance against ``reference``."""
    rows = {}
    for g, v in df.groupby(group_col)[value_col]:
        ks = stats.ks_2samp(v, reference)
        rows[g] = dict(n=len(v), ks=ks.statistic, ks_p=ks.pvalue,
                       wasserstein=stats.wasserstein_distance(v, reference),
                       mean_shift=v.mean() - np.mean(reference))
    return pd.DataFrame(rows).T.sort_values("ks", ascending=False)


# ---------------------------------------------------------------- Benford

BENFORD = np.log10(1 + 1 / np.arange(1, 10))
NIGRINI_MAD_BANDS = {"close conformity": 0.006, "acceptable": 0.012, "marginal": 0.015}


def first_digit(x) -> np.ndarray:
    x = np.abs(np.asarray(x, dtype=float))
    x = x[x > 0]
    return (x / 10 ** np.floor(np.log10(x))).astype(int)


def benford_test(x) -> dict:
    """Chi-square and mean absolute deviation (MAD) of first-digit shares vs Benford.

    Use MAD rather than the chi-square p-value with large samples: with 100k
    amounts any tiny deviation is 'significant'. Nigrini's first-digit bands:
    MAD < 0.006 close, < 0.012 acceptable, < 0.015 marginal, else nonconformity.
    """
    d = first_digit(x)
    counts = np.bincount(d, minlength=10)[1:10]
    obs = counts / counts.sum()
    chi2, p = stats.chisquare(counts, BENFORD * counts.sum())
    mad = float(np.abs(obs - BENFORD).mean())
    verdict = next((k for k, v in NIGRINI_MAD_BANDS.items() if mad < v), "nonconformity")
    return dict(n=int(counts.sum()), chi2=float(chi2), p=float(p), mad=mad, verdict=verdict, observed=obs)


# ---------------------------------------------------------------- rates


def funnel_limits(n, p0: float, z: float = 3.0):
    """Binomial control limits p0 +/- z*sqrt(p0(1-p0)/n) for entities of size n."""
    n = np.asarray(n, dtype=float)
    se = np.sqrt(p0 * (1 - p0) / n)
    return np.clip(p0 - z * se, 0, 1), np.clip(p0 + z * se, 0, 1)


def beta_binomial_eb(k, n) -> tuple[float, float]:
    """Method-of-moments Beta(a, b) prior for rates k/n across entities.

    The between-entity variance of raw rates contains binomial noise p(1-p)/n;
    subtract its average to get the variance of the *true* rates.
    """
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    r = k / n
    m = k.sum() / n.sum()
    var_obs = np.average((r - m) ** 2, weights=n)
    # with weights n, the average binomial-noise contribution is m(1-m)/mean(n)
    var_true = max(var_obs - m * (1 - m) / np.mean(n), 1e-8)
    s = m * (1 - m) / var_true - 1
    return m * s, (1 - m) * s


def eb_posterior(k, n, a: float, b: float, threshold: float | None = None) -> pd.DataFrame:
    """Posterior mean rate (shrunk toward the population) and P(rate > threshold)."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    out = pd.DataFrame(dict(k=k, n=n, raw_rate=k / n, post_mean=(a + k) / (a + b + n)))
    if threshold is not None:
        out["p_exceed"] = stats.beta.sf(threshold, a + k, b + n - k)
    return out


# ---------------------------------------------------------------- cubes


def adtributor(actual: pd.DataFrame, expected: pd.DataFrame, dims, value: str = "value",
               t_eep: float = 0.1, t_ep: float = 0.67, top: int = 3) -> pd.DataFrame:
    """Root-cause candidates for a change in a total (Bhagwan et al., NSDI 2014).

    For each dimension and element i with forecast f_i and actual a_i:
      explanatory power EP_i = (a_i - f_i) / (A - F)  - share of the total change it explains
      surprise S_i = JS-divergence term between p_i = f_i/F and q_i = a_i/A - how much its share moved
    Within a dimension, take elements in order of surprise whose EP > t_eep until
    their summed EP exceeds t_ep; rank dimensions by the summed surprise of the set.
    Succinctness: an explanation with few elements in one dimension is preferred.
    """
    A, F = actual[value].sum(), expected[value].sum()
    rows = []
    for dim in dims:
        a = actual.groupby(dim)[value].sum()
        f = expected.groupby(dim)[value].sum().reindex(a.index).fillna(0)
        p, q = f / F, a / A
        m = (p + q) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            s = 0.5 * (np.where(p > 0, p * np.log(p / m), 0) + np.where(q > 0, q * np.log(q / m), 0))
        ep = (a - f) / (A - F) if A != F else a * 0
        tab = pd.DataFrame(dict(actual=a, expected=f, EP=ep, surprise=s)).sort_values("surprise", ascending=False)
        chosen, cum = [], 0.0
        for elem, r in tab.iterrows():
            if r.EP > t_eep:
                chosen.append(elem)
                cum += r.EP
                if cum > t_ep:
                    break
        if cum > t_ep:
            rows.append(dict(dimension=dim, elements=chosen, EP=cum,
                             surprise=tab.loc[chosen, "surprise"].sum()))
    out = pd.DataFrame(rows, columns=["dimension", "elements", "EP", "surprise"])
    return out.sort_values("surprise", ascending=False).head(top).reset_index(drop=True)


def cube_scan(df: pd.DataFrame, dims, time_col: str, value: str, at, period: int = 7,
              max_depth: int = 2) -> pd.DataFrame:
    """Robust z of the value at time ``at`` for every slice at every level of the cube.

    For each combination of up to ``max_depth`` dimensions and each slice, the
    expected value is the median of the same weekday over the history, and the
    scale is a robust (MAD) estimate of that slice's own residuals. Shows the
    masking effect: a big relative spike in a small slice vanishes in the total.
    """
    rows = []
    levels = [()] + [c for d in range(1, max_depth + 1) for c in combinations(dims, d)]
    for lvl in levels:
        if lvl:
            g = df.groupby([*lvl, time_col])[value].sum().unstack(list(range(len(lvl))))
        else:
            g = df.groupby(time_col)[value].sum().to_frame("TOTAL")
        g = g.sort_index().fillna(0)
        hist = g[g.index < at]
        same_dow = hist[(hist.index.day_of_week == pd.Timestamp(at).day_of_week)]
        expected = same_dow.tail(8).median()
        resid_hist = hist - hist.rolling(period * 4, min_periods=period).median()
        scale = resid_hist.sub(resid_hist.median()).abs().median() * 1.4826
        obs = g.loc[at]
        for key in g.columns:
            name = "TOTAL" if not lvl else " & ".join(
                f"{d}={v}" for d, v in zip(lvl, key if isinstance(key, tuple) else (key,)))
            rows.append(dict(level=len(lvl), slice=name, observed=obs[key], expected=expected[key],
                             rel_change=obs[key] / max(expected[key], 1e-9) - 1,
                             z=(obs[key] - expected[key]) / max(scale[key], 1e-9)))
    return pd.DataFrame(rows).sort_values("z", key=np.abs, ascending=False).reset_index(drop=True)


def robust_z_by_group(df: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    """Robust z of each row relative to its own group (contextual anomaly)."""
    return df.groupby(group_col)[value_col].transform(lambda v: pd.Series(robust_z(v.to_numpy()), v.index))
