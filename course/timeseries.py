"""Anomaly detection on time series of aggregates (counts, volumes, values).

Aggregates are dominated by structure that is *expected*: trend, weekly and
daily seasonality, holidays, month-end effects. Detection therefore is
"forecast the expected value, then judge the residual". The tools here:

* ``robust_decompose``  - rolling-median trend + median seasonal profile + residual
* ``ewma_chart``        - exponentially weighted moving average control chart
* ``cusum``             - two-sided tabular CUSUM (Page 1954) for small persistent shifts
* ``poisson_pvalues`` / ``negbin_pvalues`` - tail probabilities for counts
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .baselines import MAD_TO_SD, robust_z


def robust_decompose(y, period: int, trend_window: int | None = None, log: bool = False) -> pd.DataFrame:
    """Additive decomposition that a handful of anomalies cannot distort.

    trend    = centred rolling median over ``trend_window`` (default 2*period+1)
    seasonal = median of the detrended series at each phase of the cycle
    resid    = y - trend - seasonal;  rz = robust z-score of resid
    With ``log=True`` the decomposition is multiplicative (on log1p scale),
    which suits counts whose seasonal swing grows with the level.
    """
    y = pd.Series(np.asarray(y, dtype=float))
    v = np.log1p(y) if log else y
    tw = trend_window or 2 * period + 1
    trend = v.rolling(tw, center=True, min_periods=period).median()
    detr = v - trend
    phase = np.arange(len(v)) % period
    seasonal_profile = detr.groupby(phase).median()
    seasonal_profile -= seasonal_profile.mean()
    seasonal = seasonal_profile.reindex(phase).to_numpy()
    resid = v - trend - seasonal
    return pd.DataFrame(dict(y=y, trend=trend, seasonal=seasonal, resid=resid,
                             rz=robust_z(resid.to_numpy())))


def ewma_chart(x, lam: float = 0.2, L: float = 3.0, n_train: int | None = None) -> pd.DataFrame:
    """EWMA chart: z_t = lam*x_t + (1-lam)*z_{t-1}; limits mu +/- L*sigma*sqrt(lam/(2-lam)(1-(1-lam)^2t)).

    mu and sigma come from the first ``n_train`` points (the in-control phase).
    Small ``lam`` = long memory = sensitive to small persistent shifts, slow on spikes.
    """
    x = np.asarray(x, dtype=float)
    n_train = n_train or len(x) // 3
    mu, sigma = np.median(x[:n_train]), np.median(np.abs(x[:n_train] - np.median(x[:n_train]))) * MAD_TO_SD
    z = np.empty_like(x)
    prev = mu
    for t, xt in enumerate(x):
        prev = lam * xt + (1 - lam) * prev
        z[t] = prev
    t = np.arange(1, len(x) + 1)
    half = L * sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    return pd.DataFrame(dict(x=x, ewma=z, ucl=mu + half, lcl=mu - half,
                             alarm=(z > mu + half) | (z < mu - half)))


def cusum(z, k: float = 0.5, h: float = 5.0, reset: bool = True) -> pd.DataFrame:
    """Two-sided tabular CUSUM on a standardised series z (in-control mean 0, sd 1).

    S+_t = max(0, S+_{t-1} + z_t - k);  S-_t = max(0, S-_{t-1} - z_t - k); alarm when S > h.
    k is half the shift (in sd) you want to detect fastest; h trades false alarms
    against detection delay (k=0.5, h=5 gives an in-control ARL of about 465).
    """
    z = np.asarray(z, dtype=float)
    sp = np.zeros_like(z)
    sn = np.zeros_like(z)
    alarm = np.zeros(len(z), bool)
    a = b = 0.0
    for t, zt in enumerate(z):
        a, b = max(0.0, a + zt - k), max(0.0, b - zt - k)
        sp[t], sn[t] = a, b
        if a > h or b > h:
            alarm[t] = True
            if reset:
                a = b = 0.0
    return pd.DataFrame(dict(z=z, s_pos=sp, s_neg=sn, alarm=alarm))


def first_alarm_delay(alarm, start: int) -> float:
    """Number of steps from ``start`` to the first alarm at or after it (inf if none)."""
    idx = np.flatnonzero(np.asarray(alarm)[start:])
    return float(idx[0]) if idx.size else np.inf


def poisson_pvalues(k, mu, side: str = "upper") -> np.ndarray:
    """P(K >= k) (upper) or P(K <= k) (lower) under Poisson(mu)."""
    k, mu = np.asarray(k), np.asarray(mu, dtype=float)
    return stats.poisson.sf(k - 1, mu) if side == "upper" else stats.poisson.cdf(k, mu)


def negbin_params(mean, var):
    """scipy (n, p) for a negative binomial with the given mean and variance (> mean)."""
    mean, var = np.asarray(mean, dtype=float), np.asarray(var, dtype=float)
    var = np.maximum(var, mean * 1.0001)
    p = mean / var
    n = mean * p / (1 - p)
    return n, p


def negbin_pvalues(k, mean, var, side: str = "upper") -> np.ndarray:
    n, p = negbin_params(mean, var)
    k = np.asarray(k)
    return stats.nbinom.sf(k - 1, n, p) if side == "upper" else stats.nbinom.cdf(k, n, p)


def shingle(y, width: int) -> np.ndarray:
    """Sliding windows of length ``width``: turns subsequences into points."""
    y = np.asarray(y, dtype=float)
    return np.lib.stride_tricks.sliding_window_view(y, width)
