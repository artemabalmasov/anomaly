"""Offline change-point detection for shifts in the mean.

A level shift (a corridor's volume permanently up 40% after a new partner bank
goes live) is not an outlier: after a few days the new level *is* normal. The
questions are "when did it change?" and "is the change real?". Both methods minimise

    sum over segments of SSE(segment) + penalty * (number of change points)

with the Gaussian mean-change cost SSE = sum (x - segment mean)^2.
``pelt`` is exact (Killick, Fearnhead & Eckley 2012); ``binary_segmentation``
is the classic greedy approximation.
"""
from __future__ import annotations

import numpy as np


class _Cost:
    def __init__(self, x):
        x = np.asarray(x, dtype=float)
        self.s1 = np.concatenate([[0.0], np.cumsum(x)])
        self.s2 = np.concatenate([[0.0], np.cumsum(x * x)])

    def __call__(self, a: int, b: int) -> float:
        """SSE of x[a:b] around its own mean."""
        n = b - a
        s = self.s1[b] - self.s1[a]
        return float(self.s2[b] - self.s2[a] - s * s / n)


def pelt(x, penalty: float, min_size: int = 2) -> list[int]:
    """Exact penalised segmentation (PELT). Returns change-point indices (segment starts)."""
    n = len(x)
    cost = _Cost(x)
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, int)
    candidates = [0]
    for t in range(min_size, n + 1):
        valid = [s for s in candidates if t - s >= min_size]
        vals = [F[s] + cost(s, t) + penalty for s in valid]
        best = int(np.argmin(vals))
        F[t], last[t] = vals[best], valid[best]
        # pruning: s can never be optimal again once F[s] + cost(s, t) > F[t]
        candidates = [s for s in candidates if t - s < min_size or F[s] + cost(s, t) <= F[t]]
        candidates.append(t)
    cps, t = [], n
    while t > 0:
        t = last[t]
        if t > 0:
            cps.append(t)
    return sorted(cps)


def binary_segmentation(x, penalty: float, min_size: int = 2, max_cps: int = 20) -> list[int]:
    """Greedy: split the segment with the largest SSE reduction while it beats ``penalty``."""
    n = len(x)
    cost = _Cost(x)
    segments, cps = [(0, n)], []
    while len(cps) < max_cps:
        best = (0.0, None, None)
        for a, b in segments:
            if b - a < 2 * min_size:
                continue
            whole = cost(a, b)
            for t in range(a + min_size, b - min_size + 1):
                gain = whole - cost(a, t) - cost(t, b)
                if gain > best[0]:
                    best = (gain, t, (a, b))
        gain, t, seg = best
        if t is None or gain <= penalty:
            break
        segments.remove(seg)
        segments += [(seg[0], t), (t, seg[1])]
        cps.append(t)
    return sorted(cps)


def bic_penalty(x, n_params_per_cp: int = 2) -> float:
    """BIC-style penalty: k * sigma^2 * log(n), sigma from a robust differencing estimate."""
    x = np.asarray(x, dtype=float)
    sigma = np.median(np.abs(np.diff(x))) * 1.4826 / np.sqrt(2)
    return n_params_per_cp * sigma ** 2 * np.log(len(x))


def segment_means(x, cps) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    bounds = [0, *cps, len(x)]
    out = np.empty_like(x)
    for a, b in zip(bounds[:-1], bounds[1:]):
        out[a:b] = x[a:b].mean()
    return out
