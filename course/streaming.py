"""Streams: Robust Random Cut Forest and sliding-window isolation.

``RobustRandomCutForest`` is a *batch* construction of RRCF (Guha et al., ICML
2016): the cut dimension is drawn with probability proportional to its range
(unlike iForest's uniform choice), trees are grown until every point is
isolated, and the score is collusive displacement (CoDisp): roughly, how many
points would change depth if x were removed, maximised over x's ancestors so a
small *group* of colluding anomalies is still exposed. The production algorithm
also inserts and deletes points incrementally; here we rebuild per window,
which gives the same distribution of trees and is easier to read.
"""
from __future__ import annotations

import numpy as np


class RandomCutTree:
    def __init__(self, X: np.ndarray, rng: np.random.Generator):
        self.parent, self.left, self.right, self.size = [], [], [], []
        self.leaf_of = np.empty(len(X), int)
        root = self._new(-1, len(X))
        stack = [(root, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            pts = X[idx]
            lo, hi = pts.min(0), pts.max(0)
            span = hi - lo
            if len(idx) == 1 or span.sum() == 0:      # leaf (duplicates share a leaf)
                self.leaf_of[idx] = node
                continue
            dim = rng.choice(len(span), p=span / span.sum())
            cut = rng.uniform(lo[dim], hi[dim])
            go_left = pts[:, dim] <= cut
            if go_left.all() or not go_left.any():     # cut at the max: retry this node
                stack.append((node, idx))
                continue
            l = self._new(node, int(go_left.sum()))
            r = self._new(node, int((~go_left).sum()))
            self.left[node], self.right[node] = l, r
            stack += [(l, idx[go_left]), (r, idx[~go_left])]

    def _new(self, parent: int, size: int) -> int:
        self.parent.append(parent)
        self.left.append(-1)
        self.right.append(-1)
        self.size.append(size)
        return len(self.size) - 1

    def codisp(self, i: int) -> float:
        node, best = self.leaf_of[i], 0.0
        while self.parent[node] != -1:
            par = self.parent[node]
            sib = self.right[par] if self.left[par] == node else self.left[par]
            best = max(best, self.size[sib] / self.size[node])
            node = par
        return best


class RobustRandomCutForest:
    def __init__(self, n_trees: int = 40, tree_size: int = 256, seed: int = 0):
        self.n_trees, self.tree_size = n_trees, tree_size
        self.rng = np.random.default_rng(seed)

    def fit_score(self, X: np.ndarray) -> np.ndarray:
        """Average CoDisp over trees; each tree holds a random subset of the points."""
        X = np.asarray(X, dtype=float)
        n = len(X)
        total, counts = np.zeros(n), np.zeros(n)
        for _ in range(self.n_trees):
            idx = self.rng.choice(n, min(self.tree_size, n), replace=False)
            tree = RandomCutTree(X[idx], self.rng)
            for local, i in enumerate(idx):
                total[i] += tree.codisp(local)
                counts[i] += 1
        return total / np.maximum(counts, 1)


def sliding_window_scores(X: np.ndarray, make_detector, window: int, step: int):
    """Inductive streaming: fit on the trailing ``window`` rows, score the next ``step``.

    ``make_detector()`` returns an object with ``fit`` and ``score_samples``
    (higher = more anomalous). Rows before the first full window get NaN.
    """
    X = np.asarray(X, dtype=float)
    out = np.full(len(X), np.nan)
    for start in range(window, len(X), step):
        det = make_detector().fit(X[start - window:start])
        out[start:start + step] = det.score_samples(X[start:start + step])
    return out
