"""Isolation Forest (Liu, Ting & Zhou 2008) and Extended Isolation Forest
(Hariri, Carrasco Kind & Brunner 2019), written from scratch for teaching.

The implementation follows the papers directly:

* each tree is grown on a sub-sample of ``psi`` points, to a height limit of
  ``ceil(log2 psi)``;
* a split picks a random feature and a uniform threshold between that
  feature's min and max in the node (iForest), or a random hyperplane through
  a random point of the node's bounding box (EIF, ``extension_level > 0``);
* the path length of x is the depth of its leaf plus ``c(size)``, the expected
  depth of the unbuilt subtree below a leaf that still holds ``size`` points;
* the score is ``s(x) = 2 ** (-E[h(x)] / c(psi))``: close to 1 is anomalous,
  about 0.5 or below is normal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EULER_GAMMA = 0.5772156649015329


def harmonic(i):
    """Approximate harmonic number H(i) = ln(i) + Euler's constant."""
    return np.log(i) + EULER_GAMMA


def c(n):
    """Average path length of an unsuccessful BST search among n points.

    c(n) = 2 H(n-1) - 2 (n-1) / n for n > 2, c(2) = 1, c(n<=1) = 0.
    Used both to normalise scores and to correct leaves cut off by the height limit.
    """
    n_arr = np.asarray(n, dtype=float)
    out = np.zeros_like(n_arr)
    out[n_arr == 2] = 1.0
    big = n_arr > 2
    out[big] = 2.0 * harmonic(n_arr[big] - 1.0) - 2.0 * (n_arr[big] - 1.0) / n_arr[big]
    return out if out.ndim else float(out)


@dataclass
class Node:
    size: int
    depth: int
    lo: np.ndarray            # bounding box of the node (for plotting)
    hi: np.ndarray
    leaf: bool = False
    feature: int = -1         # axis-parallel split
    normal: np.ndarray | None = None   # oblique split (EIF)
    point: np.ndarray | float | None = None
    left: int = -1
    right: int = -1


@dataclass
class IsolationTree:
    height_limit: int
    extension_level: int = 0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    nodes: list[Node] = field(default_factory=list)

    # ---------------------------------------------------------------- growing
    def fit(self, X: np.ndarray) -> "IsolationTree":
        self.nodes = []
        self._grow(X, 0, X.min(0).astype(float), X.max(0).astype(float))
        return self

    def _goes_left(self, node: Node, X: np.ndarray) -> np.ndarray:
        if node.normal is None:
            return X[:, node.feature] < node.point
        return (X - node.point) @ node.normal <= 0

    def _grow(self, X, depth, lo, hi) -> int:
        node_id = len(self.nodes)
        node = Node(size=len(X), depth=depth, lo=lo, hi=hi)
        self.nodes.append(node)
        if len(X) <= 1 or depth >= self.height_limit:
            node.leaf = True
            return node_id
        mins, maxs = X.min(0), X.max(0)
        if np.all(maxs <= mins):          # all points identical: cannot split
            node.leaf = True
            return node_id
        d = X.shape[1]
        if self.extension_level == 0:
            candidates = np.flatnonzero(maxs > mins)
            q = int(self.rng.choice(candidates))
            node.feature, node.point = q, float(self.rng.uniform(mins[q], maxs[q]))
        else:
            normal = self.rng.normal(size=d)
            n_zero = d - self.extension_level - 1
            if n_zero > 0:
                normal[self.rng.choice(d, n_zero, replace=False)] = 0.0
            node.normal, node.point = normal, self.rng.uniform(mins, maxs)
        left = self._goes_left(node, X)
        lo_l, hi_l, lo_r, hi_r = lo, hi.copy(), lo.copy(), hi
        if node.normal is None:     # child boxes are only exact for axis splits
            hi_l[node.feature] = node.point
            lo_r[node.feature] = node.point
        node.left = self._grow(X[left], depth + 1, lo_l, hi_l)
        node.right = self._grow(X[~left], depth + 1, lo_r, hi_r)
        return node_id

    # --------------------------------------------------------------- scoring
    def path_length(self, X: np.ndarray, adjust: bool = True) -> np.ndarray:
        """h(x): leaf depth, plus c(leaf size) when ``adjust`` is True."""
        out = np.empty(len(X))
        stack = [(0, np.arange(len(X)))]
        while stack:
            node_id, idx = stack.pop()
            if idx.size == 0:
                continue
            node = self.nodes[node_id]
            if node.leaf:
                out[idx] = node.depth + (c(node.size) if adjust else 0.0)
                continue
            left = self._goes_left(node, X[idx])
            stack.append((node.left, idx[left]))
            stack.append((node.right, idx[~left]))
        return out

    def splits_2d(self) -> list[tuple[float, float, float, float, int]]:
        """Line segments (x0, y0, x1, y1, depth) of an axis-parallel 2-D tree."""
        segs = []
        for node in self.nodes:
            if node.leaf or node.normal is not None:
                continue
            if node.feature == 0:
                segs.append((node.point, node.lo[1], node.point, node.hi[1], node.depth))
            else:
                segs.append((node.lo[0], node.point, node.hi[0], node.point, node.depth))
        return segs


class IsolationForestScratch:
    """Minimal iForest / EIF.

    Parameters
    ----------
    n_trees : number of trees t (the paper's default is 100)
    psi : sub-sample size (default 256)
    extension_level : 0 gives the classic axis-parallel iForest; d-1 gives a
        fully extended EIF with random hyperplanes in all d dimensions.
    """

    def __init__(self, n_trees: int = 100, psi: int = 256, extension_level: int = 0,
                 seed: int | None = 0):
        self.n_trees, self.psi, self.extension_level = n_trees, psi, extension_level
        self.rng = np.random.default_rng(seed)

    def fit(self, X: np.ndarray) -> "IsolationForestScratch":
        X = np.asarray(X, dtype=float)
        if self.extension_level > X.shape[1] - 1:
            raise ValueError("extension_level must be <= n_features - 1")
        self.psi_ = min(self.psi, len(X))
        self.height_limit_ = int(np.ceil(np.log2(max(self.psi_, 2))))
        self.trees_ = []
        for _ in range(self.n_trees):
            sample = X[self.rng.choice(len(X), self.psi_, replace=False)]
            tree = IsolationTree(self.height_limit_, self.extension_level, self.rng)
            self.trees_.append(tree.fit(sample))
        return self

    def path_lengths(self, X: np.ndarray) -> np.ndarray:
        """Matrix (n_trees, n_samples) of h(x) per tree."""
        X = np.asarray(X, dtype=float)
        return np.vstack([t.path_length(X) for t in self.trees_])

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score s(x) in (0, 1]; higher means more anomalous."""
        eh = self.path_lengths(X).mean(0)
        return 2.0 ** (-eh / c(self.psi_))

    def fit_score(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).score_samples(X)


def score_from_path(mean_path_length, psi):
    """s = 2^(-E[h]/c(psi)), exposed separately for quizzes and plots."""
    return 2.0 ** (-np.asarray(mean_path_length, dtype=float) / c(psi))
