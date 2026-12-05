"""Explaining isolation-based alerts.

* ``counterfactual_attribution`` - model-agnostic: how much does the score fall
  when one feature is reset to a typical value? (the method used in the whitepaper)
* ``path_attribution`` - DIFFI-style: credit features that isolate a point
  early in the tree. A simplified version of Carletti et al. (2020); it keeps
  the two key ingredients (1/depth weighting and split imbalance) but not the
  exact normalisation of the paper.
* ``lofo`` - leave-one-feature-out ablation of a detector's AP.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .iforest import IsolationForestScratch


def counterfactual_attribution(score_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray,
                               rows: np.ndarray, reference: np.ndarray | None = None,
                               feature_names=None) -> pd.DataFrame:
    """Score drop when each feature of each row is replaced by ``reference`` (default median)."""
    X = np.asarray(X, dtype=float)
    reference = np.median(X, 0) if reference is None else reference
    base = score_fn(X[rows])
    drops = np.zeros((len(rows), X.shape[1]))
    for j in range(X.shape[1]):
        Xc = X[rows].copy()
        Xc[:, j] = reference[j]
        drops[:, j] = base - score_fn(Xc)
    names = feature_names if feature_names is not None else [f"x{j}" for j in range(X.shape[1])]
    return pd.DataFrame(drops, index=rows, columns=names)


def path_attribution(forest: IsolationForestScratch, X: np.ndarray, feature_names=None) -> pd.DataFrame:
    """Per-point feature credit from axis-parallel isolation paths (DIFFI-style).

    Walking x down each tree, every split on feature j adds
    ``imbalance(node) / h(x)``, where imbalance is 1 - min(n_l, n_r)/max(n_l, n_r)
    measured on the training sub-sample: a split that cleanly cuts x off from the
    bulk early on earns the most credit. Rows are normalised to sum to one.
    """
    X = np.asarray(X, dtype=float)
    credit = np.zeros(X.shape)
    for tree in forest.trees_:
        h = tree.path_length(X)
        for i, x in enumerate(X):
            node = tree.nodes[0]
            while not node.leaf:
                nl, nr = tree.nodes[node.left].size, tree.nodes[node.right].size
                imbalance = 1 - min(nl, nr) / max(nl, nr, 1)
                credit[i, node.feature] += imbalance / h[i]
                node = tree.nodes[node.left] if x[node.feature] < node.point else tree.nodes[node.right]
    credit /= np.maximum(credit.sum(1, keepdims=True), 1e-12)
    names = feature_names if feature_names is not None else [f"x{j}" for j in range(X.shape[1])]
    return pd.DataFrame(credit, columns=names)


def lofo(fit_score: Callable[[np.ndarray], np.ndarray], X: pd.DataFrame, y) -> pd.Series:
    """AP change when each column is dropped (positive = the feature was hurting)."""
    base = average_precision_score(y, fit_score(X.to_numpy()))
    out = {}
    for col in X.columns:
        out[col] = average_precision_score(y, fit_score(X.drop(columns=col).to_numpy())) - base
    return pd.Series(out, name="delta_AP").sort_values(ascending=False)
