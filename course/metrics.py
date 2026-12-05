"""Evaluation for rare-event detection under an analyst alert budget."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def top_k_mask(scores, k: int) -> np.ndarray:
    """Boolean mask of the k highest scores (ties broken by position)."""
    scores = np.asarray(scores)
    mask = np.zeros(len(scores), bool)
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


def budget_k(n: int, budget: float) -> int:
    return max(1, int(round(budget * n)))


def recall_at_budget(y, scores, budget: float = 0.02) -> float:
    y = np.asarray(y)
    flagged = top_k_mask(scores, budget_k(len(y), budget))
    return float(y[flagged].sum() / max(y.sum(), 1))


def precision_at_budget(y, scores, budget: float = 0.02) -> float:
    y = np.asarray(y)
    flagged = top_k_mask(scores, budget_k(len(y), budget))
    return float(y[flagged].mean())


def r_precision(y, scores) -> float:
    """Precision in the top-R, R = number of positives (also = recall at R)."""
    y = np.asarray(y)
    return float(y[top_k_mask(scores, int(y.sum()))].mean())


def event_recall(event_ids, scores, budget: float = 0.02) -> float:
    """Share of anomaly *events* with at least one alerted row.

    ``event_ids`` is -1 for normal rows. A structuring event spread over eight
    payments counts once, so this matches how an investigator experiences recall.
    """
    event_ids = np.asarray(event_ids)
    flagged = top_k_mask(scores, budget_k(len(event_ids), budget))
    events = np.unique(event_ids[event_ids >= 0])
    hit = np.unique(event_ids[flagged & (event_ids >= 0)])
    return float(len(hit) / max(len(events), 1))


def summarize(y, scores, budget: float = 0.02, event_ids=None, name: str = "") -> dict:
    out = dict(model=name, AP=average_precision_score(y, scores), ROC_AUC=roc_auc_score(y, scores),
               R_precision=r_precision(y, scores),
               **{f"recall@{budget:.0%}": recall_at_budget(y, scores, budget),
                  f"precision@{budget:.0%}": precision_at_budget(y, scores, budget)})
    if event_ids is not None:
        out[f"event_recall@{budget:.0%}"] = event_recall(event_ids, scores, budget)
    return out


def leaderboard(y, score_dict: dict, budget: float = 0.02, event_ids=None) -> pd.DataFrame:
    rows = [summarize(y, s, budget, event_ids, name) for name, s in score_dict.items()]
    return pd.DataFrame(rows).set_index("model").sort_values("AP", ascending=False).round(3)


def precision_from_rates(tpr: float, fpr: float, prevalence: float) -> float:
    """Bayes: precision = TPR*pi / (TPR*pi + FPR*(1-pi)). The base-rate fallacy in one line."""
    return tpr * prevalence / (tpr * prevalence + fpr * (1 - prevalence))


def recall_by_group(y, scores, groups, budget: float = 0.02) -> pd.Series:
    """Recall at budget within each anomaly family (normal rows excluded)."""
    flagged = top_k_mask(scores, budget_k(len(y), budget))
    df = pd.DataFrame(dict(y=np.asarray(y), f=flagged, g=np.asarray(groups)))
    df = df[df.y == 1]
    return df.groupby("g").f.mean()


def event_recall_from_flags(event_ids, flags, groups=None):
    """Share of events with at least one flagged row; per group (macro view) if ``groups`` given."""
    d = pd.DataFrame(dict(e=np.asarray(event_ids), f=np.asarray(flags, bool)))
    if groups is not None:
        d["g"] = np.asarray(groups)
    d = d[d.e >= 0]
    if groups is None:
        return float(d.groupby("e").f.max().mean())
    return d.groupby(["g", "e"]).f.max().groupby("g").mean()
