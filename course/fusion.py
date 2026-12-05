"""Combining detectors and lifting row scores to cases."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def to_rank(scores) -> np.ndarray:
    """Map scores to (0, 1] by rank: scales of different detectors become comparable."""
    s = np.asarray(scores, dtype=float)
    return rankdata(s) / len(s)


def mean_rank(*scores) -> np.ndarray:
    """Consensus fusion: rewards rows that several detectors agree on."""
    return np.mean([to_rank(s) for s in scores], axis=0)


def max_rank(*scores) -> np.ndarray:
    """Union fusion: keeps whatever any single detector ranks highly (diverse blind spots)."""
    return np.max([to_rank(s) for s in scores], axis=0)


def zscore_mean(*scores) -> np.ndarray:
    return np.mean([(np.asarray(s) - np.mean(s)) / (np.std(s) + 1e-12) for s in scores], axis=0)


def case_scores(scores, case_keys: pd.DataFrame | pd.Series, how: str = "max") -> np.ndarray:
    """Give every row its case's aggregate score (case = e.g. customer-day).

    Alerting on cases means an investigator reviews the whole customer-day when
    any payment in it looks odd: collective patterns such as structuring are
    caught even if no single payment ranks highly by itself.
    """
    keys = case_keys if isinstance(case_keys, pd.Series) else case_keys.astype(str).agg("|".join, axis=1)
    s = pd.Series(np.asarray(scores, dtype=float), index=keys.index)
    return s.groupby(keys.to_numpy()).transform(how).to_numpy()


def top_case_flags(scores, case_keys: pd.Series, k: int) -> np.ndarray:
    """Row flags when the top-k *cases* (by max row score) are alerted.

    This is the whitepaper's case-level protocol: the workload is k alerts either
    way, but an alert is a customer-day instead of a single payment, so a 15-payment
    velocity burst uses one alert slot instead of fifteen.
    """
    s = pd.Series(np.asarray(scores, dtype=float), index=case_keys.index)
    case_max = s.groupby(case_keys.to_numpy()).max()
    top = set(case_max.nlargest(k).index)
    return case_keys.isin(top).to_numpy()
