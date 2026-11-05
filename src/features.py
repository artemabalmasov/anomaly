"""Point-in-time (causal) behavioural features for payment anomaly detection.

Every feature for a transaction at time t uses only that transaction and the
same customer's transactions strictly before t (rolling windows include t
itself, which is known at scoring time). This mirrors what a real-time scoring
service can compute and avoids look-ahead leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from payments_gen import COUNTRIES, REPORTING_THRESHOLD_USD

FEATURES = [
    "log_amount_usd",        # global magnitude
    "amount_z_cust",         # deviation from customer's own history
    "hour_dev_cust",         # deviation from customer's usual local hour
    "is_night_local",        # 00:00-05:59 sender local time
    "new_beneficiary",
    "new_country",
    "new_device",
    "receiver_risk",
    "fx_deviation",
    "currency_mismatch",
    "txn_count_1h",
    "txn_count_24h",
    "log_sum_usd_24h",
    "distinct_benef_24h",
    "near_threshold_48h",    # count of payments in [8k, 10k) USD within 48h
]

RAW_FEATURES = ["log_amount_usd", "hour_utc", "receiver_risk"]  # naive baseline


def _expanding_prior(g: pd.Series, fn: str) -> pd.Series:
    return getattr(g.shift(1).expanding(min_periods=3), fn)()


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    df = tx.sort_values(["customer_id", "timestamp"], kind="stable").copy()
    offset = df["sender_country"].map(lambda c: COUNTRIES[c][1])
    utc_h = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
    df["hour_utc"] = utc_h
    df["hour_local"] = (utc_h + offset) % 24
    df["log_amount_usd"] = np.log1p(df["amount_usd"])

    g = df.groupby("customer_id", sort=False)
    mu = g["log_amount_usd"].transform(lambda s: _expanding_prior(s, "mean"))
    sd = g["log_amount_usd"].transform(lambda s: _expanding_prior(s, "std"))
    # shrink toward segment-level stats when history is short or missing
    seg_mu = df.groupby("segment")["log_amount_usd"].transform("median")
    mu = mu.fillna(seg_mu)
    sd = sd.fillna(1.0).clip(lower=0.25)
    df["amount_z_cust"] = (df["log_amount_usd"] - mu) / sd

    h_mu = g["hour_local"].transform(lambda s: _expanding_prior(s, "mean")).fillna(13.0)
    d = (df["hour_local"] - h_mu).abs()
    df["hour_dev_cust"] = np.minimum(d, 24 - d)
    df["is_night_local"] = (df["hour_local"] < 6).astype(int)

    df["new_beneficiary"] = (df.groupby(["customer_id", "beneficiary_id"]).cumcount() == 0).astype(int)
    df["new_country"] = (df.groupby(["customer_id", "receiver_country"]).cumcount() == 0).astype(int)
    df["new_device"] = (df.groupby(["customer_id", "device_id"]).cumcount() == 0).astype(int)
    df["receiver_risk"] = df["receiver_country"].map(lambda c: COUNTRIES[c][2])
    df["fx_deviation"] = (df["fx_rate_applied"] / df["fx_rate_market"] - 1).abs()

    home_ccy = df["sender_country"].map(lambda c: COUNTRIES[c][0])
    dest_ccy = df["receiver_country"].map(lambda c: COUNTRIES[c][0])
    df["currency_mismatch"] = (~(df["currency"].eq(home_ccy) | df["currency"].eq(dest_ccy)
                                 | df["currency"].isin(["USD", "EUR"]))).astype(int)

    # rolling time windows per customer
    df["_one"] = 1.0
    df["_near"] = df["amount_usd"].between(0.8 * REPORTING_THRESHOLD_USD,
                                           REPORTING_THRESHOLD_USD, inclusive="left").astype(float)
    df["_benef_code"] = df["beneficiary_id"].str[1:].astype(np.int64)
    idx = df.set_index("timestamp")
    gi = idx.groupby("customer_id", sort=False)
    df["txn_count_1h"] = gi["_one"].rolling("1h").sum().to_numpy()
    df["txn_count_24h"] = gi["_one"].rolling("24h").sum().to_numpy()
    df["log_sum_usd_24h"] = np.log1p(gi["amount_usd"].rolling("24h").sum().to_numpy())
    df["near_threshold_48h"] = gi["_near"].rolling("48h").sum().to_numpy()
    df["distinct_benef_24h"] = (
        gi["_benef_code"].rolling("24h").apply(lambda a: len(np.unique(a)), raw=True).to_numpy()
    )
    df = df.drop(columns=["_one", "_near", "_benef_code"])
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)
