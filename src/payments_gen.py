"""Synthetic international payments generator with labelled, injected anomalies.

The generator simulates a population of customers (retail, SME, corporate) who
send cross-border payments to a stable set of beneficiaries. Each customer has
a behavioural profile (typical amount, active hours, preferred corridors,
channels, devices). Anomalies are injected *only* in the evaluation window so
that a burn-in period of clean history is available for causal (point-in-time)
feature engineering.

Anomaly taxonomy (``anomaly_type``):

* ``amount_spike``         - point anomaly: amount 8-40x the customer's norm.
* ``structuring``          - collective: several payments just below the
                             10k USD reporting threshold within ~48h.
* ``high_risk_corridor``   - contextual: payment to a high-risk jurisdiction
                             via a new beneficiary.
* ``account_takeover``     - contextual + point: new device, local night time,
                             new beneficiary in a new country, elevated amount.
* ``velocity_burst``       - collective: 10-20 payments within ~1h to distinct
                             new beneficiaries (mule fan-out / card testing).
* ``fx_manipulation``      - applied FX rate deviates 4-15% from market.
* ``currency_mismatch``    - payment in a third currency unrelated to either
                             party (layering signal), otherwise normal.

All country/currency data is illustrative; the "high-risk" list is a toy list
for simulation only and is not a compliance statement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# code: (currency, utc_offset_hours, risk_tier 0=low 1=medium 3=high, weight as sender)
COUNTRIES: dict[str, tuple[str, float, int, float]] = {
    "US": ("USD", -5, 0, 0.22), "GB": ("GBP", 0, 0, 0.12), "DE": ("EUR", 1, 0, 0.10),
    "FR": ("EUR", 1, 0, 0.07), "NL": ("EUR", 1, 0, 0.04), "CH": ("CHF", 1, 0, 0.03),
    "JP": ("JPY", 9, 0, 0.05), "SG": ("SGD", 8, 0, 0.04), "HK": ("HKD", 8, 0, 0.04),
    "CA": ("CAD", -5, 0, 0.05), "AU": ("AUD", 10, 0, 0.04), "IN": ("INR", 5.5, 1, 0.06),
    "AE": ("AED", 4, 1, 0.04), "MX": ("MXN", -6, 1, 0.04), "BR": ("BRL", -3, 1, 0.03),
    "PH": ("PHP", 8, 1, 0.02), "NG": ("NGN", 1, 1, 0.005), "ZA": ("ZAR", 2, 1, 0.005),
    # toy high-risk jurisdictions (never senders in the simulation)
    "IR": ("USD", 3.5, 3, 0.0), "MM": ("USD", 6.5, 3, 0.0), "KP": ("USD", 9, 3, 0.0),
}
HIGH_RISK = [c for c, v in COUNTRIES.items() if v[2] == 3]
NORMAL_DEST = [c for c, v in COUNTRIES.items() if v[2] < 3]

USD_PER_UNIT = {
    "USD": 1.0, "EUR": 1.08, "GBP": 1.27, "CHF": 1.13, "JPY": 0.0067, "SGD": 0.74,
    "HKD": 0.128, "CAD": 0.73, "AUD": 0.66, "INR": 0.012, "AED": 0.272, "MXN": 0.055,
    "BRL": 0.18, "PHP": 0.0175, "NGN": 0.00065, "ZAR": 0.054,
}

SEGMENTS = {  # share, median USD, log-sd, monthly txn rate, channels
    "retail": (0.70, 300.0, 0.8, 3.0, ["mobile", "web", "card"]),
    "sme": (0.25, 3_000.0, 0.9, 8.0, ["web", "swift", "api"]),
    "corporate": (0.05, 40_000.0, 1.0, 20.0, ["swift", "api"]),
}
PURPOSES = ["family_support", "goods", "services", "salary", "investment", "travel"]
REPORTING_THRESHOLD_USD = 10_000.0

ANOMALY_TYPES = [
    "amount_spike", "structuring", "high_risk_corridor", "account_takeover",
    "velocity_burst", "fx_manipulation", "currency_mismatch",
]


@dataclass
class GeneratorConfig:
    n_customers: int = 5_000
    days: int = 120
    burn_in_days: int = 30
    start: str = "2026-01-01"
    anomaly_rate: float = 0.02  # approx. fraction of eval-window rows that are anomalous
    seed: int = 7


class PaymentsGenerator:
    def __init__(self, config: GeneratorConfig | None = None):
        self.cfg = config or GeneratorConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.t0 = pd.Timestamp(self.cfg.start, tz="UTC")
        self.eval_start = self.t0 + pd.Timedelta(days=self.cfg.burn_in_days)
        self._benef_seq = 0

    # ------------------------------------------------------------------ profiles
    def _new_benef(self, country: str) -> tuple[str, str]:
        self._benef_seq += 1
        return f"B{self._benef_seq:07d}", country

    def _customers(self) -> pd.DataFrame:
        rng, n = self.rng, self.cfg.n_customers
        senders = [c for c in COUNTRIES if COUNTRIES[c][3] > 0]
        w = np.array([COUNTRIES[c][3] for c in senders])
        seg_names = list(SEGMENTS)
        seg_p = np.array([SEGMENTS[s][0] for s in seg_names])
        rows = []
        for i in range(n):
            seg = rng.choice(seg_names, p=seg_p / seg_p.sum())
            _, med, lsd, rate, channels = SEGMENTS[seg]
            home = rng.choice(senders, p=w / w.sum())
            # 1-3 preferred destination corridors (mostly international)
            dests = [d for d in NORMAL_DEST if d != home]
            k = rng.integers(1, 4)
            corridors = list(rng.choice(dests, size=k, replace=False))
            if rng.random() < 0.15:
                corridors.append(home)  # some domestic activity
            n_benef = int(rng.integers(2, 6 if seg == "retail" else 16))
            benefs = [self._new_benef(rng.choice(corridors)) for _ in range(n_benef)]
            rows.append(dict(
                customer_id=f"C{i:05d}", segment=seg, home_country=home,
                median_usd=med * float(np.exp(rng.normal(0, 0.6))), log_sd=lsd,
                rate_per_day=rate / 30 * float(np.exp(rng.normal(0, 0.5))),
                active_hour=float(np.clip(rng.normal(13, 2.5), 8, 20)),
                channels=list(rng.choice(channels, size=min(2, len(channels)), replace=False)),
                devices=[f"D{i:05d}_{j}" for j in range(int(rng.integers(1, 3)))],
                beneficiaries=benefs,
                benef_weights=rng.dirichlet(np.ones(n_benef) * 0.8),
            ))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _local_to_utc(day: pd.Timestamp, local_hour: float, offset: float) -> pd.Timestamp:
        return day + pd.Timedelta(hours=float(local_hour - offset))

    def _pick_currency(self, home: str, dest: str) -> str:
        r = self.rng.random()
        if r < 0.005:  # benign third-currency invoicing (e.g. CHF/JPY-denominated contracts)
            return str(self.rng.choice(list(USD_PER_UNIT)))
        if r < 0.70:
            return COUNTRIES[home][0]
        if r < 0.90:
            return COUNTRIES[dest][0]
        return "USD"

    def _row(self, c, ts, benef, amount_usd, currency=None, device=None, channel=None,
             fx_dev=None, purpose=None, atype="normal"):
        rng = self.rng
        dest = benef[1]
        currency = currency or self._pick_currency(c.home_country, dest)
        market = USD_PER_UNIT[currency]
        fx_dev = fx_dev if fx_dev is not None else rng.normal(0, 0.003)
        applied = market * (1 + fx_dev)
        amount = round(amount_usd / applied, 2)
        return dict(
            timestamp=ts, customer_id=c.customer_id, segment=c.segment,
            sender_country=c.home_country, beneficiary_id=benef[0],
            receiver_country=dest, currency=currency, amount=amount,
            amount_usd=round(amount * applied, 2), fx_rate_applied=applied,
            fx_rate_market=market,
            channel=channel or rng.choice(c.channels),
            device_id=device or rng.choice(c.devices),
            purpose=purpose or rng.choice(PURPOSES),
            is_anomaly=int(atype != "normal"), anomaly_type=atype,
        )

    def _normal_amount(self, c) -> float:
        return float(c.median_usd * np.exp(self.rng.normal(0, c.log_sd)))

    def _normal_ts(self, c) -> pd.Timestamp:
        day = self.t0 + pd.Timedelta(days=int(self.rng.integers(0, self.cfg.days)))
        hour = float(np.clip(self.rng.normal(c.active_hour, 2.0), 0, 23.99))
        return self._local_to_utc(day, hour, COUNTRIES[c.home_country][1])

    def _eval_ts(self, c, local_hour=None) -> pd.Timestamp:
        span = self.cfg.days - self.cfg.burn_in_days
        day = self.eval_start + pd.Timedelta(days=int(self.rng.integers(0, span - 2)))
        hour = local_hour if local_hour is not None else float(
            np.clip(self.rng.normal(c.active_hour, 2.0), 0, 23.99))
        return self._local_to_utc(day, hour, COUNTRIES[c.home_country][1])

    def _usual_benef(self, c):
        idx = self.rng.choice(len(c.beneficiaries), p=c.benef_weights)
        return c.beneficiaries[idx]

    # ------------------------------------------------------------------ anomalies
    def _inject(self, kind: str, c, normal_rows: list[dict]) -> list[dict]:
        rng = self.rng
        out: list[dict] = []
        if kind == "amount_spike":
            out.append(self._row(c, self._eval_ts(c), self._usual_benef(c),
                                 self._normal_amount(c) * rng.uniform(8, 40), atype=kind))
        elif kind == "structuring":
            ts0 = self._eval_ts(c)
            dest = rng.choice([b[1] for b in c.beneficiaries])
            targets = [self._usual_benef(c)] + [self._new_benef(dest) for _ in range(2)]
            for _ in range(int(rng.integers(4, 9))):
                ts = ts0 + pd.Timedelta(hours=float(rng.uniform(0, 48)))
                b = targets[int(rng.integers(0, len(targets)))]
                out.append(self._row(c, ts, b, rng.uniform(8_500, 9_950), atype=kind))
        elif kind == "high_risk_corridor":
            b = self._new_benef(rng.choice(HIGH_RISK))
            out.append(self._row(c, self._eval_ts(c), b,
                                 self._normal_amount(c) * rng.uniform(1, 4),
                                 currency="USD", atype=kind))
        elif kind == "account_takeover":
            dests = [d for d in NORMAL_DEST if d not in {x[1] for x in c.beneficiaries}]
            b = self._new_benef(rng.choice(dests))
            ts = self._eval_ts(c, local_hour=float(rng.uniform(1, 5)))
            out.append(self._row(c, ts, b, self._normal_amount(c) * rng.uniform(3, 10),
                                 device=f"DX{rng.integers(1e9)}", channel="web",
                                 atype=kind))
        elif kind == "velocity_burst":
            ts0 = self._eval_ts(c)
            dest = rng.choice(NORMAL_DEST)
            for _ in range(int(rng.integers(10, 21))):
                ts = ts0 + pd.Timedelta(minutes=float(rng.uniform(0, 60)))
                out.append(self._row(c, ts, self._new_benef(dest),
                                     self._normal_amount(c) * rng.uniform(0.3, 1.0),
                                     atype=kind))
        elif kind == "fx_manipulation":
            sign = rng.choice([-1, 1])
            # pick a foreign currency so a rate is actually applied
            ccy = rng.choice([k for k in USD_PER_UNIT if k != "USD"])
            out.append(self._row(c, self._eval_ts(c), self._usual_benef(c),
                                 self._normal_amount(c), currency=ccy,
                                 fx_dev=sign * rng.uniform(0.04, 0.15), atype=kind))
        elif kind == "currency_mismatch":
            b = self._usual_benef(c)
            exclude = {COUNTRIES[c.home_country][0], COUNTRIES[b[1]][0], "USD", "EUR"}
            ccy = rng.choice([k for k in USD_PER_UNIT if k not in exclude])
            out.append(self._row(c, self._eval_ts(c), b, self._normal_amount(c),
                                 currency=ccy, atype=kind))
        else:
            raise ValueError(kind)
        return out

    # ------------------------------------------------------------------ main
    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (transactions, customers)."""
        rng = self.rng
        cust = self._customers()
        rows: list[dict] = []
        for c in cust.itertuples(index=False):
            n = rng.poisson(c.rate_per_day * self.cfg.days)
            for _ in range(max(n, 3)):
                rows.append(self._row(c, self._normal_ts(c), self._usual_benef(c),
                                      self._normal_amount(c)))
        n_eval_normal = sum(r["timestamp"] >= self.eval_start for r in rows)
        # mean rows per anomaly event (collective types emit several rows)
        rows_per_event = {"structuring": 6.5, "velocity_burst": 15}
        mean_rows = np.mean([rows_per_event.get(k, 1) for k in ANOMALY_TYPES])
        n_events = int(self.cfg.anomaly_rate * n_eval_normal / mean_rows)
        # equal number of *events* per type
        kinds = np.resize(ANOMALY_TYPES, n_events)
        rng.shuffle(kinds)
        victims = rng.choice(len(cust), size=n_events, replace=True)
        for r in rows:
            r["event_id"] = -1
        for ev, (kind, vi) in enumerate(zip(kinds, victims)):
            for r in self._inject(str(kind), cust.iloc[vi], rows):
                r["event_id"] = ev
                rows.append(r)

        df = pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)
        df.insert(0, "txn_id", [f"T{i:08d}" for i in range(len(df))])
        df["in_eval_window"] = df["timestamp"] >= self.eval_start
        return df, cust


def generate(n_customers: int = 5_000, days: int = 120, burn_in_days: int = 30,
             anomaly_rate: float = 0.015, seed: int = 7):
    """Convenience wrapper. Returns (transactions, customers)."""
    cfg = GeneratorConfig(n_customers=n_customers, days=days, burn_in_days=burn_in_days,
                          anomaly_rate=anomaly_rate, seed=seed)
    return PaymentsGenerator(cfg).generate()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--customers", type=int, default=5_000)
    p.add_argument("--days", type=int, default=120)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/payments.csv")
    a = p.parse_args()
    tx, _ = generate(a.customers, a.days, seed=a.seed)
    tx.to_csv(a.out, index=False)
    print(f"wrote {len(tx):,} rows ({tx.is_anomaly.sum():,} anomalous) to {a.out}")
    print(tx.anomaly_type.value_counts().to_string())
