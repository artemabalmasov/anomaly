"""Datasets for the course.

* ``toy_2d``           - 2-D point clouds that make isolation geometry visible
* ``load_payments``    - the whitepaper's synthetic payments ledger + causal features
* ``make_cube``        - synthetic daily payment aggregates (corridor x channel x segment)
                         with seven labelled aggregate-level anomalies
* ``make_merchant_rates`` - chargeback counts for merchants of very different sizes
* ``make_ledgers``     - per-entity amount ledgers, some fabricated (Benford)
* ``load_nyc_taxi``    - NAB's NYC taxi demand series (real data, 5 labelled events)
* ``load_breast_cancer_ad`` - a small real tabular benchmark in ODDS style
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import COURSE_DIR, ROOT

# ------------------------------------------------------------------ toy 2-D


def toy_2d(kind: str = "blobs", n: int = 600, seed: int = 0):
    """Return (X, y) with y=1 for planted anomalies.

    blobs      - two Gaussian clusters + scattered uniform outliers
    clustered  - one cluster + a tight, dense group of anomalies (masking test)
    single     - one isotropic Gaussian, no anomalies (shows iForest's axis artefacts)
    sine       - points along a sine wave (EIF vs iForest score maps)
    """
    rng = np.random.default_rng(seed)
    if kind == "blobs":
        a = rng.normal([-2, -2], 0.6, size=(n // 2, 2))
        b = rng.normal([2, 1.5], 0.9, size=(n // 2, 2))
        out = rng.uniform(-6, 6, size=(25, 2))
        X = np.vstack([a, b, out])
        y = np.r_[np.zeros(n), np.ones(25)]
    elif kind == "clustered":
        a = rng.normal(0, 1, size=(n, 2))
        out = rng.normal([3.2, 3.2], 0.12, size=(40, 2))
        X, y = np.vstack([a, out]), np.r_[np.zeros(n), np.ones(40)]
    elif kind == "single":
        X, y = rng.normal(0, 1, size=(n, 2)), np.zeros(n)
    elif kind == "sine":
        x = rng.uniform(-3 * np.pi, 3 * np.pi, n)
        X = np.c_[x, 2 * np.sin(x / 1.5) + rng.normal(0, 0.25, n)]
        y = np.zeros(n)
    else:
        raise ValueError(kind)
    return X, y.astype(int)


# ------------------------------------------------------------------ payments


def load_payments(eval_only: bool = False, cache: bool = True) -> pd.DataFrame:
    """Payments ledger from ``data/payments.csv.gz`` (seed 7) with the 15 causal features.

    Features are cached to ``data/payments_features.pkl`` after the first call.
    """
    sys.path.insert(0, str(ROOT / "src"))
    from features import build_features
    cache_path = ROOT / "data" / "payments_features.pkl"
    if cache and cache_path.exists():
        df = pd.read_pickle(cache_path)
    else:
        tx = pd.read_csv(ROOT / "data" / "payments.csv.gz", parse_dates=["timestamp"])
        df = build_features(tx)
        if cache:
            df.to_pickle(cache_path)
    return df[df.in_eval_window].reset_index(drop=True) if eval_only else df


# ------------------------------------------------------------------ aggregate cube

CORRIDORS = {  # corridor: (weight, avg ticket USD)
    "US>MX": (0.20, 420), "US>IN": (0.14, 900), "GB>IN": (0.10, 750), "US>PH": (0.10, 350),
    "AE>PK": (0.09, 480), "DE>TR": (0.08, 650), "GB>NG": (0.08, 520), "FR>MA": (0.08, 400),
    "SG>ID": (0.07, 1100), "CA>CN": (0.06, 1800),
}
CHANNELS = {"mobile": 0.45, "web": 0.30, "branch": 0.15, "api": 0.10}
SEGMENTS = {"retail": (0.80, 1.0), "sme": (0.16, 6.0), "corporate": (0.04, 40.0)}
DOW = np.array([1.00, 0.97, 0.98, 1.05, 1.25, 0.80, 0.65])   # Mon..Sun, Friday payday peak


def make_cube(days: int = 210, base_daily: float = 30_000, dispersion: float = 60.0,
              drift_per_day: float = 0.004, seed: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily (count, amount_usd) per corridor x channel x segment, plus anomaly labels.

    Normal structure: weekly seasonality, slow growth, month-end uplift for SME and
    corporate, two bank holidays, negative-binomial count noise (overdispersed),
    lognormal noise on average ticket size.

    Planted anomalies (see the returned label table):
      spike         GB>NG all cells, one day, counts x2.5
      outage        channel=mobile all corridors, one day, counts x0.3
      masked_leaf   SG>ID & api & corporate, one day, counts x6 (tiny cell)
      level_shift   US>PH from day 160 onward, counts x1.4 (new normal)
      drift         AE>PK from day 170, average ticket +0.4% per day (``drift_per_day``)
      mix_shift     DE>TR days 185-192, average ticket x3, counts normal
      holiday_trap  a bank holiday (expected dip) - NOT an anomaly if modelled
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-05", periods=days, freq="D")
    holidays = {dates[100], dates[45]}
    rows = []
    for t, d in enumerate(dates):
        season = DOW[d.day_of_week] * (1 + 0.0012 * t)
        month_end = d.is_month_end or (d + pd.Timedelta(days=1)).is_month_end
        hol = 0.55 if d in holidays else 1.0
        for cor, (w, ticket) in CORRIDORS.items():
            for ch, ws in CHANNELS.items():
                for seg, (wseg, tmul) in SEGMENTS.items():
                    mu = base_daily * w * ws * wseg * season * hol
                    if month_end and seg != "retail":
                        mu *= 1.25
                    rows.append((d, t, cor, ch, seg, mu, ticket * tmul))
    df = pd.DataFrame(rows, columns=["date", "t", "corridor", "channel", "segment", "mu", "ticket"])

    labels = []

    def plant(mask, kind, start, end, count_mult=1.0, ticket_mult=None, desc=""):
        df.loc[mask, "mu"] *= count_mult
        if ticket_mult is not None:
            df.loc[mask, "ticket"] *= ticket_mult if np.isscalar(ticket_mult) else ticket_mult[mask]
        labels.append(dict(kind=kind, start=dates[start], end=dates[min(end, days - 1)], slice=desc))

    plant((df.corridor == "GB>NG") & (df.t == 150), "spike", 150, 150, 2.5, desc="corridor=GB>NG")
    plant((df.channel == "mobile") & (df.t == 120), "outage", 120, 120, 0.3, desc="channel=mobile")
    plant((df.corridor == "SG>ID") & (df.channel == "api") & (df.segment == "corporate") & (df.t == 140),
          "masked_leaf", 140, 140, 6.0, desc="corridor=SG>ID & channel=api & segment=corporate")
    plant((df.corridor == "US>PH") & (df.t >= 160), "level_shift", 160, days - 1, 1.4, desc="corridor=US>PH")
    ramp = pd.Series(1 + drift_per_day * np.clip(df.t - 170, 0, None), index=df.index)
    plant((df.corridor == "AE>PK") & (df.t >= 170), "drift", 170, days - 1, 1.0, ramp, desc="corridor=AE>PK")
    plant((df.corridor == "DE>TR") & df.t.between(185, 192), "mix_shift", 185, 192, 1.0, 3.0,
          desc="corridor=DE>TR")
    labels.append(dict(kind="holiday_trap (not anomalous)", start=dates[100], end=dates[100], slice="ALL"))

    # negative binomial counts: var = mu + mu^2 / dispersion (dispersion scaled to cell size)
    r = dispersion
    p = r / (r + df.mu)
    df["count"] = rng.negative_binomial(r, p)
    df["amount_usd"] = (df["count"] * df.ticket * rng.lognormal(0, 0.08, len(df))).round(2)
    return df.drop(columns=["mu", "ticket"]), pd.DataFrame(labels)


# ------------------------------------------------------------------ rates


def make_merchant_rates(n_merchants: int = 400, n_bad: int = 12, seed: int = 1) -> pd.DataFrame:
    """Chargebacks per merchant. Normal merchants: rate ~ Beta around 0.8%; bad ones ~3%.

    Sizes span four orders of magnitude, so raw-rate rankings are dominated by
    tiny merchants with 1 chargeback in 20 transactions.
    """
    rng = np.random.default_rng(seed)
    n = np.round(np.exp(rng.uniform(np.log(15), np.log(60_000), n_merchants))).astype(int)
    rate = rng.beta(8, 1000, n_merchants)
    bad = np.zeros(n_merchants, bool)
    bad[rng.choice(n_merchants, n_bad, replace=False)] = True
    rate[bad] = rng.uniform(0.025, 0.04, n_bad)
    k = rng.binomial(n, rate)
    return pd.DataFrame(dict(merchant=[f"M{i:03d}" for i in range(n_merchants)], n=n, k=k,
                             true_rate=rate, is_bad=bad.astype(int)))


def make_ledgers(n_entities: int = 60, seed: int = 2) -> pd.DataFrame:
    """Amounts per entity. Most are wide lognormals (close to Benford).

    Planted: 3 'invented' ledgers (people choosing numbers favour 4-7 and round values),
    2 'uniform' ledgers (amounts drawn uniformly 1,000-9,999) and 2 'threshold'
    ledgers (many amounts just under 10,000).
    """
    rng = np.random.default_rng(seed)
    rows = []
    kinds = ["invented"] * 3 + ["uniform"] * 2 + ["threshold"] * 2
    kinds += ["normal"] * (n_entities - len(kinds))
    rng.shuffle(kinds)
    for i, kind in enumerate(kinds):
        m = int(rng.integers(300, 2_000))
        x = rng.lognormal(rng.uniform(5, 8), rng.uniform(1.3, 2.0), m)
        if kind == "invented":
            lead = rng.choice(np.arange(1, 10), m, p=np.array([4, 5, 7, 12, 16, 16, 14, 14, 12]) / 100)
            mag = 10 ** rng.integers(2, 5, m)
            x = lead * mag + rng.choice([0, 50, 100, 250, 500], m) * mag / 1000
        elif kind == "uniform":
            x = rng.uniform(1_000, 9_999, m)
        elif kind == "threshold":
            k = m // 3
            x[:k] = rng.uniform(9_000, 9_990, k)
        rows.append(pd.DataFrame(dict(entity=f"E{i:02d}", amount=np.round(x, 2), kind=kind)))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ real data


def load_nyc_taxi() -> tuple[pd.Series, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """NYC taxi passenger counts per 30 min, Jul 2014 - Jan 2015 (Numenta Anomaly Benchmark).

    A real *aggregate* series (trips summed over 30-minute buckets) with five
    labelled anomaly windows: NYC marathon, Thanksgiving, Christmas, New Year,
    and the January 2015 blizzard. Source: github.com/numenta/NAB (MIT licence),
    built from NYC TLC trip records.
    """
    s = pd.read_csv(COURSE_DIR / "data" / "nyc_taxi.csv", parse_dates=["timestamp"]).set_index("timestamp")["value"]
    windows = json.loads((COURSE_DIR / "data" / "nyc_taxi_windows.json").read_text())
    return s, [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in windows]


def load_breast_cancer_ad(n_malignant: int = 21, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Wisconsin breast cancer as an anomaly benchmark (ODDS 'breastw'-style protocol).

    All 357 benign samples plus a random subset of malignant ones (default 21,
    about 5.6%), the usual way classification data is turned into an outlier task.
    """
    from sklearn.datasets import load_breast_cancer
    d = load_breast_cancer()
    rng = np.random.default_rng(seed)
    benign = np.flatnonzero(d.target == 1)
    malig = rng.choice(np.flatnonzero(d.target == 0), n_malignant, replace=False)
    idx = np.r_[benign, malig]
    return d.data[idx], (d.target[idx] == 0).astype(int), list(d.feature_names)
