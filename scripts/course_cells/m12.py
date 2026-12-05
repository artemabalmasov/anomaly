SLUG = "aggregates_streams_changepoints_drift"
OBJECTIVES = [
    "treat a level shift as a change point (detect once, then re-baseline) rather than an endless run of outliers",
    "segment an aggregate series with PELT and binary segmentation, and pick the penalty",
    "see why sliding-window baselines are blind to slow drift, and fix it with a fixed reference",
    "score a real stream with Robust Random Cut Forest (CoDisp) and a sliding-window iForest",
]
PAPER = ("whitepaper §7 (deployment: refit on sliding 60-90-day windows) and §8 (limitations: drift). Killick et al. 2012 (PELT); "
         "Guha et al., ICML 2016 (RRCF, `papers/pdf/2016_guha_*.pdf`). Code: `course/changepoint.py`, `course/streaming.py`.")

CELLS = [
("md", r"""
## 1. Level shifts are change points

From 14 June, US>PH volume rises 40% for good (a new partner bank went live). In M09 the robust
baseline quietly absorbed the shift within a week, so nobody was told. The opposite mistake, a
fixed baseline, alerts every day forever. The right framing is a **change point**: report once,
"US>PH stepped up by about 40% on 14 June", confirm the business reason, then re-baseline.

Penalised segmentation minimises Σ SSE(segment) + β · (number of change points). A mean-shift
model needs a series whose *normal* behaviour is flat, so we first remove what we already
expect, all estimated on the first 140 days:

1. log of daily counts minus a weekday profile;
2. minus a linear growth trend (otherwise slow growth is cut into a staircase of fake shifts);
3. single-day outliers (more than 4 robust sd from a centred 7-day median: the spike, the outage,
   holidays) replaced by that local median, because they are point anomalies and not level
   changes. Clipping against a *local* median matters: clipping against the global median would
   also clip the post-shift days and shrink the shift.
"""),
("code", r"""
import time
from course.datasets import make_cube
from course.changepoint import pelt, binary_segmentation, bic_penalty, segment_means
cube, labels = make_cube()
from course.baselines import robust_z
def deseason(series, n_ref=140):
    v = np.log(series.to_numpy(float))
    dow, t = series.index.day_of_week, np.arange(len(v))
    v = v - pd.Series(v[:n_ref]).groupby(dow[:n_ref]).median().reindex(dow).to_numpy()   # weekday profile
    v = v - np.polyval(np.polyfit(t[:n_ref], v[:n_ref], 1), t)                          # expected growth
    local = pd.Series(v).rolling(7, center=True, min_periods=3).median().to_numpy()         # local level
    return np.where(np.abs(robust_z(v - local)) > 4, local, v)                             # clip one-day outliers
s = cube[cube.corridor == "US>PH"].groupby("date")["count"].sum()
x = deseason(s)
pen = 2 * bic_penalty(x)
t0 = time.time(); cp_pelt = pelt(x, pen, min_size=7); t_pelt = time.time() - t0
t0 = time.time(); cp_bs = binary_segmentation(x, pen, min_size=7); t_bs = time.time() - t0
print(f"penalty = 2 x BIC = {pen:.3f}")
print(f"PELT change points: {[s.index[c].date().isoformat() for c in cp_pelt]}  ({t_pelt * 1000:.0f} ms)")
print(f"BinSeg change points: {[s.index[c].date().isoformat() for c in cp_bs]}  ({t_bs * 1000:.0f} ms)")
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.plot(s.index, x, color=NORMAL, lw=1, label="deseasonalised log count")
ax.plot(s.index, segment_means(x, cp_pelt), color=ANOMALY, lw=2, label="PELT segment means")
ax.axvline(pd.Timestamp("2026-06-14"), color=INK2, ls=":", lw=1); ax.text(pd.Timestamp("2026-06-15"), x.min(), "planted shift", color=INK2, fontsize=8)
ax.set(title="US>PH: one change point instead of fifty daily alerts"); ax.legend(loc="upper left"); plt.show()
step = segment_means(x, cp_pelt)
print(f"estimated step at the main change point: x{np.exp(step[-1] - step[cp_pelt[-1] - 1]):.2f}")
"""),
("md", r"""
### Choosing the penalty

The penalty is the false-alarm dial. Too small and noise gets segmented; too large and real
shifts are merged away. Below we sweep β across all ten corridors. Only US>PH has a planted
shift. The others carry the spike, the outage, the holidays, month-ends and the AE>PK ticket
drift. That drift is in value, not count, so it should not show here.
"""),
("code", r"""
mult = [0.25, 0.5, 1, 2, 4, 8]
rows = {}
for cor, g in cube.groupby("corridor"):
    xc = deseason(g.groupby("date")["count"].sum())
    rows[cor] = [len(pelt(xc, m * bic_penalty(xc), min_size=7)) for m in mult]
sweep = pd.DataFrame(rows, index=[f"{m} x BIC" for m in mult]).T
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (cor, r) in enumerate(sweep.iterrows()):
    ax.plot(mult, r.values, "o-", color=ANOMALY if cor == "US>PH" else NORMAL, alpha=1 if cor == "US>PH" else 0.35, lw=2 if cor == "US>PH" else 1,
            label="US>PH (planted shift)" if cor == "US>PH" else ("other corridors" if i == 0 else None))
ax.set(xscale="log", xlabel="penalty multiplier (x BIC)", ylabel="change points found", title="Penalty sweep over 10 corridors"); ax.legend(); plt.show()
sweep
"""),
("md", r"""
From 1×BIC upward the nine quiet corridors report no change points, while US>PH reports
exactly its one shift at every penalty from 0.5× to 8×BIC. Below 1×BIC the noise starts
being segmented. We used 2×BIC above to leave a margin.
Calibrate β on history, as you would calibrate a false-alarm rate. The preprocessing does as
much work as the algorithm: without detrending, every corridor shows spurious shifts at every penalty.

## 2. Slow drift and the sliding-window trap

Production detectors are refit on a trailing window (the whitepaper recommends 60-90 days for
the payment forest). That keeps up with legitimate change. But a slow drift *is* legitimate-looking
change: each day is only slightly above a recent past that already contains the drift.
"""),
("code", r"""
from course.baselines import robust_z
g = cube[cube.corridor == "AE>PK"].groupby("date")[["count", "amount_usd"]].sum()
ticket = pd.Series((g.amount_usd / g["count"]).to_numpy(), index=g.index).rolling(7).mean()   # weekly mean ticket
med28 = ticket.shift(1).rolling(28).median()
mad28 = (ticket.shift(1) - med28).abs().rolling(28).median() * 1.4826
z_slide = (ticket - med28) / mad28
ref = ticket.iloc[7:150]
z_fixed = (ticket - ref.median()) / (np.median(np.abs(ref - ref.median())) * 1.4826)
fig, ax = plt.subplots(2, 1, figsize=(12, 5.8), sharex=True)
ax[0].plot(ticket.index, ticket.values, color=NORMAL, lw=1); ax[0].plot(med28.index, med28.values, color=SERIES[2], lw=1.5, label="trailing 28-day median")
ax[0].axhline(ref.median(), color=SERIES[6], ls="--", lw=1.2, label="fixed reference (days 0-149)")
ax[0].set(title="AE>PK 7-day mean ticket: drift of +0.4%/day from 24 June", ylabel="USD"); ax[0].legend(loc="upper left")
ax[1].plot(z_slide.index, z_slide, color=SERIES[2], lw=1, label="z vs trailing window")
ax[1].plot(z_fixed.index, z_fixed, color=SERIES[6], lw=1, label="z vs fixed reference")
ax[1].axhline(3, color=INK2, ls=":"); ax[1].legend(loc="upper left"); ax[1].set_title("The trailing window keeps re-learning the drifted level")
for a in ax: a.axvline(pd.Timestamp("2026-06-24"), color=ANOMALY, ls="--", lw=1)
plt.show()
after = ticket.index >= pd.Timestamp("2026-06-24")
print(f"days with z > 3 after drift start: trailing window {int((z_slide[after] > 3).sum())}, fixed reference {int((z_fixed[after] > 3).sum())}")
print(f"days with z > 3 before drift start: trailing window {int((z_slide[~after] > 3).sum())}, fixed reference {int((z_fixed[~after] > 3).sum())}")
"""),
("md", r"""
Defences: keep a **fixed (or slowly refreshed) reference period** alongside the sliding one; run
**CUSUM** on residuals (M09); track the baseline itself, as in "the 28-day median rose 12% this
quarter"; and refit the model on a window while keeping its *thresholds* calibrated against a
frozen reference.

## 3. Streams: Robust Random Cut Forest on NYC taxi

RRCF (Guha et al., ICML 2016) is the streaming relative of iForest and is used in AWS Kinesis
analytics. It differs in three ways:

1. the cut dimension is drawn **in proportion to its range**, so dimensions with little spread are rarely cut;
2. trees are grown until every point is isolated, and points can be inserted and deleted as the stream moves;
3. the score is **CoDisp**, collusive displacement: how much the tree would change if x were
   removed, maximised over x's ancestors, so a small *group* of colluding anomalies is still exposed.

We turn the hourly taxi series into **shingles** (sliding 24-hour windows, one point per hour),
so each point is "the last day's shape". We score them with batch RRCF, with a batch iForest,
and with a sliding-window iForest fit on the previous 4 weeks (inductive, as in production).
"""),
("code", r"""
from sklearn.ensemble import IsolationForest
from course.datasets import load_nyc_taxi
from course.streaming import RobustRandomCutForest, sliding_window_scores
from course.timeseries import shingle
from course.viz import shade_windows
taxi, windows = load_nyc_taxi()
hourly = taxi.resample("h").sum()
W = 24
Xs = shingle(np.log1p(hourly.values), W)
Xs = Xs - Xs.mean(1, keepdims=True)                   # shape only: remove each window's level
idx = hourly.index[W - 1:]                            # timestamp = end of the window
t0 = time.time(); rr = RobustRandomCutForest(n_trees=100, tree_size=512, seed=0).fit_score(Xs); t_rr = time.time() - t0
t0 = time.time(); ifs = -IsolationForest(n_estimators=300, random_state=0).fit(Xs).score_samples(Xs); t_if = time.time() - t0
class SKIF:
    def fit(self, X): self.m = IsolationForest(n_estimators=100, random_state=0).fit(X); return self
    def score_samples(self, X): return -self.m.score_samples(X)
t0 = time.time(); sw = sliding_window_scores(Xs, SKIF, window=24 * 28, step=24); t_sw = time.time() - t0
print(f"RRCF {t_rr:.1f}s, batch iForest {t_if:.1f}s, sliding iForest {t_sw:.1f}s on {len(Xs):,} shingles of {W} hours")
def hits(score, top_days=15):
    sday = pd.Series(score, index=idx).groupby(idx.floor("D")).max().dropna()
    top = sday.nlargest(top_days).index
    hit = [any((top >= a.floor("D")) & (top <= b)) for a, b in windows]
    fa = sum(not any((d >= a.floor("D")) & (d <= b) for a, b in windows) for d in top)
    return sum(hit), fa
tab = pd.DataFrame({name: dict(zip(["events hit (of 5)", "other days in top 15"], hits(sc)))
                    for name, sc in [("RRCF (CoDisp)", rr), ("iForest (batch)", ifs), ("iForest (sliding 28d)", sw)]}).T
tab
"""),
("code", r"""
fig, ax = plt.subplots(4, 1, figsize=(13, 9.5), sharex=True)
ax[0].plot(hourly.index, hourly.values, color=NORMAL, lw=0.5); ax[0].set_title("NYC taxi passengers per hour")
for a, sc, name in [(ax[1], rr, "RRCF CoDisp"), (ax[2], ifs, "batch iForest score"), (ax[3], sw, "sliding-window iForest score (fit on previous 28 days)")]:
    a.plot(idx, sc, color=NORMAL, lw=0.5); a.set_title(name)
for a in ax: shade_windows(a, windows)
ax[0].legend(loc="upper left"); plt.tight_layout(); plt.show()
"""),
("md", r"""
This is a hard benchmark for shape-based detectors: with only the top 15 days, each one finds 2
or 3 of the 5 labelled events. Their "false" top days include unlabelled real disruptions such as
4 July, Labor Day and the first days of the series. Compare with M09, where a seasonal baseline
on daily totals found the same multi-day events more cleanly. **A good baseline model often
beats a generic detector on aggregates**, and generic detectors earn their place on
multivariate or shape anomalies that nobody thought to model. Of the three, the sliding-window
model is the one you could actually run on a live stream, since it only uses the past. RRCF's
practical advantage is that its trees support insert and delete, so a production stream updates
the forest per point instead of refitting.

### Key points
* Level shifts are change points: detect once, quantify the step, then re-baseline. PELT is
  exact and fast. Treat the penalty as the false-alarm dial.
* Sliding windows absorb slow drift. Keep a fixed reference and CUSUM alongside them.
* For streams, use shingles to turn shape into points, and use RRCF or sliding-window forests,
  scoring only with the past. Benchmark them against a plain seasonal baseline.
"""),
]
