SLUG = "aggregates_time_series"
OBJECTIVES = [
    "turn aggregate monitoring into 'forecast the expected value, judge the residual'",
    "build a robust seasonal baseline that anomalies cannot pull toward themselves",
    "handle known calendar effects such as holidays instead of alerting on them",
    "choose between Poisson and negative-binomial tail probabilities for counts",
    "detect slow drifts with EWMA and CUSUM charts where 3-sigma rules are blind",
    "pick the aggregation level that matches an anomaly's time scale, on real NYC taxi data",
]
PAPER = ("whitepaper §7 (deployment: monitoring aggregates). Classics: Page 1954 (CUSUM), Roberts 1959 (EWMA), "
         "Cleveland et al. 1990 (STL); Numenta Anomaly Benchmark (Lavin & Ahmad 2015) for the taxi data. "
         "Code: `course/timeseries.py`.")

CELLS = [
("md", r"""
## 1. The synthetic payments cube

`make_cube()` produces daily counts and values for 10 corridors × 4 channels × 3 segments over
210 days. The normal structure is a weekly cycle with a Friday payday peak, slow growth, a
month-end uplift for SME and corporate, two bank holidays, and overdispersed count noise. Seven
aggregate-level anomalies are planted (table below). M09 to M12 all use this cube.
"""),
("code", r"""
from course.datasets import make_cube
from course.timeseries import robust_decompose, ewma_chart, cusum, first_alarm_delay, poisson_pvalues, negbin_pvalues
from course.baselines import robust_z
cube, labels = make_cube()
display(labels)
total = cube.groupby("date")["count"].sum()
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.plot(total.index, total.values, color=NORMAL, lw=1.2)
for _, r in labels.iterrows():
    ax.axvspan(r.start, r.end + pd.Timedelta(days=1), color=ANOMALY if "trap" not in r.kind else SERIES[2], alpha=0.15, lw=0)
ax.set(ylabel="payments per day", title="Grand total: weekly cycle, growth, month-ends; planted events shaded (green = holiday)"); plt.show()
"""),
("md", r"""
## 2. Forecast, then judge the residual

A global threshold on GB>NG daily counts flags every Friday, which is seasonality and not an
anomaly. `robust_decompose` takes, on the log scale:

* trend = centred rolling **median** over 15 days,
* seasonal = **median** detrended value for each weekday,
* residual → robust z (median/MAD).

Medians matter here: a spike inside the window does not pull the baseline toward itself.
"""),
("code", r"""
s = cube[cube.corridor == "GB>NG"].groupby("date")["count"].sum()
dec = robust_decompose(s.values, period=7, log=True)
dec.index = s.index
glob = robust_z(s.values)
fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
ax[0].plot(s.index, s.values, color=NORMAL, lw=1.2, label="GB>NG daily count")
ax[0].plot(s.index, np.expm1(dec.trend + dec.seasonal), color=SERIES[2], lw=1.2, label="robust baseline (trend + weekday)")
ax[0].scatter(s.index[np.abs(glob) > 3], s.values[np.abs(glob) > 3], color=SERIES[3], s=22, zorder=3, label="global |z| > 3")
ax[0].legend(ncol=3, loc="upper left"); ax[0].set_title("Level: global thresholds flag paydays")
ax[1].plot(s.index, glob, color=INK2, lw=1); ax[1].axhline(3, color=SERIES[3], ls=":"); ax[1].axhline(-3, color=SERIES[3], ls=":")
ax[1].set_title("Global robust z (no context)")
ax[2].plot(s.index, dec.rz, color=NORMAL, lw=1)
flag = np.abs(dec.rz) > 4
ax[2].scatter(s.index[flag], dec.rz[flag], color=ANOMALY, s=26, zorder=3, label="|residual z| > 4")
ax[2].axhline(4, color=ANOMALY, ls=":"); ax[2].axhline(-4, color=ANOMALY, ls=":")
ax[2].set_title("Residual robust z after removing trend and weekday"); ax[2].legend(loc="lower left"); plt.show()
print("residual alarms:", [d.date().isoformat() for d in s.index[flag]])
print("planted:", labels[labels.kind.isin(["spike", "holiday_trap (not anomalous)"])][["kind", "start"]].to_dict("records"))
"""),
("md", r"""
The residual view catches the planted spike. It also fires on the **bank holidays**, which are
expected dips: the calendar was not in the baseline. Alerting on known holidays teaches analysts
to ignore the system. Put calendar effects into the baseline: here, we estimate each holiday's
effect as the median residual across all corridors on that day and subtract it, which removes
dips that are shared by every corridor.
"""),
("code", r"""
HOLIDAYS = [pd.Timestamp("2026-02-19"), pd.Timestamp("2026-04-15")]       # the generator's two bank holidays (days 45, 100)
corr = {c: robust_decompose(g.groupby("date")["count"].sum().values, 7, log=True).set_index(s.index) for c, g in cube.groupby("corridor")}
resid = pd.DataFrame({c: d.resid for c, d in corr.items()})
holiday_effect = resid.loc[resid.index.isin(HOLIDAYS)].median(axis=1)
adj = resid.copy()
adj.loc[holiday_effect.index] = adj.loc[holiday_effect.index].sub(holiday_effect, axis=0)
rz_adj = adj.apply(lambda c: pd.Series(robust_z(c.to_numpy()), c.index))
alarms = (rz_adj.abs() > 4).stack()
alarms = alarms[alarms].reset_index().rename(columns={"level_1": "corridor"})[["date", "corridor"]]
print("holiday effect (log scale):", holiday_effect.round(2).to_dict())
alarms.assign(z=[rz_adj.loc[d, c] for d, c in alarms.to_numpy()]).round(1)
"""),
("md", r"""
After the calendar adjustment the holidays are gone. What remains:

* the **mobile outage** on 5 May, which shows in *every* corridor at once. Ten corridor alarms
  share one channel-level cause; finding that cause is M11's job;
* the **GB>NG spike** (z ≈ 15);
* a noise-level day or two.

The **US>PH level shift does not fire at all**: the 15-day rolling median adapts to the new level
within a week. That is good for alert fatigue but means nobody is told the corridor changed.
Change-point detection (M12) answers that question.

## 3. Counts: Poisson or negative binomial?

A count's tail probability needs a noise model. Poisson assumes variance = mean, but real
aggregates are **overdispersed**: payday effects, batch uploads and correlated customers all add
variance. Below, for every leaf cell on days with no planted anomaly, we compute
P(count ≥ observed) under Poisson and under a negative binomial whose variance is estimated from
the cell's own history, and count how often p < 0.001.
"""),
("code", r"""
leaf = cube.set_index(["corridor", "channel", "segment", "date"])["count"].unstack([0, 1, 2]).sort_index()
dow = leaf.index.day_of_week
expected = pd.DataFrame(index=leaf.index, columns=leaf.columns, dtype=float)
for dw in range(7):                                     # median of the previous 6 same weekdays (causal)
    sub = leaf[dow == dw]
    expected.loc[sub.index] = sub.shift(1).rolling(6, min_periods=4).median().to_numpy()
resid_l = (leaf - expected)
var = (resid_l.abs().shift(1).rolling(42, min_periods=20).median() * 1.4826) ** 2        # robust, causal variance
quiet = ~leaf.index.isin(pd.date_range(labels.start.min() - pd.Timedelta(days=1), leaf.index.max())) & ~leaf.index.isin(HOLIDAYS)
m = expected.loc[quiet].to_numpy().ravel(); k = leaf.loc[quiet].to_numpy().ravel(); v = var.loc[quiet].to_numpy().ravel()
ok = ~np.isnan(m) & ~np.isnan(v) & (m > 0)
p_pois, p_nb = poisson_pvalues(k[ok], m[ok]), negbin_pvalues(k[ok], m[ok], np.maximum(v[ok], m[ok] * 1.01))
print(f"{ok.sum():,} quiet cell-days; mean variance / mean ratio = {np.nanmedian(v[ok] / m[ok]):.1f} (Poisson assumes 1)")
fa = pd.Series({"nominal (alpha = 0.001)": 0.001, "Poisson": (p_pois < 0.001).mean(), "negative binomial": (p_nb < 0.001).mean()})
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(fa.index[::-1], fa.values[::-1] * 100, color=[INK2, SERIES[1], SERIES[0]][::-1], height=0.55)
for i, v_ in enumerate(fa.values[::-1] * 100): ax.text(v_, i, f"  {v_:.2f}%", va="center", fontsize=9, color=INK2)
ax.set(xlabel="share of quiet cell-days alarmed (%)", title="Upper-tail false alarms at p < 0.001"); plt.show()
"""),
("md", r"""
Poisson p-values raise far more alarms on normal days than the nominal rate. The negative
binomial, with an empirical variance, comes much closer. Rule: **estimate the noise scale from
the data** (an NB fit or a MAD of residuals), never from a variance = mean assumption.

## 4. Slow drift: Shewhart vs EWMA vs CUSUM

From day 170 the average ticket in AE>PK rises by 0.4% per day. No single day is extreme, but
the sum is. We standardise the daily average ticket against days 0-149 and compare:

* **Shewhart**: alarm when |z| > 3 (good for spikes, blind to small shifts),
* **EWMA** (λ = 0.2, L = 3): smooths, so small persistent shifts accumulate,
* **CUSUM** (k = 0.5, h = 5): sums excess deviations, the fastest detector of a sustained shift of about 2k = 1 sd.
"""),
("code", r"""
g = cube[cube.corridor == "AE>PK"].groupby("date")[["count", "amount_usd"]].sum()
ticket = (g.amount_usd / g["count"]).to_numpy()
z = robust_z(ticket, center=np.median(ticket[:150]), scale=np.median(np.abs(ticket[:150] - np.median(ticket[:150]))) * 1.4826)
shew = np.abs(z) > 3
ew = ewma_chart(z, lam=0.2, L=3, n_train=150)
cs = cusum(z, k=0.5, h=5)
start = 170
delays = pd.Series({"Shewhart |z|>3": first_alarm_delay(shew, start), "EWMA": first_alarm_delay(ew.alarm, start), "CUSUM": first_alarm_delay(cs.alarm, start)})
false_before = pd.Series({"Shewhart |z|>3": shew[:start].sum(), "EWMA": ew.alarm[:start].sum(), "CUSUM": cs.alarm[:start].sum()})
alarm_days = pd.Series({"Shewhart |z|>3": list(np.flatnonzero(shew[start:]) ), "EWMA": list(np.flatnonzero(ew.alarm[start:])),
                        "CUSUM": list(np.flatnonzero(cs.alarm[start:]))})
fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
t = g.index
ax[0].plot(t, z, color=NORMAL, lw=1); ax[0].axhline(3, color=INK2, ls=":"); ax[0].axhline(-3, color=INK2, ls=":")
ax[0].scatter(t[shew], z[shew], color=ANOMALY, s=20, zorder=3); ax[0].set_title("Daily average ticket, standardised (Shewhart limits ±3)")
ax[1].plot(t, ew.ewma, color=NORMAL, lw=1.2); ax[1].plot(t, ew.ucl, color=INK2, ls=":"); ax[1].plot(t, ew.lcl, color=INK2, ls=":")
ax[1].scatter(t[ew.alarm], ew.ewma[ew.alarm], color=ANOMALY, s=20, zorder=3); ax[1].set_title("EWMA (lambda = 0.2) with control limits")
ax[2].plot(t, cs.s_pos, color=NORMAL, lw=1.2, label="S+"); ax[2].plot(t, cs.s_neg, color=SERIES[2], lw=1.2, label="S-")
ax[2].axhline(5, color=INK2, ls=":"); ax[2].scatter(t[cs.alarm], np.maximum(cs.s_pos, cs.s_neg)[cs.alarm], color=ANOMALY, s=20, zorder=3)
ax[2].set_title("Tabular CUSUM (k = 0.5, h = 5), reset after each alarm"); ax[2].legend(loc="upper left")
for a in ax: a.axvline(t[start], color=ANOMALY, lw=1, ls="--")
plt.show()
pd.DataFrame({"days to first alarm": delays, "false alarms before drift": false_before,
              "alarm days after drift start": alarm_days.map(lambda v: ", ".join(map(str, v)))})
"""),
("md", r"""
Shewhart's first hit comes early, but it is an isolated noise-sized point: the same rule also
fired once on a quiet day before the drift, and it only fires repeatedly once the drift reaches
about 3 sd, a month later. EWMA and CUSUM raise their first alarm about two weeks in, keep
alarming, and raise no false alarms beforehand. They accumulate evidence that a 3-sigma rule
throws away.

## 5. Real data: NYC taxi demand (Numenta Anomaly Benchmark)

This is passenger demand aggregated into 30-minute buckets from July 2014 to January 2015
(10,320 points), with five labelled events: the NYC marathon, Thanksgiving, Christmas, New Year
and the January 2015 blizzard. It is an aggregate series with strong daily and weekly cycles,
which is the same problem as a corridor's payment flow.

Which **aggregation level** shows the events best?

* **A**: 30-minute buckets with a weekly (336-step) robust seasonal baseline,
* **B**: daily totals with a weekly (7-day) robust baseline.
"""),
("code", r"""
from course.datasets import load_nyc_taxi
from course.viz import shade_windows
taxi, windows = load_nyc_taxi()
A = robust_decompose(taxi.values, period=336, log=True).set_index(taxi.index)
day = taxi.resample("D").sum()
B = robust_decompose(day.values, period=7, log=True).set_index(day.index)
def evaluate(rz, idx, n_alarms, gap="1D"):
    top = idx[np.argsort(-np.abs(rz.to_numpy()))[:n_alarms]]
    hit = [any((top >= a) & (top <= b)) for a, b in windows]
    outside = top[~np.any([(top >= a) & (top <= b) for a, b in windows], axis=0)]
    return sum(hit), len(pd.Index(outside.floor("D")).unique())
rows = []
for n in [5, 10, 20]:
    hA, fA = evaluate(A.rz.fillna(0), taxi.index, n * 48 // 4)           # same "attention": n days ~ n*12 half-hours
    hB, fB = evaluate(B.rz.fillna(0), day.index, n)
    rows.append(dict(alarm_budget=f"{n} days", **{"A 30-min: events hit": hA, "A: false-alarm days": fA, "B daily: events hit": hB, "B: false-alarm days": fB}))
pd.DataFrame(rows).set_index("alarm_budget")
"""),
("code", r"""
fig, ax = plt.subplots(3, 1, figsize=(13, 8.5))
ax[0].plot(taxi.index, taxi.values, color=NORMAL, lw=0.4); shade_windows(ax[0], windows)
ax[0].set_title("NYC taxi passengers per 30 minutes; labelled events shaded"); ax[0].legend(loc="upper left")
ax[1].plot(A.index, A.rz, color=NORMAL, lw=0.4); shade_windows(ax[1], windows)
ax[1].set_title("A: residual z at 30-minute resolution (weekly baseline)")
ax[2].plot(B.index, B.rz, "o-", color=NORMAL, lw=1, ms=3); shade_windows(ax[2], windows)
top10 = B.rz.abs().nlargest(10).index
ax[2].scatter(top10, B.rz[top10], color=ANOMALY, s=40, zorder=3, label="10 largest |z| days", edgecolors="white")
ax[2].set_title("B: residual z of daily totals (weekly baseline)"); ax[2].legend(loc="lower left")
plt.tight_layout(); plt.show()
"""),
("md", r"""
Neither level wins on every event:

* **30-minute** residuals catch *short* events: the marathon/Halloween night surge and the New
  Year's Eve spike last a few hours and almost vanish in daily totals.
* **Daily** totals average intraday noise away and make the *multi-day* events unmistakable:
  Thanksgiving, Christmas and the blizzard (z ≈ -24).
* Several of the daily "false alarms" are **real holidays that NAB did not label**: 4 July and
  Labor Day. Labels for aggregate anomalies are often incomplete, and the calendar lesson from
  section 2 applies here too.

**Match the aggregation level to the time scale of the anomaly, and run several.** A
production system typically runs hourly checks for outages, daily checks for behaviour shifts and
weekly checks for drift.

### Key points
* Aggregate monitoring means forecasting a baseline and judging the residual; seasonality is context, not anomaly.
* Use robust baselines (medians, MAD) and put the calendar into the baseline.
* Estimate count noise from data. Poisson is almost always overdispersed in practice.
* Use CUSUM or EWMA for small persistent shifts and Shewhart rules for spikes, and run both.
"""),
]
