SLUG = "aggregates_cubes_and_drilldown"
OBJECTIVES = [
    "see how a large relative change in a small slice disappears in the grand total (masking by aggregation)",
    "scan every slice of a cube at every level, and control the multiple-testing problem that creates",
    "localise the root cause of a change in a total with Adtributor (explanatory power + surprise)",
    "tell a count anomaly from a mix (value-per-item) anomaly",
]
PAPER = ("whitepaper §7 (deployment). Bhagwan et al., *Adtributor*, NSDI 2014; related: iDice (Lin et al. 2016), "
         "HotSpot (Sun et al. 2018), Squeeze (Li et al. 2019) for multi-dimensional root-cause localisation. "
         "Code: `course/aggregates.py::cube_scan`, `adtributor`.")

CELLS = [
("md", r"""
## 1. Masking by aggregation

On 25 May the planted anomaly multiplies payments in **one** cell (SG>ID × api × corporate) by 6.
That cell is tiny, so the grand total barely moves.
"""),
("code", r"""
from course.datasets import make_cube
from course.aggregates import cube_scan, adtributor
cube, labels = make_cube()
DIMS = ["corridor", "channel", "segment"]
day_mask = pd.Timestamp("2026-05-25")
total = cube.groupby("date")["count"].sum()
cell = cube[(cube.corridor == "SG>ID") & (cube.channel == "api") & (cube.segment == "corporate")].set_index("date")["count"]
win = slice(day_mask - pd.Timedelta(days=28), day_mask + pd.Timedelta(days=7))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].plot(total[win].index, total[win].values, "o-", color=NORMAL, ms=3); ax[0].axvline(day_mask, color=ANOMALY, ls="--", lw=1)
ax[0].set_title("Grand total"); ax[0].tick_params(axis="x", rotation=30)
ax[1].plot(cell[win].index, cell[win].values, "o-", color=NORMAL, ms=3); ax[1].axvline(day_mask, color=ANOMALY, ls="--", lw=1)
ax[1].set_title("Cell SG>ID × api × corporate"); ax[1].tick_params(axis="x", rotation=30); plt.show()
print(f"cell share of total volume: {cell.mean() / total.mean():.3%}")
"""),
("md", r"""
## 2. Scan every slice at every level

`cube_scan` computes, for the chosen day, a robust z for every slice: the total; every corridor,
channel and segment; every pair; every triple (120 leaves). There are 1 + 17 + 82 + 120 = 220
series in all. The expected value is the median of the last 8 same weekdays, and the scale is a
MAD of the slice's own residuals.
"""),
("code", r"""
scan = cube_scan(cube, DIMS, "date", "count", day_mask, max_depth=3)
print(f"{len(scan)} slices scanned")
display(scan.head(8).round(2))
display(scan[scan.slice == "TOTAL"].round(2))
fig, ax = plt.subplots(figsize=(9, 3.6))
for lvl, col in zip(range(4), [INK2, SERIES[0], SERIES[2], SERIES[1]]):
    sub = scan[scan.level == lvl]
    ax.scatter(np.full(len(sub), lvl) + np.random.default_rng(lvl).uniform(-0.25, 0.25, len(sub)), sub.z, s=10, color=col)
ax.set_xticks(range(4), ["total", "1 dim", "2 dims", "3 dims (leaves)"]); ax.axhline(0, color=INK2, lw=0.6)
ax.set(ylabel="robust z on 25 May", title="The anomaly is only visible deep in the cube"); plt.show()
"""),
("md", r"""
### The price: multiple testing

Every slice scanned is another chance of a false alarm. We count alarms over all 220 slices on
20 quiet days and project the rate to cube sizes found in practice.
"""),
("code", r"""
quiet_days = [d for d in pd.date_range("2026-03-02", "2026-04-30") if d not in (pd.Timestamp("2026-04-15"),)][:20]
counts = []
for d in quiet_days:
    sc = cube_scan(cube, DIMS, "date", "count", d, max_depth=3)
    counts.append(dict(day=d, **{f"|z|>{t}": int((sc.z.abs() > t).sum()) for t in (3, 4, 5)}))
counts = pd.DataFrame(counts).set_index("day")
from scipy.stats import norm
bonf = norm.isf(0.01 / 2 / 220)
print(f"mean alarms per quiet day over 220 slices: " + ", ".join(f"{c}: {counts[c].mean():.1f}" for c in counts))
print(f"Bonferroni threshold for 1% family-wise error over 220 slices: |z| > {bonf:.2f}")
rate = counts["|z|>3"].mean() / 220
print("projected false alarms per day at |z|>3: " + ", ".join(f"{n:,} slices -> {rate * n:,.0f}" for n in (220, 10_000, 100_000)))
counts.describe().loc[["mean", "max"]].round(1)
"""),
("md", r"""
Our small, well-behaved cube produces about one false alarm every three days. The same per-slice
rate on a production cube (corridor × currency × channel × segment × product × hour easily
reaches 10⁵ slices) gives dozens to hundreds of alarms a day, and real heavy tails make it worse.
Practical defences:

* raise the threshold with the number of tests (Bonferroni or Benjamini-Hochberg on p-values);
* require **minimum volume** or **minimum impact** (absolute change) as well as a z threshold;
* **top-down**: alert on the total or a parent only when it deviates, then drill down to explain
  it. This misses masked leaves.
* **bottom-up with consolidation**: alert on leaves, then merge alerts that share a parent into
  one explanation.

On 25 May the masked leaf has z ≈ 15, far above any sensible threshold. Masked anomalies in
small cells are only found by scanning deep in the cube.

## 3. Root cause of a change in a total: Adtributor

When a total does move, the question is *where*. Adtributor (Bhagwan et al., NSDI 2014) compares
each element's actual value a_i with its forecast f_i, within each dimension:

* **explanatory power** EP_i = (a_i - f_i)/(A - F): how much of the total's change it explains;
* **surprise** S_i: the Jensen-Shannon term between its forecast share f_i/F and actual share a_i/A;
* within a dimension, take the most surprising elements with EP > 10% until they explain > 67%,
  then rank dimensions by summed surprise. A short list in one dimension (succinctness) is preferred.
"""),
("code", r"""
def forecast(day, value):
    hist = cube[(cube.date < day) & (cube.date.dt.day_of_week == day.day_of_week) & (cube.date >= day - pd.Timedelta(weeks=8))]
    exp = hist.groupby(DIMS)[value].median().rename("value").reset_index()
    act = cube[cube.date == day].groupby(DIMS)[value].sum().rename("value").reset_index()
    return act, exp
cases = [("outage", "2026-05-05", "count"), ("spike", "2026-06-04", "count"), ("mix_shift (count)", "2026-07-10", "count"),
         ("mix_shift (value)", "2026-07-10", "amount_usd"), ("masked_leaf", "2026-05-25", "count")]
out = []
for name, d, value in cases:
    act, exp = forecast(pd.Timestamp(d), value)
    A, F_ = act.value.sum(), exp.value.sum()
    res = adtributor(act, exp, DIMS)
    top = res.iloc[0] if len(res) else None
    out.append(dict(event=name, measure=value, total_change=f"{A / F_ - 1:+.1%}",
                    top_dimension=None if top is None else top.dimension, elements=None if top is None else ", ".join(map(str, top.elements)),
                    EP=None if top is None else round(top.EP, 2), surprise=None if top is None else round(top.surprise, 4)))
pd.DataFrame(out)
"""),
("md", r"""
* **Outage**: Adtributor names `channel = mobile`, one element that explains everything, instead
  of ten corridors that are each partly down.
* **Spike**: `corridor = GB>NG`.
* **Mix shift**: payment counts in DE>TR are normal. The count view instead points to US>PH,
  which is the M12 level shift that an 8-week median forecast has not yet absorbed. The
  **value** view points to `corridor = DE>TR`. Always monitor both the count
  and the value per item. A change in ticket size with flat volume is a classic sign of
  mule-account reuse or pricing errors.
* **Masked leaf**: the total barely moved, so there is little to explain. Adtributor is built for
  changes in a total, and masked leaves need the bottom-up scan of section 2.

### Where the outage lives
"""),
("code", r"""
d = pd.Timestamp("2026-05-05")
act, exp = forecast(d, "count")
m = act.merge(exp, on=DIMS, suffixes=("_a", "_f")).groupby(["corridor", "channel"])[["value_a", "value_f"]].sum()
rel = (m.value_a / m.value_f - 1).unstack("channel")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
im = ax.imshow(rel.to_numpy(), cmap="div_bo_r" if "div_bo_r" in plt.colormaps() else "div_bo", vmin=-0.8, vmax=0.8, aspect="auto")
ax.set_xticks(range(rel.shape[1]), rel.columns); ax.set_yticks(range(rel.shape[0]), rel.index); ax.grid(False)
for i in range(rel.shape[0]):
    for j in range(rel.shape[1]):
        ax.text(j, i, f"{rel.iat[i, j]:+.0%}", ha="center", va="center", fontsize=8, color="white" if abs(rel.iat[i, j]) > 0.5 else "#191919")
ax.set_title("5 May: count vs forecast, corridor × channel"); fig.colorbar(im, ax=ax, shrink=0.8, format=lambda v, _: f"{v:+.0%}"); plt.show()
"""),
("md", r"""
### Key points
* Aggregation hides small slices: a 6× leaf spike moved the total by a few percent.
* Scanning all slices finds masked anomalies but multiplies false alarms. Control with
  thresholds that scale with the number of tests, minimum impact, and consolidation.
* For a change in a total, Adtributor-style drill-down gives short, readable root causes.
* Monitor count *and* value per item: mix anomalies hide behind normal volume.
"""),
]
