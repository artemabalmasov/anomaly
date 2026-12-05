SLUG = "aggregates_distributions_rates_digits"
OBJECTIVES = [
    "detect changes in the *shape* of a group's distribution that mean and volume monitors miss",
    "use KS, Wasserstein and kernel MMD tests, and know which change each can see",
    "apply Benford's law to ledgers, with MAD conformity bands rather than p-values",
    "rank entities by event rate when their sizes differ by orders of magnitude (funnel plots, empirical Bayes)",
]
PAPER = ("whitepaper §7-8 (deployment, limitations: aggregate monitoring). Gretton et al. 2012 (MMD); Nigrini 2012 "
         "(Benford's law for forensic accounting); Spiegelhalter 2005 (funnel plots); Efron 2010 (empirical Bayes). "
         "Code: `course/aggregates.py`.")

CELLS = [
("md", r"""
## 1. When the mean stays put: distribution shift

Each of 40 merchants has 8 weeks of history and one current week of ticket sizes. Four kinds of
change are planted, each in 4 merchants:

| change | what happens | mean |
|---|---|---|
| `scale` | every ticket × 1.35 | ↑ |
| `bimodal` | tickets split into a low mode and a high mode, keeping the mean | = |
| `spread` | log-sd doubles, mean kept | = |
| `none` | nothing | = |

For each merchant we compare the current week with its own history using four statistics.
"""),
("code", r"""
from scipy import stats
from course.aggregates import mmd_permutation_test, benford_test, BENFORD, NIGRINI_MAD_BANDS, funnel_limits, beta_binomial_eb, eb_posterior
rng = np.random.default_rng(7)
kinds = ["scale"] * 4 + ["bimodal"] * 4 + ["spread"] * 4 + ["none"] * 28
rows = []
for i, kind in enumerate(kinds):
    mu, sd = rng.uniform(3.5, 5.5), rng.uniform(0.3, 0.5)
    hist = rng.lognormal(mu, sd, 800)
    n = 200
    if kind == "scale":
        cur = rng.lognormal(mu, sd, n) * 1.35
    elif kind == "bimodal":
        m = np.exp(mu + sd ** 2 / 2)
        cur = np.where(rng.random(n) < 0.5, rng.normal(0.45 * m, 0.05 * m, n), rng.normal(1.55 * m, 0.05 * m, n))
    elif kind == "spread":
        s2 = 2 * sd
        cur = rng.lognormal(mu + sd ** 2 / 2 - s2 ** 2 / 2, s2, n)
    else:
        cur = rng.lognormal(mu, sd, n)
    t = stats.ttest_ind(cur, hist, equal_var=False)
    ks = stats.ks_2samp(cur, hist)
    _, p_mmd = mmd_permutation_test(np.log(cur[:150]), np.log(hist[:300]), n_perm=200, seed=i)
    rows.append(dict(merchant=f"M{i:02d}", kind=kind, mean_t_p=t.pvalue, ks_p=ks.pvalue,
                     wasserstein_rel=stats.wasserstein_distance(cur, hist) / hist.mean(), mmd_p=p_mmd))
shift = pd.DataFrame(rows)
alpha = 0.01
detect = shift.assign(mean_test=shift.mean_t_p < alpha, KS=shift.ks_p < alpha, MMD=shift.mmd_p < alpha,
                      Wasserstein=shift.wasserstein_rel > shift[shift.kind == "none"].wasserstein_rel.quantile(0.95))
detect.groupby("kind")[["mean_test", "KS", "Wasserstein", "MMD"]].mean().loc[["scale", "bimodal", "spread", "none"]].round(2)
"""),
("code", r"""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
rng2 = np.random.default_rng(7)
for a, kind in zip(ax, ["scale", "bimodal", "spread"]):
    i = kinds.index(kind)
    mu, sd = rng2.uniform(3.5, 5.5), rng2.uniform(0.3, 0.5)
    hist = rng.lognormal(mu, sd, 800); m = np.exp(mu + sd ** 2 / 2)
    cur = {"scale": rng.lognormal(mu, sd, 200) * 1.35,
           "bimodal": np.where(rng.random(200) < 0.5, rng.normal(0.45 * m, 0.05 * m, 200), rng.normal(1.55 * m, 0.05 * m, 200)),
           "spread": rng.lognormal(mu + sd ** 2 / 2 - 2 * sd ** 2, 2 * sd, 200)}[kind]
    for data, col, lab in [(hist, NORMAL, "history"), (cur, ANOMALY, "current week")]:
        xs = np.sort(data); a.step(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, label=f"{lab} (mean {data.mean():.0f})")
    a.set(xscale="log", xlabel="ticket size (log)", ylabel="ECDF", title=f"{kind}"); a.legend(loc="lower right")
plt.tight_layout(); plt.show()
"""),
("md", r"""
The mean test only sees `scale`: two of the three real changes are invisible to a mean (or
volume) monitor. KS, Wasserstein and MMD catch all three here, with 200 tickets a week. With
smaller samples KS loses power first in the tails, because the CDF barely moves there.
Wasserstein measures how far the mass moved, so it is good for ranking changes by size. MMD with a Gaussian kernel is a general
two-sample test that also works in several dimensions, which leads to the next point.

### Joint shifts: marginals unchanged, relationship changed

A merchant's (amount, hour) relationship flips: big tickets used to come during business hours
and now come at night. Each marginal distribution is identical, so per-feature tests such as KS,
and ECOD's per-feature tails, see nothing. MMD on the joint distribution does.
"""),
("code", r"""
rng = np.random.default_rng(3)
def sample(n, flip):
    hour = rng.uniform(0, 24, n)
    business = ((hour > 6) & (hour < 18)).astype(float)       # 12 of 24 hours: flipping keeps the marginals equal
    signal = (1 - business) if flip else business
    log_amt = 4 + 1.2 * signal + rng.normal(0, 0.4, n)
    return np.c_[log_amt, hour]
H, C = sample(400, False), sample(300, True)
ks_amt, ks_hour = stats.ks_2samp(H[:, 0], C[:, 0]).pvalue, stats.ks_2samp(H[:, 1], C[:, 1]).pvalue
Hs, Cs = (H - H.mean(0)) / H.std(0), (C - H.mean(0)) / H.std(0)
mmd2, p_joint = mmd_permutation_test(Hs, Cs, n_perm=300)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
ax[0].scatter(H[:, 1], H[:, 0], s=6, c=NORMAL); ax[0].set(title="history", xlabel="hour", ylabel="log amount")
ax[1].scatter(C[:, 1], C[:, 0], s=6, c=ANOMALY); ax[1].set(title="current", xlabel="hour"); plt.show()
print(f"KS p-value amount: {ks_amt:.2f}, hour: {ks_hour:.2f}  |  joint MMD^2 = {mmd2:.3f}, permutation p = {p_joint:.3f}")
"""),
("md", r"""
## 2. Benford's law

In many naturally occurring amounts that span several orders of magnitude, the leading digit d
appears with probability log₁₀(1 + 1/d): 30.1% ones, 4.6% nines. Invented numbers, uniform
draws and amounts squeezed under a threshold break this. With large n, use the **mean absolute
deviation** (MAD) against Nigrini's bands (< 0.006 close, < 0.012 acceptable, < 0.015 marginal,
otherwise nonconformity) rather than a chi-square p-value, which flags everything once n is large.
"""),
("code", r"""
from course.datasets import make_ledgers, load_payments
led = make_ledgers()
bt = led.groupby(["entity", "kind"]).amount.apply(lambda v: benford_test(v)["mad"]).rename("MAD").reset_index().sort_values("MAD")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
colors = {"normal": NORMAL, "invented": ANOMALY, "uniform": SERIES[2], "threshold": SERIES[6]}
ax[0].bar(range(len(bt)), bt.MAD, color=[colors[k] for k in bt.kind], width=0.8)
for name, v in NIGRINI_MAD_BANDS.items():
    ax[0].axhline(v, color=INK2, ls=":", lw=0.8); ax[0].text(0, v + 0.0007, name, fontsize=7.5, color=INK2)
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], loc="upper left")
ax[0].set(xticks=[], xlabel="60 entities, sorted by MAD", ylabel="first-digit MAD", title="Benford conformity per ledger")
digits = np.arange(1, 10)
for k in ["normal", "invented", "threshold"]:
    e = bt[bt.kind == k].entity.iloc[-1]
    ax[1].plot(digits, benford_test(led[led.entity == e].amount)["observed"], "o-", color=colors[k], label=f"{e} ({k})", ms=4)
ax[1].plot(digits, BENFORD, "k--", lw=1, label="Benford")
ax[1].set(xlabel="leading digit", ylabel="share", title="Digit profiles"); ax[1].legend(); plt.show()
pay = load_payments()
bp = benford_test(pay.amount_usd)
print(f"whole payments ledger: n = {bp['n']:,}, chi2 p = {bp['p']:.1e}, MAD = {bp['mad']:.4f} -> {bp['verdict']}")
"""),
("md", r"""
All seven planted ledgers separate clearly from the normal ones. Note the full payments ledger:
with 116k amounts the chi-square test "rejects" Benford (p ≈ 1e-4), while the MAD of 0.002 is
close conformity. The p-value measures sample size as much as deviation. Benford tests suit **entity-level ledgers** (a merchant's refunds, an
employee's expense claims) where amounts are naturally spread out. They do not suit amounts with
built-in limits or price points.

## 3. Rates for entities of very different sizes

Chargeback counts k out of n transactions for 400 merchants whose sizes range from 15 to
60,000. Twelve merchants have a truly elevated rate (about 3% against about 0.8%).
"""),
("code", r"""
from course.datasets import make_merchant_rates
mr = make_merchant_rates()
p0 = mr.k.sum() / mr.n.sum()
a, b = beta_binomial_eb(mr.k, mr.n)
post = eb_posterior(mr.k, mr.n, a, b, threshold=2 * p0)
mr = mr.join(post[["post_mean", "p_exceed"]])
mr["binom_z"] = (mr.k - mr.n * p0) / np.sqrt(mr.n * p0 * (1 - p0))
print(f"population rate {p0:.4f}; empirical-Bayes prior Beta({a:.1f}, {b:.0f}) -> prior mean {a / (a + b):.4f}")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
nn = np.logspace(np.log10(10), np.log10(70_000), 200)
for z, ls in [(2, "--"), (3, ":")]:
    lo, hi = funnel_limits(nn, p0, z); ax[0].plot(nn, hi, color=INK2, ls=ls, lw=1, label=f"{z}-sigma limit"); ax[0].plot(nn, lo, color=INK2, ls=ls, lw=1)
ax[0].scatter(mr.n[mr.is_bad == 0], mr.k[mr.is_bad == 0] / mr.n[mr.is_bad == 0], s=10, c=NORMAL, label="normal merchant")
ax[0].scatter(mr.n[mr.is_bad == 1], mr.k[mr.is_bad == 1] / mr.n[mr.is_bad == 1], s=30, c=ANOMALY, label="elevated-rate merchant", edgecolors="white")
ax[0].axhline(p0, color=INK2, lw=0.8)
ax[0].set(xscale="log", ylim=(-0.005, 0.12), xlabel="transactions (log)", ylabel="chargeback rate", title="Funnel plot: limits widen for small merchants"); ax[0].legend(fontsize=7.5)
ax[1].scatter(mr.k / mr.n, mr.post_mean, s=np.clip(np.sqrt(mr.n), 4, 120), c=np.where(mr.is_bad == 1, ANOMALY, NORMAL), alpha=0.8, edgecolors="white", linewidths=0.4)
ax[1].plot([0, 0.12], [0, 0.12], color=INK2, ls=":", lw=1)
ax[1].set(xlim=(-0.002, 0.065), ylim=(0, 0.04), xlabel="raw rate k/n", ylabel="posterior mean rate", title="Empirical-Bayes shrinkage (marker area ~ sqrt n)")
plt.tight_layout(); plt.show()
"""),
("code", r"""
k_top = int(mr.is_bad.sum())
rank = {"raw rate k/n": mr.k / mr.n, "raw count k": mr.k, "binomial z (funnel)": mr.binom_z,
        "EB posterior mean": mr.post_mean, "EB P(rate > 2 x population)": mr.p_exceed}
out = {}
for name, s in rank.items():
    top = s.rank(ascending=False, method="first") <= k_top
    out[name] = dict(precision_at_12=mr.is_bad[top].mean(), median_size_of_top12=int(mr.n[top].median()))
pd.DataFrame(out).T
"""),
("md", r"""
* **Raw rate**: the top 12 have a median size of about 50 transactions, and half are small
  merchants whose one or two chargebacks are luck.
* **Raw count** is dominated by the largest merchants: volume.
* **Binomial z** (the funnel plot's axis) and **empirical-Bayes** rankings weigh the evidence
  correctly. The EB posterior also gives an interpretable number: the probability that this
  merchant's true rate exceeds twice the population rate.

### Key points
* Monitor distributions, not just means and volumes. Use KS or Wasserstein in one dimension and
  MMD for joint changes.
* Benford's law is a cheap forensic screen for entity ledgers. Judge it by MAD, not by p-values.
* Compare rates on a funnel plot or shrink them with empirical Bayes. Never rank raw rates of
  entities of different sizes.
"""),
]
