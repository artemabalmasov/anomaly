"""Tests for the course library and quiz bank.

Run with ``pytest tests/`` or, without pytest, ``python tests/test_course.py``.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from course import quiz  # noqa: E402
from course.questions import MODULES, QUESTIONS  # noqa: E402


# ------------------------------------------------------------------ quiz bank
def test_five_questions_per_module():
    for m in MODULES:
        assert len(quiz.questions(m)) == 5, m


def test_answers_are_valid():
    for q in QUESTIONS:
        assert q["explain"], q["prompt"]
        if q["kind"] == "numeric":
            assert isinstance(q["answer"], (int, float))
        else:
            letters = quiz.LETTERS[:len(q["choices"])]
            answers = q["answer"] if q["kind"] == "multi" else [q["answer"]]
            assert all(a in letters for a in answers), q["prompt"]
            assert 2 <= len(q["choices"]) <= 6


def test_grading():
    qs = quiz.questions("M02")
    perfect = {i + 1: (q["answer"] if q["kind"] != "multi" else ",".join(q["answer"])) for i, q in enumerate(qs)}
    assert quiz.check("M02", perfect) == 5
    assert quiz.check("M02", {}) == 0
    multi = next(q for q in QUESTIONS if q["kind"] == "multi")
    assert quiz.is_correct(multi, ",".join(reversed(multi["answer"])))      # order does not matter
    assert not quiz.is_correct(multi, multi["answer"][0])                  # partial is wrong


# ------------------------------------------------------------------ isolation forests
def test_c_and_score():
    from course.iforest import c, score_from_path
    assert abs(c(256) - 10.2448) < 1e-3
    assert c(2) == 1.0 and c(1) == 0.0
    assert abs(score_from_path(c(256), 256) - 0.5) < 1e-12


def test_scratch_iforest_matches_sklearn():
    from scipy.stats import spearmanr
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import roc_auc_score
    from course.datasets import toy_2d
    from course.iforest import IsolationForestScratch
    X, y = toy_2d("blobs")
    s = IsolationForestScratch(n_trees=150, seed=0).fit_score(X)
    sk = -IsolationForest(n_estimators=150, random_state=0).fit(X).score_samples(X)
    assert roc_auc_score(y, s) > 0.93
    assert spearmanr(s, sk)[0] > 0.9


def test_extended_if():
    from course.datasets import toy_2d
    from course.iforest import IsolationForestScratch
    X, _ = toy_2d("single")
    s = IsolationForestScratch(n_trees=50, extension_level=1, seed=0).fit_score(X)
    assert s.shape == (len(X),) and np.all((s > 0) & (s <= 1))
    try:
        IsolationForestScratch(extension_level=2).fit(X)
        raise AssertionError("extension_level > d-1 should fail")
    except ValueError:
        pass


def test_ecod_close_to_pyod():
    from pyod.models.ecod import ECOD
    from scipy.stats import spearmanr
    from course.baselines import ecod_scores
    from course.datasets import load_breast_cancer_ad
    X, _, _ = load_breast_cancer_ad()
    assert spearmanr(ecod_scores(X), ECOD().fit(X).decision_scores_)[0] > 0.8


def test_rrcf_finds_cluster():
    from sklearn.metrics import roc_auc_score
    from course.datasets import toy_2d
    from course.streaming import RobustRandomCutForest
    X, y = toy_2d("clustered")
    assert roc_auc_score(y, RobustRandomCutForest(30, 256).fit_score(X)) > 0.8


# ------------------------------------------------------------------ time series & change points
def test_changepoints():
    from course.changepoint import pelt, binary_segmentation, bic_penalty
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 1, 100), rng.normal(2.5, 1, 80), rng.normal(-1, 1, 120)]
    for algo in (pelt, binary_segmentation):
        cps = algo(x, bic_penalty(x))
        assert len(cps) == 2 and abs(cps[0] - 100) <= 3 and abs(cps[1] - 180) <= 3


def test_cusum_and_ewma_detect_shift():
    from course.timeseries import cusum, ewma_chart, first_alarm_delay
    rng = np.random.default_rng(1)
    z = np.r_[rng.normal(0, 1, 200), rng.normal(1, 1, 100)]
    assert first_alarm_delay(cusum(z).alarm, 200) < 30
    assert first_alarm_delay(ewma_chart(z, n_train=200).alarm, 200) < 40
    assert cusum(z).alarm[:200].sum() <= 1


def test_negbin_is_calmer_than_poisson():
    from course.timeseries import negbin_pvalues, poisson_pvalues
    k = np.array([260])
    assert negbin_pvalues(k, 200, 900) > 100 * poisson_pvalues(k, 200)


# ------------------------------------------------------------------ aggregates
def test_benford():
    from course.aggregates import benford_test
    rng = np.random.default_rng(0)
    assert benford_test(10 ** rng.uniform(0, 6, 50_000))["mad"] < 0.006       # log-uniform is exactly Benford
    assert benford_test(rng.uniform(1_000, 9_999, 5_000))["verdict"] == "nonconformity"


def test_empirical_bayes_shrinks():
    from course.aggregates import beta_binomial_eb, eb_posterior
    from course.datasets import make_merchant_rates
    m = make_merchant_rates()
    a, b = beta_binomial_eb(m.k, m.n)
    post = eb_posterior(m.k, m.n, a, b)
    small = m.n < 50
    pop = m.k.sum() / m.n.sum()
    assert (abs(post.post_mean[small] - pop) <= abs(post.raw_rate[small] - pop) + 1e-12).all()


def test_mmd_detects_shift():
    from course.aggregates import mmd_permutation_test
    rng = np.random.default_rng(0)
    _, p_same = mmd_permutation_test(rng.normal(0, 1, (150, 2)), rng.normal(0, 1, (150, 2)), 100)
    _, p_diff = mmd_permutation_test(rng.normal(0, 1, (150, 2)), rng.normal(0.6, 1, (150, 2)), 100)
    assert p_diff < 0.05 < p_same


def test_cube_masking_and_adtributor():
    import pandas as pd
    from course.aggregates import adtributor, cube_scan
    from course.datasets import make_cube
    cube, labels = make_cube()
    dims = ["corridor", "channel", "segment"]
    day = labels.set_index("kind").loc["masked_leaf", "start"]
    scan = cube_scan(cube, dims, "date", "count", day, max_depth=3)
    assert scan.iloc[0].slice == "corridor=SG>ID & channel=api & segment=corporate"
    assert abs(scan[scan.slice == "TOTAL"].z.iloc[0]) < 2
    d = labels.set_index("kind").loc["outage", "start"]
    hist = cube[(cube.date < d) & (cube.date.dt.day_of_week == d.day_of_week)]
    exp = hist.groupby(dims)["count"].median().rename("value").reset_index()
    act = cube[cube.date == d].groupby(dims)["count"].sum().rename("value").reset_index()
    top = adtributor(act, exp, dims).iloc[0]
    assert top.dimension == "channel" and list(top.elements) == ["mobile"]
    assert isinstance(day, pd.Timestamp)


def test_group_profile_and_case_flags():
    import pandas as pd
    from course.aggregates import group_profile
    from course.fusion import max_rank, top_case_flags
    df = pd.DataFrame(dict(g=["a", "a", "b", "c", "c", "c"], v=[9_500, 9_600, 120, 50, 60, 70]))
    p = group_profile(df, "g", "v", threshold=10_000)
    assert p.loc["a", "share_near_threshold"] == 1.0 and p.loc["c", "n"] == 3
    flags = top_case_flags([0.1, 0.9, 0.2, 0.3, 0.1, 0.1], df.g, k=1)
    assert flags.tolist() == [True, True, False, False, False, False]
    assert max_rank([1, 2, 3], [3, 2, 1]).tolist() == [1.0, 2 / 3, 1.0]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
