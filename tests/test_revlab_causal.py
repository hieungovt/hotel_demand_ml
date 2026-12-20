"""Tests for revlab.did, revlab.matching and revlab.uplift."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from revlab import did, matching, uplift


def _two_hotel_panel(effect=0.0, n_weeks=60, cut_week=20, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2015-06-29", periods=n_weeks, freq="7D")
    rows = []
    common = rng.normal(0, 0.3, n_weeks)
    for h, lvl in [("City Hotel", 5.0), ("Resort Hotel", 4.0)]:
        y = lvl + common + rng.normal(0, 0.1, n_weeks)
        if h == "City Hotel":
            y = y + effect * (np.arange(n_weeks) >= cut_week)
        rows.append(pd.DataFrame({"hotel": h, "week_start": weeks, "y": y}))
    return pd.concat(rows, ignore_index=True), weeks[cut_week]


def test_gap_regression_equals_twfe():
    hp, cut = _two_hotel_panel(effect=0.3)
    gap = did.gap_series(hp, "y")
    est = did.did_estimate(gap, cut)
    hp["D"] = ((hp["hotel"] == "City Hotel") & (hp["week_start"] + pd.Timedelta(days=3) >= cut)).astype(int)
    twfe = smf.ols("y ~ C(hotel) + C(week_start) + D", data=hp).fit()
    assert est == pytest.approx(twfe.params["D"], abs=1e-8)
    assert est == pytest.approx(0.3, abs=0.08)


def test_ri_detects_real_effect():
    hp, cut = _two_hotel_panel(effect=0.5, seed=1)
    ri = did.randomization_inference(did.gap_series(hp, "y"), cut)
    assert ri["p_two_sided"] <= 0.05
    assert ri["n_permutations"] == 60 - 16 + 1


def test_ri_pvalue_uniform_under_null():
    """With the true date drawn uniformly from the admissible set and no effect,
    the RI p-value is (discretely) uniform: P(p <= a) <= a."""
    rng = np.random.default_rng(0)
    ps = []
    n = 40
    weeks = pd.date_range("2015-06-29", periods=n, freq="7D")
    cuts = did.admissible_cuts(weeks, 8, 8)
    for _ in range(300):
        gap = pd.Series(rng.normal(size=n), index=weeks)
        cut = cuts[rng.integers(len(cuts))]
        ps.append(did.randomization_inference(gap, cut)["p_two_sided"])
    ps = np.array(ps)
    for a in (0.1, 0.25, 0.5):
        assert np.mean(ps <= a) <= a + 0.06
        assert np.mean(ps <= a) >= a - 0.12


def test_event_study_and_placebo():
    hp, cut = _two_hotel_panel(effect=0.4, n_weeks=80, cut_week=30, seed=2)
    gap = did.gap_series(hp, "y")
    es = did.event_study(gap, cut)
    assert es.loc[es["bin"] == -1, "coef"].iloc[0] == 0
    assert es.loc[es["bin"] >= 0, "coef"].mean() == pytest.approx(0.4, abs=0.1)
    pl = did.placebo_pre_period(gap, cut)
    assert abs(pl["estimate"]) < 0.15


def test_matching_removes_known_confounding():
    X, t, y = matching.simulate_confounded(n=8000, att=0.10, seed=1)
    res = matching.estimate_att(X, t, y, n_boot=200)
    assert res["naive_diff"] > 0.25  # badly confounded
    assert res["att_matched"] == pytest.approx(0.10, abs=0.04)
    assert res["att_ipw"] == pytest.approx(0.10, abs=0.04)
    assert res["att_matched_ci95"][0] < 0.10 < res["att_matched_ci95"][1] + 0.02
    assert res["max_abs_smd_after"] < 0.1 < res["max_abs_smd_before"]


def test_rosenbaum_bounds_monotone():
    yt = np.array([1] * 80 + [0] * 20)
    yc = np.array([0] * 70 + [1] * 10 + [0] * 20)
    rb = matching.rosenbaum_bounds(yt, yc)
    p = [r["p_upper"] for r in rb]
    assert p[0] < 1e-6 and all(np.diff(p) >= 0)


def test_qini_hand_example():
    # perfectly ranked: two treated successes first, then control successes
    score = np.array([4, 3, 2, 1])
    y = np.array([1, 0, 0, 1])
    t = np.array([1, 0, 1, 0])
    c = uplift.qini_curve(score, y, t, n_points=4)
    # after all units: Y_T=1, Y_C=1, N_T=N_C=2 -> Q=0
    assert c["qini"].iloc[-1] == pytest.approx(0.0)
    # after first unit: Y_T=1, no controls -> Q=1/4
    assert c["qini"].iloc[1] == pytest.approx(0.25)


def test_uplift_models_beat_random_targeting():
    X, t, y, tau = uplift.simulate_uplift(n=12000, seed=3)
    n = len(X) // 2
    res = uplift.run_uplift(X.iloc[:n], t[:n], y[:n], X.iloc[n:], t[n:], y[n:], ipw=False)
    r = res["results"]
    oracle = uplift.auqc(uplift.qini_curve(tau[n:], y[n:], t[n:]))
    assert oracle > 0.01
    for k in ("t_learner", "x_learner", "class_transformation"):
        assert r[k]["auqc"] > r["random"]["auqc"] + 0.005
        assert r[k]["auqc"] > 0.5 * oracle
