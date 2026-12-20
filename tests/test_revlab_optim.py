"""Tests for revlab.demand, revlab.mip and revlab.dp."""

import numpy as np
import pytest

from revlab import demand, dp, mip

# ------------------------------------------------------------------ demand


def test_curve_fit_recovers_constant_elasticity():
    rng = np.random.default_rng(0)
    p = rng.uniform(60, 160, 300)
    q = 5e4 * p ** -1.4 * np.exp(rng.normal(0, 0.05, 300))
    res = demand.fit_demand_curves(p, q)
    A, e = res["fits"]["constant_elasticity"]["params"]
    assert e == pytest.approx(-1.4, abs=0.05)
    assert res["best_by_aic"] in ("constant_elasticity", "logit")
    assert demand.point_elasticity("constant_elasticity", [A, e], 100) == pytest.approx(e, abs=1e-3)


def test_optimal_price_matches_closed_form():
    e, c = -2.0, 40.0
    r = demand.optimal_price(lambda p: 1e5 * p ** e, (10, 500), unit_cost=c)
    assert r["price"] == pytest.approx(demand.constant_elasticity_optimum(e, c), rel=1e-3)


def test_optimal_price_linear_and_capacity():
    q = lambda p: max(200 - p, 0)  # noqa: E731
    r = demand.optimal_price(q, (1, 199))
    assert r["price"] == pytest.approx(100, abs=0.01)
    rc = demand.optimal_price(q, (1, 199), capacity=60)
    assert rc["capacity_binding"]
    assert rc["price"] == pytest.approx(140, abs=0.05)


def test_negbin_preferred_for_overdispersed_counts():
    rng = np.random.default_rng(1)
    x = rng.negative_binomial(3, 3 / (3 + 10), 2000)
    r = demand.fit_arrival_distribution(x)
    assert r["preferred"] == "negbin"
    assert r["negbin"]["size"] == pytest.approx(3, rel=0.2)
    assert r["lr_test_p"] < 1e-6
    assert r["poisson"]["gof"]["pvalue"] < 0.01
    xp = rng.poisson(6, 2000)
    rp = demand.fit_arrival_distribution(xp)
    assert rp["lr_test_p"] > 0.01
    assert rp["poisson"]["gof"]["pvalue"] > 0.001


# ------------------------------------------------------------------ MIP


def test_mip_matches_brute_force():
    inst = mip.random_instance(R=2, W=2, L=3, seed=4)
    m = mip.build_matrix(inst)
    h = mip.solve_highs(m)
    assert h["success"]
    assert h["objective"] == pytest.approx(mip.brute_force(inst), rel=1e-6)


def test_mip_size_under_gurobi_pip_limit():
    inst = mip.random_instance(R=5, W=12, L=6, seed=0)
    m = mip.build_matrix(inst)
    assert m.n_vars < 2000 and m.n_cons < 2000


def test_highs_equals_gurobi_when_available():
    pytest.importorskip("gurobipy")
    if not mip.gurobi_available():
        pytest.skip("Gurobi licence not available")
    inst = mip.random_instance(R=4, W=6, L=5, seed=2)
    m = mip.build_matrix(inst)
    h, g = mip.solve_highs(m), mip.solve_gurobi(m)
    if "skipped" in g:
        pytest.skip(g["skipped"])
    assert h["objective"] == pytest.approx(g["objective"], rel=1e-6)


def test_mip_price_ladder_respected():
    inst = mip.random_instance(R=3, W=3, L=4, seed=7)
    m = mip.build_matrix(inst)
    plan = mip.decode(inst, m, mip.solve_highs(m)["x"])
    for _, wk in plan.groupby("week"):
        assert np.all(np.diff(wk.sort_values("room_type")["price"].to_numpy()) >= -1e-9)


# ------------------------------------------------------------------ DP / EMSR-b


def test_emsrb_textbook_example():
    """Four-class example (Talluri & van Ryzin, Table 2.1 data):
    fares 1050/567/534/520, mean 17.3/45.1/39.6/34.0, sd 5.8/15.0/13.9/12.4.
    y1: P(D1 > y1) = 567/1050 -> 17.3 + 5.8 * z(0.46) = 16.7.
    y2: mu=62.4, sd=16.08, rbar=700.9; P(S > y2)=534/700.9 -> 50.9.
    y3: mu=102.0, sd=21.26, rbar=636.1; P(S > y3)=520/636.1 -> 82.7."""
    y = dp.emsr_b([1050, 567, 534, 520], [17.3, 45.1, 39.6, 34.0], [5.8, 15.0, 13.9, 12.4])
    assert y == pytest.approx([16.7, 50.9, 82.7], abs=0.15)


def test_dp_value_and_monotone_bid_prices():
    lam = np.tile([[0.1, 0.2, 0.3]], (100, 1))
    sol = dp.solve_dp(lam, np.array([300.0, 200.0, 100.0]), 20)
    bid = sol["bid"]
    assert np.all(np.diff(bid[:, 1:], axis=1) <= 1e-9)  # decreasing in capacity
    assert np.all(np.diff(bid[:, 5]) <= 1e-9)  # decreasing as time runs out
    assert sol["value"] <= 300 * 20


def _low_before_high(capacity=40):
    early = np.tile([[0.0, 0.05, 0.4]], (120, 1))
    late = np.tile([[0.35, 0.15, 0.0]], (60, 1))
    return np.vstack([early, late]), np.array([250.0, 150.0, 90.0]), capacity


def test_dp_beats_emsrb_beats_fcfs():
    lam, fares, cap = _low_before_high()
    res = dp.compare_policies(lam, fares, cap, n_paths=4000, seed=1, n_boot=300)
    pol = res["policies"]
    assert pol["dp"]["mean_revenue"] >= pol["emsr_b"]["mean_revenue"] >= pol["fcfs"]["mean_revenue"]
    assert res["lifts"]["dp_vs_fcfs"]["ci95"][0] > 0
    # simulated DP revenue matches the Bellman value (same model, no overdispersion)
    se = pol["dp"]["revpar_se"] * cap
    assert abs(pol["dp"]["mean_revenue"] - res["dp_expected_value"]) < 4 * se


def test_simulated_arrivals_match_probabilities():
    lam, _, _ = _low_before_high()
    arr = dp.simulate_arrivals(lam, 5000, seed=0)
    emp = np.array([(arr == k).sum(1).mean() for k in range(3)])
    assert emp == pytest.approx(lam.sum(0), rel=0.03)


def test_build_lambda_caps_probability():
    d = np.array([[3.0, 1.0], [0.5, 4.0]])
    lam = dp.build_lambda(d, max_prob=0.3)
    assert lam.sum(1).max() <= 0.3 + 1e-12
    assert lam.sum(0) == pytest.approx(d.sum(0))
