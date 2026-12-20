"""Tests for revlab.data, revlab.panel and revlab.iv."""

import numpy as np
import pandas as pd
import pytest

from revlab import data as rdata
from revlab import iv, panel


def _toy_bookings():
    rows = []
    rng = np.random.default_rng(1)
    for wk in range(3):
        for seg, chan in [("Online TA", "TA/TO"), ("Direct", "Direct"), ("Groups", "TA/TO")]:
            for _ in range(4):
                rows.append({
                    "hotel": "City Hotel", "is_canceled": int(rng.random() < 0.3),
                    "lead_time": 10, "arrival_date_year": 2016,
                    "arrival_date_month": "March", "arrival_date_day_of_month": 7 + 7 * wk,
                    "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
                    "adults": 2, "children": 0.0, "babies": 0, "country": "PRT",
                    "market_segment": seg, "distribution_channel": chan,
                    "reserved_room_type": "A", "deposit_type": "No Deposit",
                    "agent": "9", "company": "NULL", "adr": float(rng.uniform(80, 120)),
                })
    return rdata.prepare_bookings(pd.DataFrame(rows))


def test_prepare_bookings_dates_and_weeks():
    df = _toy_bookings()
    assert (df["week_start"].dt.weekday == 0).all()
    assert df["nights"].eq(3).all()
    assert df["arrival_date"].min() == pd.Timestamp("2016-03-07")


def test_loo_instrument_excludes_own_segment():
    df = _toy_bookings()
    p = rdata.build_weekly_panel(df, min_weeks=1)
    s = rdata.priced_stays(df)
    row = p[(p["market_segment"] == "Direct") & (p["week"] == 0)].iloc[0]
    others = s[(s["week_start"] == row["week_start"]) & (s["market_segment"] != "Direct")]
    assert row["z_seg"] == pytest.approx(others["log_adr"].mean())
    assert len(p) == 9
    assert set(["z_seg", "z_chan", "log_price", "log_room_nights"]).issubset(p.columns)


def test_snowflake_loader_requires_config(monkeypatch):
    for k in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"]:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError):
        rdata.load_from_snowflake()


def _sim_panel(correlated: bool, seed: int = 0, n_ent: int = 80, n_t: int = 30):
    rng = np.random.default_rng(seed)
    ent = np.repeat(np.arange(n_ent), n_t)
    t = np.tile(np.arange(n_t), n_ent)
    alpha = rng.normal(0, 1, n_ent)
    x_mean = (0.8 * alpha if correlated else np.zeros(n_ent))[ent]
    x = x_mean + rng.normal(0, 1, ent.size)
    y = 1.0 + 0.5 * x + alpha[ent] + rng.normal(0, 1, ent.size)
    woy = (t % 52) + 1
    df = pd.DataFrame({"entity": ent.astype(str), "week": t, "y": y, "x": x,
                       "lead_time": rng.normal(0, 1, ent.size),
                       "weekend_share": rng.uniform(0, 1, ent.size)})
    for k in (1, 2):
        df[f"sin{k}"] = np.sin(2 * np.pi * k * woy / 52.18)
        df[f"cos{k}"] = np.cos(2 * np.pi * k * woy / 52.18)
    df["trend"] = t / 52
    return df


def test_hausman_picks_fe_when_effects_correlated():
    res = panel.fit_panel_models(_sim_panel(True), y="y", x=["x", "lead_time"])
    assert res["hausman"]["preferred"] == "fixed_effects"
    assert res["fe_entity"]["x"]["coef"] == pytest.approx(0.5, abs=0.06)
    assert res["pooled_ols"]["x"]["coef"] > 0.7  # biased upward by the correlated effect


def test_hausman_picks_re_when_effects_uncorrelated():
    res = panel.fit_panel_models(_sim_panel(False, seed=3), y="y", x=["x", "lead_time"])
    assert res["hausman"]["preferred"] == "random_effects"
    assert res["random_effects"]["x"]["coef"] == pytest.approx(0.5, abs=0.06)


def test_hausman_statistic_formula():
    b_fe = pd.Series({"const": 1.0, "x": 0.6})
    b_re = pd.Series({"const": 1.0, "x": 0.5})
    v_fe = pd.DataFrame([[1, 0], [0, 0.002]], index=b_fe.index, columns=b_fe.index)
    v_re = pd.DataFrame([[1, 0], [0, 0.001]], index=b_fe.index, columns=b_fe.index)
    h = panel.hausman(b_fe, v_fe, b_re, v_re)
    assert h.statistic == pytest.approx(0.01 / 0.001)
    assert h.df == 1


def test_2sls_recovers_known_elasticity_where_ols_is_biased():
    sim = iv.simulate_iv_panel(elasticity=-1.5, confounding=0.8, seed=2)
    res = iv.iv_elasticity(sim, instruments=["z_seg"])
    assert res["tsls"]["elasticity"] == pytest.approx(-1.5, abs=0.15)
    assert res["ols"]["elasticity"] > -1.0  # attenuated towards zero
    assert res["first_stage"]["f_kleibergen_paap"] > 16.38
    assert not res["first_stage"]["weak_by_stock_yogo"]
    assert res["endogeneity"]["dwh_control_function_robust_p"] < 0.01


def test_weak_instrument_flagged_and_overid_reported():
    sim = iv.simulate_iv_panel(strength=0.02, seed=4)
    res = iv.iv_elasticity(sim, instruments=["z_seg", "z_chan"])
    assert res["first_stage"]["weak_by_stock_yogo"]
    assert "overid" in res
    strong = iv.iv_elasticity(iv.simulate_iv_panel(seed=5), instruments=["z_seg", "z_chan"])
    assert strong["overid"]["sargan_p"] > 0.01  # both instruments valid


def test_demean_twoway_unbalanced():
    df = _sim_panel(True).sample(frac=0.7, random_state=0)
    dm = iv.demean_twoway(df, ["y"], "entity", "week")
    assert dm.groupby(df["entity"])["y"].mean().abs().max() < 1e-6
    assert dm.groupby(df["week"])["y"].mean().abs().max() < 1e-6
