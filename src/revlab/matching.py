"""
Propensity-score matching: does a non-refundable deposit really "cause" cancellations?

Naively, Non Refund bookings cancel ~99% of the time vs ~28% for No Deposit. Non Refund
rates are concentrated in group / tour-operator (TA/TO) allotment blocks with long lead
times that are released en masse, so the raw gap mixes the deposit policy with who books
it. We estimate the ATT of Non Refund on cancellation by 1:1 nearest-neighbour matching on
the logit propensity score (with replacement, caliper 0.2 sd), trimming to common support,
and compare with inverse-probability weighting. Balance is checked with standardized mean
differences (SMD), and a Rosenbaum bound shows how strong hidden bias would have to be to
explain the matched effect away.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

NUMERIC = ["lead_time", "previous_cancellations", "previous_bookings_not_canceled",
           "adults", "total_of_special_requests", "booking_changes",
           "days_in_waiting_list", "is_repeated_guest", "weekend_share", "nights"]
CATEGORICAL = ["market_segment", "distribution_channel", "customer_type", "hotel",
               "arrival_month", "agent_top", "country_top", "has_company"]


def build_covariates(df: pd.DataFrame, top_agents: int = 20, top_countries: int = 15) -> pd.DataFrame:
    d = df.copy()
    ag = d["agent"].astype(str)
    keep = ag.value_counts().index[:top_agents]
    d["agent_top"] = np.where(ag.isin(keep), ag, "other")
    ct = d["country"].astype(str)
    keep_c = ct.value_counts().index[:top_countries]
    d["country_top"] = np.where(ct.isin(keep_c), ct, "other")
    d["has_company"] = d["has_company"].astype(int).astype(str)
    d["arrival_month"] = d["arrival_month"].astype(str)
    num = d[NUMERIC].astype(float)
    num["log1p_lead_time"] = np.log1p(num["lead_time"])
    cat = pd.get_dummies(d[CATEGORICAL].astype(str), drop_first=True, dtype=float)
    return pd.concat([num, cat], axis=1)


def propensity_score(X: pd.DataFrame, t: np.ndarray, C: float = 1.0) -> np.ndarray:
    mu, sd = X.mean(), X.std().replace(0, 1)
    model = LogisticRegression(C=C, max_iter=2000)
    model.fit((X - mu) / sd, t)
    return model.predict_proba((X - mu) / sd)[:, 1]


def smd(X: pd.DataFrame, t: np.ndarray, w: np.ndarray | None = None) -> pd.Series:
    """Standardized mean difference treated vs (weighted) control, pooled-SD denominator
    computed on the unweighted sample so before/after are comparable."""
    t = np.asarray(t).astype(bool)
    w = np.ones(len(t)) if w is None else np.asarray(w, float)
    m1 = X[t].mean()
    wc = w[~t]
    m0 = (X[~t].mul(wc, axis=0)).sum() / wc.sum()
    sd = np.sqrt((X[t].var() + X[~t].var()) / 2).replace(0, np.nan)
    return ((m1 - m0) / sd).fillna(0.0)


def nn_match(ps: np.ndarray, t: np.ndarray, caliper_sd: float = 0.2) -> dict:
    """1:1 nearest-neighbour matching on logit(ps) with replacement and a caliper."""
    t = np.asarray(t).astype(bool)
    lp = np.log(np.clip(ps, 1e-6, 1 - 1e-6) / (1 - np.clip(ps, 1e-6, 1 - 1e-6)))
    cal = caliper_sd * lp.std()
    ti = np.flatnonzero(t)
    ci = np.flatnonzero(~t)
    nn = NearestNeighbors(n_neighbors=1).fit(lp[ci, None])
    dist, j = nn.kneighbors(lp[ti, None])
    ok = dist[:, 0] <= cal
    return {"treated": ti[ok], "control": ci[j[ok, 0]], "caliper": float(cal),
            "n_treated": int(t.sum()), "n_matched": int(ok.sum())}


def common_support(ps: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t).astype(bool)
    lo = max(ps[t].min(), ps[~t].min())
    hi = min(ps[t].max(), ps[~t].max())
    return (ps >= lo) & (ps <= hi)


def rosenbaum_bounds(y_t: np.ndarray, y_c: np.ndarray, gammas=(1, 2, 5, 10, 20, 50, 100, 200)) -> list:
    """McNemar-type Rosenbaum bounds for matched pairs with a binary outcome.

    Among discordant pairs, under hidden bias Gamma the chance the treated unit is the one
    with Y=1 is at most Gamma/(1+Gamma); report the upper-bound one-sided p-value."""
    a = int(((y_t == 1) & (y_c == 0)).sum())
    b = int(((y_t == 0) & (y_c == 1)).sum())
    n = a + b
    out = []
    for g in gammas:
        p_plus = g / (1 + g)
        out.append({"gamma": g, "p_upper": float(stats.binom.sf(a - 1, n, p_plus)) if n else 1.0})
    return out


def run_matching(df: pd.DataFrame, treat_value: str = "Non Refund",
                 control_value: str = "No Deposit", n_boot: int = 500,
                 seed: int = 0, caliper_sd: float = 0.2) -> dict:
    """Naive gap, PS-matched ATT with bootstrap CI, IPW ATT, balance and sensitivity."""
    d = df.loc[df["deposit_type"].isin([treat_value, control_value])].reset_index(drop=True)
    t = (d["deposit_type"] == treat_value).to_numpy().astype(int)
    y = d["is_canceled"].to_numpy().astype(float)
    X = build_covariates(d)
    return estimate_att(X, t, y, n_boot=n_boot, seed=seed, caliper_sd=caliper_sd,
                        extra={"segment_mix_treated": d.loc[t == 1, "market_segment"]
                               .value_counts(normalize=True).round(4).to_dict(),
                               "segment_mix_control": d.loc[t == 0, "market_segment"]
                               .value_counts(normalize=True).round(4).to_dict()})


def estimate_att(X: pd.DataFrame, t: np.ndarray, y: np.ndarray, n_boot: int = 500,
                 seed: int = 0, caliper_sd: float = 0.2, extra: dict | None = None) -> dict:
    t = np.asarray(t).astype(int)
    y = np.asarray(y, float)
    naive = float(y[t == 1].mean() - y[t == 0].mean())
    ps = propensity_score(X, t)
    cs = common_support(ps, t)
    Xc, tc, yc, psc = X[cs].reset_index(drop=True), t[cs], y[cs], ps[cs]
    m = nn_match(psc, tc, caliper_sd)
    yt, yct = yc[m["treated"]], yc[m["control"]]
    att = float((yt - yct).mean())

    rng = np.random.default_rng(seed)
    diffs = yt - yct
    boots = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(n_boot)])
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    # IPW (ATT weights) on the common-support sample, normalised
    w = np.where(tc == 1, 1.0, psc / (1 - psc))
    att_ipw = float(yc[tc == 1].mean() - np.sum(w[tc == 0] * yc[tc == 0]) / np.sum(w[tc == 0]))

    # balance: before vs after matching (matched controls weighted by use counts)
    before = smd(Xc, tc)
    mw = np.zeros(len(tc))
    np.add.at(mw, m["control"], 1.0)
    keep = np.zeros(len(tc), bool)
    keep[m["treated"]] = True
    keep[mw > 0] = True
    after = smd(Xc[keep], tc[keep], np.where(tc[keep] == 1, 1.0, mw[keep]))
    ipw_bal = smd(Xc, tc, w)
    balance = pd.DataFrame({"smd_before": before, "smd_after_matching": after,
                            "smd_after_ipw": ipw_bal})

    out = {
        "n": int(len(t)), "n_treated": int(t.sum()), "n_control": int((1 - t).sum()),
        "treated_rate": float(y[t == 1].mean()), "control_rate": float(y[t == 0].mean()),
        "naive_diff": naive,
        "n_common_support": int(cs.sum()),
        "n_treated_matched": m["n_matched"],
        "n_unique_controls_used": int(len(np.unique(m["control"]))),
        "caliper_logit": m["caliper"],
        "att_matched": att,
        "att_matched_ci95": ci,
        "att_ipw": att_ipw,
        "max_abs_smd_before": float(before.abs().max()),
        "max_abs_smd_after": float(after.abs().max()),
        "share_smd_below_0.1_after": float((after.abs() < 0.1).mean()),
        "rosenbaum": rosenbaum_bounds(yt, yct),
        "ps_treated_mean": float(ps[t == 1].mean()),
        "ps_control_mean": float(ps[t == 0].mean()),
        "_balance": balance,
        "_ps": ps,
    }
    if extra:
        out.update(extra)
    return out


def simulate_confounded(n: int = 6000, att: float = 0.10, seed: int = 0):
    """Binary-outcome data where a confounder drives both treatment and outcome."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.binomial(1, 0.4, n)
    t = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 1.2 * x1 + 0.8 * x2))))
    base = 1 / (1 + np.exp(-(-1.0 + 1.0 * x1 + 0.7 * x2)))
    y = rng.binomial(1, np.clip(base + att * t, 0, 1))
    X = pd.DataFrame({"x1": x1, "x2": x2.astype(float)})
    return X, t, y
