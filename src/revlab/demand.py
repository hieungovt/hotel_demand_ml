"""
SciPy toolkit for demand curves, revenue-optimal prices and booking-arrival rates.

- ``scipy.optimize.curve_fit``: constant-elasticity, linear and logit demand curves;
- ``scipy.optimize.minimize_scalar`` / ``minimize``: revenue-maximising price, with an
  optional capacity constraint;
- ``scipy.stats``: Poisson vs negative-binomial fits of daily booking-request counts with
  likelihood-ratio and chi-square goodness-of-fit tests.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

# ---------------------------------------------------------------- demand curves


def const_elasticity(p, A, e):
    return A * np.power(p, e)


def linear(p, a, b):
    return np.maximum(a - b * p, 0.0)


def logit(p, M, a, b):
    return M / (1.0 + np.exp(-(a - b * p)))


MODELS = {
    "constant_elasticity": const_elasticity,
    "linear": linear,
    "logit": logit,
}


def _initial(name, p, q):
    pm, qm = float(np.mean(p)), float(np.mean(q))
    if name == "constant_elasticity":
        return [qm * pm, -1.0], ([0, -10], [np.inf, 0])
    if name == "linear":
        return [2 * qm, qm / pm], ([0, 0], [np.inf, np.inf])
    return [2 * float(np.max(q)), 1.0, 1.0 / pm], ([0, -50, 0], [np.inf, 50, np.inf])


def fit_demand_curves(p, q) -> dict:
    """Fit all demand forms by nonlinear least squares; compare by RMSE and AIC.

    Slopes are constrained to be non-increasing in price (economic restriction). If the
    unconstrained data slope upwards the fit sits on the bound, which is flagged.
    """
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    n = len(p)
    out = {}
    for name, f in MODELS.items():
        p0, bounds = _initial(name, p, q)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params, cov = optimize.curve_fit(f, p, q, p0=p0, bounds=bounds, maxfev=20000)
        except (RuntimeError, ValueError) as exc:
            out[name] = {"error": str(exc)}
            continue
        resid = q - f(p, *params)
        rss = float(resid @ resid)
        k = len(params)
        se = np.sqrt(np.clip(np.diag(cov), 0, None)) if np.all(np.isfinite(cov)) else [np.nan] * k
        out[name] = {
            "params": [float(v) for v in params],
            "se": [float(v) for v in se],
            "rmse": float(np.sqrt(rss / n)),
            "aic": float(n * np.log(rss / n) + 2 * k),
            "at_bound": bool(np.any(np.isclose(params, bounds[0], atol=1e-6))
                             or np.any(np.isclose(params, bounds[1], atol=1e-6))),
        }
    ok = {k: v for k, v in out.items() if "aic" in v}
    best = min(ok, key=lambda k: ok[k]["aic"]) if ok else None
    return {"n": n, "fits": out, "best_by_aic": best}


def point_elasticity(name: str, params, p: float) -> float:
    """Price elasticity dq/dp * p/q of a fitted curve at price p."""
    f = MODELS[name]
    h = 1e-4 * p
    q = f(p, *params)
    dq = (f(p + h, *params) - f(p - h, *params)) / (2 * h)
    return float(dq * p / q) if q > 0 else float("nan")


# ---------------------------------------------------------------- pricing


def optimal_price(demand, bounds: tuple[float, float], unit_cost: float = 0.0,
                  capacity: float | None = None) -> dict:
    """Price maximising (p - c) * q(p) on ``bounds``, optionally with q(p) <= capacity.

    ``demand`` is a callable q(p). The unconstrained problem uses bounded
    ``minimize_scalar``; when a capacity is given SLSQP solves the constrained problem.
    """
    lo, hi = bounds

    def neg_profit(p):
        p = float(np.squeeze(p))
        return -(p - unit_cost) * float(demand(p))

    r = optimize.minimize_scalar(neg_profit, bounds=(lo, hi), method="bounded",
                                 options={"xatol": 1e-6})
    p_star = float(r.x)
    binding = False
    if capacity is not None and demand(p_star) > capacity + 1e-9:
        cons = [{"type": "ineq", "fun": lambda x: capacity - float(demand(float(x[0])))}]
        start = hi
        r2 = optimize.minimize(neg_profit, x0=[start], bounds=[(lo, hi)],
                               constraints=cons, method="SLSQP")
        p_star = float(r2.x[0])
        binding = True
    q_star = float(demand(p_star))
    return {
        "price": p_star,
        "quantity": q_star,
        "revenue": p_star * q_star,
        "profit": (p_star - unit_cost) * q_star,
        "capacity_binding": binding,
        "at_bound": bool(np.isclose(p_star, lo, rtol=1e-4) or np.isclose(p_star, hi, rtol=1e-4)),
    }


def constant_elasticity_optimum(elasticity: float, unit_cost: float) -> float:
    """Closed form (Lerner) optimum for q = A p^e with e < -1: p* = c e / (1 + e)."""
    if elasticity >= -1:
        raise ValueError("Interior optimum requires elasticity < -1")
    return unit_cost * elasticity / (1 + elasticity)


# ---------------------------------------------------------------- arrival rates

LEAD_BUCKETS = [(0, 7), (8, 30), (31, 90), (91, 180), (181, 365), (366, 800)]


def daily_request_counts(df: pd.DataFrame, hotel: str,
                         buckets=LEAD_BUCKETS) -> dict:
    """Daily number of booking requests (by booking date) per lead-time bucket.

    A booking date b is fully observed for bucket [lo, hi] when every arrival date
    b+lo..b+hi lies inside the data window, i.e. b in [first - lo, last - hi].
    """
    d = df.loc[df["hotel"] == hotel]
    first, last = d["arrival_date"].min(), d["arrival_date"].max()
    rows = {}
    for lo, hi in buckets:
        b = d.loc[d["lead_time"].between(lo, hi)]
        start = first - pd.Timedelta(days=lo)
        end = last - pd.Timedelta(days=hi)
        days = pd.date_range(start, end, freq="D")
        cnt = b.groupby("booking_date").size().reindex(days, fill_value=0)
        rows[f"{lo}-{hi}"] = cnt
    return rows


def fit_poisson(x) -> dict:
    x = np.asarray(x)
    lam = float(x.mean())
    ll = float(stats.poisson.logpmf(x, lam).sum())
    return {"lambda": lam, "loglik": ll, "aic": 2 * 1 - 2 * ll}


def fit_negbin(x) -> dict:
    """MLE of the negative binomial (mean mu, size r) via scipy.optimize."""
    x = np.asarray(x)
    m, v = x.mean(), x.var()
    r0 = m * m / (v - m) if v > m else 50.0

    vals, cnt = np.unique(x, return_counts=True)

    def nll(theta):
        r, mu = np.exp(theta)
        return -(cnt * stats.nbinom.logpmf(vals, r, r / (r + mu))).sum()

    res = optimize.minimize(nll, x0=np.log([max(r0, 1e-2), max(m, 1e-3)]), method="Nelder-Mead",
                            options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000})
    r, mu = np.exp(res.x)
    ll = -float(res.fun)
    return {"mu": float(mu), "size": float(r), "loglik": ll, "aic": 2 * 2 - 2 * ll,
            "dispersion_var_over_mean": float(1 + mu / r)}


def chi2_gof(x, dist: str, params: dict, min_expected: float = 5.0) -> dict:
    """Pearson chi-square GOF on pooled count bins (expected >= ``min_expected``)."""
    x = np.asarray(x)
    n = len(x)
    kmax = int(x.max())
    ks = np.arange(kmax + 1)
    if dist == "poisson":
        pmf = stats.poisson.pmf(ks, params["lambda"])
        n_par = 1
    else:
        r, mu = params["size"], params["mu"]
        pmf = stats.nbinom.pmf(ks, r, r / (r + mu))
        n_par = 2
    pmf[-1] += 1 - pmf.sum()  # right tail into last bin
    obs = np.bincount(x, minlength=kmax + 1).astype(float)
    exp = pmf * n
    # pool adjacent bins until expected >= min_expected
    o_b, e_b, co, ce = [], [], 0.0, 0.0
    for o, e in zip(obs, exp):
        co += o
        ce += e
        if ce >= min_expected:
            o_b.append(co)
            e_b.append(ce)
            co, ce = 0.0, 0.0
    if ce > 0 and e_b:
        o_b[-1] += co
        e_b[-1] += ce
    o_b, e_b = np.array(o_b), np.array(e_b)
    stat = float(((o_b - e_b) ** 2 / e_b).sum())
    dof = max(len(o_b) - 1 - n_par, 1)
    return {"stat": stat, "df": int(dof), "pvalue": float(stats.chi2.sf(stat, dof))}


def fit_arrival_distribution(x) -> dict:
    """Compare Poisson and negative binomial for a count series."""
    x = np.asarray(x).astype(int)
    po = fit_poisson(x)
    nb = fit_negbin(x)
    lr = max(2 * (nb["loglik"] - po["loglik"]), 0.0)
    # Poisson is on the boundary of the NB parameter space: 50:50 mixture of chi2_0, chi2_1
    lr_p = float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 1.0
    return {
        "n_days": int(len(x)),
        "mean": float(x.mean()),
        "var": float(x.var(ddof=1)),
        "poisson": {**po, "gof": chi2_gof(x, "poisson", po)},
        "negbin": {**nb, "gof": chi2_gof(x, "negbin", nb)},
        "lr_test_stat": float(lr),
        "lr_test_p": lr_p,
        "preferred": "negbin" if nb["aic"] < po["aic"] else "poisson",
    }
