"""
Single-resource capacity control: dynamic programming vs EMSR-b vs first-come-first-served.

Discrete-time model (Lee & Hersh / Talluri & van Ryzin): in period t at most one request
arrives, of fare class j with probability lam[t, j]. With x rooms left,

    V_t(x) = V_{t+1}(x) + sum_j lam[t, j] * max(r_j - (V_{t+1}(x) - V_{t+1}(x-1)), 0)

and the optimal policy accepts class j iff r_j >= bid price V_{t+1}(x) - V_{t+1}(x-1).

EMSR-b (Belobaba 1992) sets nested protection levels from normal approximations of class
demand; it is evaluated both static (set once) and re-optimised 20 times over the booking
horizon on the remaining demand forecast, as revenue-management systems run it. FCFS accepts every request while rooms remain. Policies are compared by Monte Carlo
simulation with common random numbers (identical demand paths for every policy), and the
revenue-per-available-room (RevPAR) lift is reported with paired bootstrap 95% CIs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- DP


def solve_dp(lam: np.ndarray, fares: np.ndarray, capacity: int) -> dict:
    """Backward recursion. ``lam`` is (T, K) arrival probabilities, ``fares`` (K,)."""
    lam = np.asarray(lam, float)
    fares = np.asarray(fares, float)
    T, K = lam.shape
    if np.any(lam.sum(1) > 1 + 1e-9):
        raise ValueError("At most one arrival per period: rows of lam must sum to <= 1")
    V = np.zeros((T + 1, capacity + 1))
    bid = np.zeros((T, capacity + 1))  # bid[t, x] = V[t+1, x] - V[t+1, x-1]
    for t in range(T - 1, -1, -1):
        nxt = V[t + 1]
        delta = np.empty(capacity + 1)
        delta[0] = np.inf
        delta[1:] = nxt[1:] - nxt[:-1]
        bid[t] = delta
        gain = np.maximum(fares[None, :] - delta[:, None], 0.0)  # (C+1, K)
        gain[0] = 0.0
        V[t] = nxt + gain @ lam[t]
    return {"V": V, "bid": bid, "value": float(V[0, capacity])}


# ---------------------------------------------------------------- EMSR-b


def emsr_b(fares, mean, sd) -> np.ndarray:
    """EMSR-b protection levels y_1..y_{K-1} (classes ordered by descending fare).

    y_j protects capacity for classes 1..j against class j+1:
    P(S_j > y_j) = r_{j+1} / rbar_j, S_j ~ N(sum mu, sqrt(sum sd^2)),
    rbar_j = demand-weighted mean fare of classes 1..j.
    """
    fares = np.asarray(fares, float)
    mean = np.asarray(mean, float)
    sd = np.asarray(sd, float)
    if np.any(np.diff(fares) > 0):
        raise ValueError("fares must be sorted in descending order")
    K = len(fares)
    y = np.zeros(K - 1)
    for j in range(K - 1):
        mu = mean[: j + 1].sum()
        sig = np.sqrt((sd[: j + 1] ** 2).sum())
        rbar = (fares[: j + 1] * mean[: j + 1]).sum() / mu
        y[j] = max(mu + sig * stats.norm.ppf(1 - fares[j + 1] / rbar), 0.0)
    return y


# ---------------------------------------------------------------- simulation


def simulate_arrivals(lam: np.ndarray, n_paths: int, seed: int = 0,
                      dispersion_size: float | None = None) -> np.ndarray:
    """Arrival class per (path, period); -1 = no arrival.

    When ``dispersion_size`` k is given, each path's intensity is scaled by
    G ~ Gamma(k, 1/k) (mean 1), which turns Poisson-like totals into negative-binomial
    totals with size k. Probabilities are capped so a period has at most one arrival.
    """
    rng = np.random.default_rng(seed)
    T, K = lam.shape
    u = rng.random((n_paths, T))
    g = rng.gamma(dispersion_size, 1 / dispersion_size, n_paths) if dispersion_size else np.ones(n_paths)
    out = np.full((n_paths, T), -1, dtype=np.int16)
    cum = np.cumsum(lam, axis=1)  # (T, K)
    for t in range(T):
        scale = np.minimum(g, 1.0 / max(cum[t, -1], 1e-12))
        thr = cum[t][None, :] * scale[:, None]  # (P, K)
        cls = (u[:, t, None] >= thr).sum(1)  # index of first threshold above u
        out[:, t] = np.where(cls < K, cls, -1)
    return out


def run_policy(arrivals: np.ndarray, fares: np.ndarray, capacity: int, policy: str,
               bid: np.ndarray | None = None, protection: np.ndarray | None = None) -> dict:
    P, T = arrivals.shape
    fares = np.asarray(fares, float)
    x = np.full(P, capacity, dtype=int)
    rev = np.zeros(P)
    prot = None
    if policy == "emsr_b":
        protection = np.asarray(protection, float)
        if protection.ndim == 1:  # static levels -> same for every period
            protection = np.tile(protection, (T, 1))
        # column k = rooms protected for classes above k (class 0 protects nothing)
        prot = np.column_stack([np.zeros(T), protection])
    for t in range(T):
        c = arrivals[:, t]
        has = c >= 0
        cc = np.where(has, c, 0)
        ok = has & (x > 0)
        if policy == "dp":
            ok &= fares[cc] >= bid[t, x] - 1e-9
        elif policy == "emsr_b":
            ok &= x > np.floor(prot[t, cc] + 1e-9)
        rev += np.where(ok, fares[cc], 0.0)
        x -= ok.astype(int)
    sold = capacity - x
    return {"revenue": rev, "sold": sold}


def emsr_b_schedule(lam: np.ndarray, fares, dispersion_size: float | None = None,
                    n_reopt: int = 20) -> np.ndarray:
    """EMSR-b protection levels re-optimised ``n_reopt`` times over the horizon using the
    expected *remaining* demand by class (how EMSR-b is run in practice). Returns (T, K-1)."""
    T, K = lam.shape
    rem = np.cumsum(lam[::-1], axis=0)[::-1]  # remaining mean demand from t onwards
    var_b = np.cumsum((lam * (1 - lam))[::-1], axis=0)[::-1]
    checkpoints = np.unique(np.linspace(0, T - 1, n_reopt).astype(int))
    out = np.zeros((T, K - 1))
    for i, c in enumerate(checkpoints):
        mean = np.maximum(rem[c], 1e-9)
        var = var_b[c] + (mean ** 2 / dispersion_size if dispersion_size else 0.0)
        y = emsr_b(fares, mean, np.sqrt(var))
        end = checkpoints[i + 1] if i + 1 < len(checkpoints) else T
        out[c:end] = y
    return out


def bootstrap_ratio_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0,
                       level: float = 0.95) -> tuple:
    """Paired bootstrap CI for mean(a)/mean(b) - 1 (in %)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n)) if n * n_boot <= 5e7 else None
    if idx is not None:
        r = a[idx].mean(1) / b[idx].mean(1) - 1
    else:
        r = np.array([(lambda i: a[i].mean() / b[i].mean() - 1)(rng.integers(0, n, n))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(r, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return 100 * float(a.mean() / b.mean() - 1), 100 * float(lo), 100 * float(hi)


def compare_policies(lam: np.ndarray, fares, capacity: int, n_paths: int = 10000,
                     seed: int = 0, dispersion_size: float | None = None,
                     class_sd: np.ndarray | None = None, n_boot: int = 2000) -> dict:
    """DP vs EMSR-b vs FCFS under common random numbers."""
    fares = np.asarray(fares, float)
    dp = solve_dp(lam, fares, capacity)
    mean = lam.sum(0)
    if class_sd is None:
        var = (lam * (1 - lam)).sum(0)
        if dispersion_size:
            var = var + mean ** 2 / dispersion_size
        class_sd = np.sqrt(var)
    prot = emsr_b(fares, mean, class_sd)
    sched = emsr_b_schedule(lam, fares, dispersion_size)
    arr = simulate_arrivals(lam, n_paths, seed, dispersion_size)
    res = {
        "fcfs": run_policy(arr, fares, capacity, "fcfs"),
        "emsr_b_static": run_policy(arr, fares, capacity, "emsr_b", protection=prot),
        "emsr_b": run_policy(arr, fares, capacity, "emsr_b", protection=sched),
        "dp": run_policy(arr, fares, capacity, "dp", bid=dp["bid"]),
    }
    summary = {}
    for k, v in res.items():
        r = v["revenue"]
        summary[k] = {
            "mean_revenue": float(r.mean()),
            "revpar": float(r.mean() / capacity),
            "revpar_se": float(r.std(ddof=1) / np.sqrt(len(r)) / capacity),
            "load_factor": float(v["sold"].mean() / capacity),
        }
    lifts = {}
    for a, b in [("dp", "emsr_b"), ("dp", "fcfs"), ("emsr_b", "fcfs"), ("dp", "emsr_b_static")]:
        est, lo, hi = bootstrap_ratio_ci(res[a]["revenue"], res[b]["revenue"], n_boot, seed)
        lifts[f"{a}_vs_{b}"] = {"lift_pct": est, "ci95": [lo, hi]}
    return {
        "capacity": int(capacity), "periods": int(lam.shape[0]), "n_paths": int(n_paths),
        "fares": fares.tolist(), "expected_demand_by_class": mean.tolist(),
        "expected_total_demand": float(mean.sum()),
        "demand_to_capacity": float(mean.sum() / capacity),
        "dp_expected_value": dp["value"], "emsr_b_protection_levels": prot.tolist(),
        "emsr_b_reoptimizations": 20,
        "policies": summary, "lifts": lifts, "_dp": dp, "_raw": res,
    }


# ---------------------------------------------------------------- calibration from data


def build_lambda(demand_bucket_class: np.ndarray, max_prob: float = 0.3) -> np.ndarray:
    """Turn expected requests per (lead bucket, class) - buckets ordered far -> near -
    into per-period arrival probabilities (each bucket split into equal micro-periods)."""
    rows = []
    for d in demand_bucket_class:
        tot = d.sum()
        n = max(int(np.ceil(tot / max_prob)), 1)
        rows.append(np.repeat((d / n)[None, :], n, axis=0))
    return np.vstack(rows)


def calibrate_from_data(df: pd.DataFrame, hotel: str = "City Hotel", n_classes: int = 4,
                        months: list | None = None, lead_buckets=None,
                        net_of_cancellations: bool = True) -> dict:
    """Fare classes, demand by lead-time bucket and capacity for one hotel.

    - fare classes: quantile groups of the *relative* rate (ADR / mean ADR of the same
      arrival week), so classes reflect price discrimination within a night rather than
      seasonality; class fare = mean relative rate x mean ADR of the scenario's nights;
    - nightly demand: requests covering each stay night (all bookings), by default net of
      the hotel's cancellation rate so that demand represents firm requests (set
      ``net_of_cancellations=False`` for a gross-request, capacity-tight scenario);
    - overdispersion: negative binomial fitted (scipy) to nightly net request totals;
    - capacity: 99th percentile of nightly occupied rooms (no inventory data exists).
    """
    from .demand import LEAD_BUCKETS, fit_negbin

    lead_buckets = lead_buckets or LEAD_BUCKETS
    d = df.loc[(df["hotel"] == hotel) & (df["adr"] > 0) & (df["nights"] > 0)].copy()
    d["rel"] = d["adr"] / d.groupby("week_start")["adr"].transform("mean")
    edges = np.quantile(d["rel"], np.linspace(0, 1, n_classes + 1))
    d["fare_class"] = np.clip(np.searchsorted(edges, d["rel"], side="right") - 1, 0, n_classes - 1)
    d["fare_class"] = n_classes - 1 - d["fare_class"]  # 0 = highest fare
    rel_fares = d.groupby("fare_class")["rel"].mean().sort_index().to_numpy()

    # expand stays to nights
    n = d["nights"].to_numpy()
    rep = np.repeat(np.arange(len(d)), n)
    offs = np.concatenate([np.arange(k) for k in n])
    night = d["arrival_date"].to_numpy()[rep] + offs.astype("timedelta64[D]")
    ex = pd.DataFrame({"night": night, "canceled": d["is_canceled"].to_numpy()[rep],
                       "adr": d["adr"].to_numpy()[rep],
                       "lead": d["lead_time"].to_numpy()[rep] + offs,
                       "cls": d["fare_class"].to_numpy()[rep]})
    lo, hi = d["arrival_date"].min(), d["arrival_date"].max()
    ex = ex.loc[(ex["night"] >= lo) & (ex["night"] <= hi)]
    occ_all = ex.loc[ex["canceled"] == 0].groupby("night").size()
    capacity = int(np.ceil(np.quantile(occ_all, 0.99)))
    if months:
        ex = ex.loc[pd.DatetimeIndex(ex["night"]).month.isin(months)]
    n_nights = ex["night"].nunique()
    cancel_rate = float(ex["canceled"].mean())
    fares = rel_fares * float(ex["adr"].mean())
    nightly = (ex.loc[ex["canceled"] == 0] if net_of_cancellations else ex).groupby("night").size()
    nb = fit_negbin(nightly.to_numpy())
    lb = np.array([b[0] for b in lead_buckets] + [10_000])
    ex["bucket"] = np.clip(np.searchsorted(lb, ex["lead"], side="right") - 1, 0, len(lead_buckets) - 1)
    counts = (ex.groupby(["bucket", "cls"]).size().unstack(fill_value=0)
              .reindex(index=range(len(lead_buckets)), columns=range(n_classes), fill_value=0))
    dem = counts.to_numpy(float) / n_nights * ((1 - cancel_rate) if net_of_cancellations else 1.0)
    dem = dem[::-1]  # far -> near
    return {
        "hotel": hotel, "fares": fares.tolist(), "capacity": capacity,
        "demand_bucket_class": dem, "buckets_far_to_near": [f"{a}-{b}" for a, b in lead_buckets][::-1],
        "expected_net_requests_per_night": float(dem.sum()),
        "cancel_rate": cancel_rate, "negbin_size": float(nb["size"]),
        "negbin_mu": float(nb["mu"]), "n_nights": int(n_nights), "months": months,
        "net_of_cancellations": net_of_cancellations,
    }
