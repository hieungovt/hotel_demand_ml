"""
Difference-in-differences for the Lisbon municipal tourist tax (EUR 1/night from 2016-01-01).

Treated: City Hotel (Lisbon). Control: Resort Hotel (Algarve). Unit of time: arrival week.

With two units and week fixed effects, the two-way FE DiD coefficient equals the OLS
coefficient of the weekly *gap* (Lisbon minus Algarve) on a post indicator, which is how it
is computed here (a statsmodels TWFE check is in the tests). Cluster-robust standard errors
need many clusters; with G = 2 they (and the wild cluster bootstrap, which has only
2^2 = 4 distinct sign draws) are meaningless. Inference is therefore by randomization
inference: the treatment date is reassigned to every admissible week and the observed
estimate is ranked within that placebo distribution. A Newey-West (HAC) time-series SE on
the gap regression is shown for reference only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import TAX_START


def gap_series(hp: pd.DataFrame, outcome: str, treated: str = "City Hotel",
               control: str = "Resort Hotel", weeks=None) -> pd.Series:
    """Weekly treated-minus-control gap in ``outcome`` (weeks where both are observed)."""
    w = hp.pivot(index="week_start", columns="hotel", values=outcome)
    if weeks is not None:
        w = w.loc[w.index.isin(weeks)]
    g = (w[treated] - w[control]).dropna()
    return g.sort_index()


def _design(index: pd.DatetimeIndex, cut: pd.Timestamp, seasonal: bool) -> np.ndarray:
    post = (index + pd.Timedelta(days=3) >= cut).astype(float)
    cols = [np.ones(len(index)), np.asarray(post)]
    if seasonal:
        woy = index.isocalendar().week.to_numpy(int)
        for k in (1, 2):
            cols += [np.sin(2 * np.pi * k * woy / 52.18), np.cos(2 * np.pi * k * woy / 52.18)]
    return np.column_stack(cols)


def did_estimate(gap: pd.Series, cut: pd.Timestamp = TAX_START, seasonal: bool = False) -> float:
    X = _design(gap.index, cut, seasonal)
    beta = np.linalg.lstsq(X, gap.to_numpy(float), rcond=None)[0]
    return float(beta[1])


def did_hac(gap: pd.Series, cut: pd.Timestamp = TAX_START, seasonal: bool = False,
            lags: int = 4) -> dict:
    X = _design(gap.index, cut, seasonal)
    res = sm.OLS(gap.to_numpy(float), X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"estimate": float(res.params[1]), "hac_se": float(res.bse[1]),
            "hac_p": float(res.pvalues[1])}


def admissible_cuts(index: pd.DatetimeIndex, min_pre: int = 8, min_post: int = 8) -> list:
    idx = pd.DatetimeIndex(sorted(index))
    return [idx[i] for i in range(min_pre, len(idx) - min_post + 1)]


def randomization_inference(gap: pd.Series, cut: pd.Timestamp = TAX_START,
                            seasonal: bool = False, min_pre: int = 8,
                            min_post: int = 8) -> dict:
    """Exact RI p-value over all admissible treatment start weeks.

    p = share of admissible cut weeks whose |estimate| >= |observed estimate|
    (the observed cut is part of the set, so p >= 1/K).
    """
    obs = did_estimate(gap, cut, seasonal)
    cuts = admissible_cuts(gap.index, min_pre, min_post)
    dist = np.array([did_estimate(gap, c, seasonal) for c in cuts])
    p = float(np.mean(np.abs(dist) >= abs(obs) - 1e-12))
    rank_p_one_sided = float(np.mean(dist >= obs - 1e-12)) if obs > 0 else float(
        np.mean(dist <= obs + 1e-12))
    return {"estimate": obs, "p_two_sided": p, "p_one_sided": rank_p_one_sided,
            "n_permutations": int(len(cuts)), "placebo_estimates": dist.tolist(),
            "placebo_cuts": [str(c.date()) for c in cuts]}


def event_study(gap: pd.Series, cut: pd.Timestamp = TAX_START, bin_weeks: int = 4,
                ref_bin: int = -1) -> pd.DataFrame:
    """Binned event study: mean gap per ``bin_weeks``-week bin relative to the cut,
    normalised to the reference bin (the last pre-period bin by default)."""
    first_post = gap.index[gap.index + pd.Timedelta(days=3) >= cut].min()
    rel = ((gap.index - first_post).days // 7).to_numpy()
    b = np.floor_divide(rel, bin_weeks)
    df = pd.DataFrame({"bin": b, "gap": gap.to_numpy()})
    g = df.groupby("bin")["gap"].agg(["mean", "std", "count"])
    g["coef"] = g["mean"] - g.loc[ref_bin, "mean"]
    g["se"] = np.sqrt(g["std"] ** 2 / g["count"] + g.loc[ref_bin, "std"] ** 2 / g.loc[ref_bin, "count"])
    g.loc[ref_bin, "se"] = 0.0
    g.index.name = "bin"
    return g.reset_index()


def placebo_pre_period(gap: pd.Series, cut: pd.Timestamp = TAX_START,
                       min_pre: int = 6, min_post: int = 6) -> dict:
    """Placebo: fake treatment date in the middle of the pre-period, pre data only,
    with its own randomization-inference p-value."""
    pre = gap.loc[gap.index + pd.Timedelta(days=3) < cut]
    fake = pre.index[len(pre) // 2]
    ri = randomization_inference(pre, fake, False, min_pre, min_post)
    return {"fake_date": str(fake.date()), "n_weeks": int(len(pre)),
            "estimate": ri["estimate"], "p_two_sided": ri["p_two_sided"],
            "n_permutations": ri["n_permutations"]}


def run_did(hp: pd.DataFrame, outcomes=("log_bookings", "log_adr", "cancel_rate", "lead_time"),
            weeks=None, cut: pd.Timestamp = TAX_START) -> dict:
    out = {}
    for y in outcomes:
        gap = gap_series(hp, y, weeks=weeks)
        out[y] = {
            "n_weeks": int(len(gap)),
            "n_pre": int((gap.index + pd.Timedelta(days=3) < cut).sum()),
            "basic": {**did_hac(gap, cut, False),
                      "ri": _slim(randomization_inference(gap, cut, False))},
            "seasonal": {**did_hac(gap, cut, True),
                         "ri": _slim(randomization_inference(gap, cut, True))},
            "placebo": placebo_pre_period(gap, cut),
        }
    return out


def _slim(ri: dict) -> dict:
    return {k: v for k, v in ri.items() if k not in ("placebo_estimates", "placebo_cuts")}
