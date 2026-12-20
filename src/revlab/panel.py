"""
Panel-data models: pooled OLS, fixed effects, random effects and the Hausman test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_X = ["log_price", "lead_time", "weekend_share"]
SEASON_X = ["sin1", "cos1", "sin2", "cos2", "trend"]


@dataclass
class HausmanResult:
    statistic: float
    df: int
    pvalue: float
    preferred: str
    coef_diff: dict
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "statistic": self.statistic,
            "df": self.df,
            "pvalue": self.pvalue,
            "preferred": self.preferred,
            "coef_diff": self.coef_diff,
            "note": self.note,
        }


def hausman(fe_params: pd.Series, fe_cov: pd.DataFrame, re_params: pd.Series,
            re_cov: pd.DataFrame, alpha: float = 0.05) -> HausmanResult:
    """Classic Hausman test H0: RE is consistent (entity effects uncorrelated with X).

    H = (b_FE - b_RE)' [V_FE - V_RE]^- (b_FE - b_RE), chi2 with df = rank of the
    variance difference over the coefficients common to both models (constant excluded).
    Covariances should be the conventional (non-robust) ones, where RE is efficient
    under H0. A generalized inverse is used when V_FE - V_RE is not positive definite.
    """
    common = [c for c in fe_params.index if c in re_params.index and c.lower() != "const"]
    d = (fe_params[common] - re_params[common]).to_numpy(float)
    v = fe_cov.loc[common, common].to_numpy(float) - re_cov.loc[common, common].to_numpy(float)
    eig = np.linalg.eigvalsh(v)
    note = ""
    if eig.min() <= 0:
        note = "V_FE - V_RE not positive definite; generalized inverse used"
    stat = abs(float(d @ np.linalg.pinv(v) @ d))
    tol = max(eig.max(), 0) * 1e-10
    rank = int((eig > tol).sum())
    df = len(common)  # conventional choice: number of common coefficients
    p = float(stats.chi2.sf(stat, df))
    if rank < df:
        note = (note + "; " if note else "") + f"rank of V_FE - V_RE is {rank} < {df}"
    return HausmanResult(
        statistic=stat,
        df=df,
        pvalue=p,
        preferred="fixed_effects" if p < alpha else "random_effects",
        coef_diff=dict(zip(common, d.tolist())),
        note=note,
    )


def _prep(panel: pd.DataFrame, y: str, x: list[str]) -> pd.DataFrame:
    cols = [y] + x
    d = panel.dropna(subset=cols).copy()
    return d.set_index(["entity", "week"])


def fit_panel_models(panel: pd.DataFrame, y: str = "log_room_nights",
                     x: list[str] | None = None, seasonal: bool = True) -> dict:
    """Fit pooled OLS, two-way FE (clustered), entity FE and RE; run the Hausman test.

    The Hausman comparison uses entity-FE vs RE with identical regressors (``x`` plus
    seasonal Fourier terms and a trend so that common time variation is controlled in
    both). The headline FE specification uses entity + week effects with SEs clustered
    by entity.
    """
    from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects

    x = list(x or DEFAULT_X)
    xs = x + (SEASON_X if seasonal else [])
    d = _prep(panel, y, xs)
    exog = d[xs].copy()
    exog.insert(0, "const", 1.0)

    pooled = PooledOLS(d[y], exog).fit(cov_type="clustered", cluster_entity=True)
    fe_twoway = PanelOLS(d[y], d[x], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    fe_entity = PanelOLS(d[y], exog, entity_effects=True, drop_absorbed=True).fit()
    re = RandomEffects(d[y], exog).fit()
    h = hausman(fe_entity.params, fe_entity.cov, re.params, re.cov)

    def summ(res, names):
        return {
            n: {
                "coef": float(res.params[n]),
                "se": float(res.std_errors[n]),
                "pvalue": float(res.pvalues[n]),
            }
            for n in names
            if n in res.params.index
        }

    return {
        "n_obs": int(d.shape[0]),
        "n_entities": int(d.index.get_level_values(0).nunique()),
        "n_weeks": int(d.index.get_level_values(1).nunique()),
        "dependent": y,
        "pooled_ols": summ(pooled, x),
        "fe_twoway_clustered": summ(fe_twoway, x),
        "fe_entity": summ(fe_entity, x),
        "random_effects": summ(re, x),
        "re_theta_mean": float(np.asarray(re.theta).mean()),
        "rsquared_within_fe": float(fe_twoway.rsquared_within),
        "hausman": h.to_dict(),
        "_results": {"pooled": pooled, "fe_twoway": fe_twoway, "fe": fe_entity, "re": re},
    }


def coefficient_table(res: dict, x: list[str] | None = None) -> pd.DataFrame:
    """Tidy comparison table of the coefficients across the panel estimators."""
    x = list(x or DEFAULT_X)
    rows = []
    for model in ["pooled_ols", "fe_entity", "fe_twoway_clustered", "random_effects"]:
        for var in x:
            r = res[model].get(var)
            if r:
                rows.append({"model": model, "variable": var, **r})
    return pd.DataFrame(rows)
