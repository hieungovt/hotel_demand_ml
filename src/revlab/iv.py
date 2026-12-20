"""
Instrumental-variables estimation of the price elasticity of demand.

Prices are set in response to demand shocks the analyst does not see, so OLS of
log quantity on log price is biased towards zero (or even positive). We use
Hausman-style leave-one-out instruments: the mean log price of the *same hotel, same room
type, same week* in other market segments (``z_seg``) and in other distribution channels
(``z_chan``). Both specifications absorb entity and week fixed effects.

Diagnostics reported:
- first-stage F (conventional and cluster-robust; with one endogenous regressor the
  cluster-robust Wald F equals the Kleibergen-Paap rk Wald F) and partial R^2,
- Stock-Yogo critical values (10% maximal IV size) as the weak-IV benchmark,
- overidentification (Sargan, robust Wooldridge score) when two instruments are used,
- Durbin-Wu-Hausman endogeneity tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Stock & Yogo (2005) critical values, 1 endogenous regressor, 10% maximal IV size.
STOCK_YOGO_10PCT_SIZE = {1: 16.38, 2: 19.93, 3: 22.30}
# 10% maximal relative bias (requires >= 3 instruments); kept for reference.
STOCK_YOGO_10PCT_BIAS = {3: 9.08}


def demean_twoway(df: pd.DataFrame, cols: list[str], entity: str, time: str,
                  tol: float = 1e-10, max_iter: int = 1000) -> pd.DataFrame:
    """Remove entity and time means (alternating projections; exact for unbalanced panels)."""
    out = df[cols].astype(float).copy()
    for _ in range(max_iter):
        prev = out.to_numpy().copy()
        out = out - out.groupby(df[entity]).transform("mean")
        out = out - out.groupby(df[time]).transform("mean")
        if np.max(np.abs(out.to_numpy() - prev)) < tol:
            break
    return out


def _cluster_wald(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, idx: list[int]) -> tuple:
    """OLS with cluster-robust covariance; Wald test that coefs in ``idx`` are zero."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros((k, k))
    uniq, inv = np.unique(clusters, return_inverse=True)
    S = np.zeros((len(uniq), k))
    np.add.at(S, inv, X * e[:, None])
    meat = S.T @ S
    g = len(uniq)
    adj = g / (g - 1) * (n - 1) / (n - k)
    V = adj * XtX_inv @ meat @ XtX_inv
    bi = b[idx]
    W = float(bi @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ bi)
    # conventional F as well
    s2 = e @ e / (n - k)
    Vc = s2 * XtX_inv
    Wc = float(bi @ np.linalg.pinv(Vc[np.ix_(idx, idx)]) @ bi)
    return b, W, Wc, e


def iv_elasticity(panel: pd.DataFrame, y: str = "log_room_nights", endog: str = "log_price",
                  instruments: list[str] | None = None, controls: list[str] | None = None,
                  entity: str = "entity", time: str = "week") -> dict:
    """OLS vs 2SLS elasticity with two-way FE, clustered by entity, plus IV diagnostics."""
    from linearmodels.iv import IV2SLS

    instruments = list(instruments or ["z_seg"])
    controls = list(controls or ["lead_time", "weekend_share"])
    cols = [y, endog] + instruments + controls
    d = panel.dropna(subset=cols).reset_index(drop=True)
    dm = demean_twoway(d, cols, entity, time)
    clusters = d[entity].to_numpy()
    n = len(d)
    n_ent = d[entity].nunique()
    n_time = d[time].nunique()
    # degrees of freedom absorbed by the fixed effects
    df_fe = n_ent + n_time - 1

    W = dm[controls].to_numpy() if controls else np.empty((n, 0))
    Z = dm[instruments].to_numpy()
    x = dm[endog].to_numpy()
    yy = dm[y].to_numpy()

    # first stage: x on [Z, W]
    X1 = np.column_stack([Z, W])
    b1, wald_r, wald_c, e1 = _cluster_wald(X1, x, clusters, list(range(len(instruments))))
    k_z = len(instruments)
    k1 = X1.shape[1]
    dof_conv = n - k1 - df_fe
    # small-sample adjust the conventional F for absorbed FE
    f_conv = wald_c / k_z * dof_conv / (n - k1)
    f_kp = wald_r / k_z
    # partial R^2 of instruments (after partialling out W)
    if W.shape[1]:
        pw = W @ np.linalg.pinv(W)
        x_res = x - pw @ x
        Z_res = Z - pw @ Z
    else:
        x_res, Z_res = x, Z
    fit = Z_res @ np.linalg.lstsq(Z_res, x_res, rcond=None)[0]
    partial_r2 = float(1 - ((x_res - fit) ** 2).sum() / (x_res ** 2).sum())

    exog = pd.DataFrame(W, columns=controls) if controls else None
    ols_X = pd.DataFrame(np.column_stack([x, W]), columns=[endog] + controls)
    ols = IV2SLS(pd.Series(yy, name=y), ols_X, None, None).fit(
        cov_type="clustered", clusters=pd.Series(clusters)
    )
    tsls = IV2SLS(
        pd.Series(yy, name=y), exog, pd.Series(x, name=endog),
        pd.DataFrame(Z, columns=instruments),
    ).fit(cov_type="clustered", clusters=pd.Series(clusters))
    tsls_unadj = IV2SLS(
        pd.Series(yy, name=y), exog, pd.Series(x, name=endog),
        pd.DataFrame(Z, columns=instruments),
    ).fit(cov_type="unadjusted")

    # Durbin-Wu-Hausman (control-function, cluster-robust): add first-stage residual
    cf_X = np.column_stack([x, W, e1])
    _, w_cf, _, _ = _cluster_wald(cf_X, yy, clusters, [cf_X.shape[1] - 1])
    dwh_p = float(stats.chi2.sf(w_cf, 1))

    sy = STOCK_YOGO_10PCT_SIZE.get(k_z)
    out = {
        "instruments": instruments,
        "controls": controls,
        "n_obs": int(n),
        "n_entities": int(n_ent),
        "n_weeks": int(n_time),
        "ols": {
            "elasticity": float(ols.params[endog]),
            "se": float(ols.std_errors[endog]),
        },
        "tsls": {
            "elasticity": float(tsls.params[endog]),
            "se": float(tsls.std_errors[endog]),
            "ci95": [float(v) for v in tsls.conf_int().loc[endog]],
            "pvalue": float(tsls.pvalues[endog]),
        },
        "first_stage": {
            "coefs": dict(zip(instruments, [float(v) for v in b1[:k_z]])),
            "f_conventional": float(f_conv),
            "f_kleibergen_paap": float(f_kp),
            "partial_r2": partial_r2,
            "stock_yogo_10pct_size_cv": sy,
            "weak_by_stock_yogo": bool(sy is not None and f_kp < sy),
            "weak_by_rule_of_thumb_10": bool(f_kp < 10),
        },
        "endogeneity": {
            "dwh_control_function_robust_stat": float(w_cf),
            "dwh_control_function_robust_p": dwh_p,
            "wu_hausman_stat": float(tsls_unadj.wu_hausman().stat),
            "wu_hausman_p": float(tsls_unadj.wu_hausman().pval),
        },
    }
    if k_z > 1:
        s = tsls_unadj.sargan
        wo = tsls.wooldridge_overid
        out["overid"] = {
            "sargan_stat": float(s.stat), "sargan_p": float(s.pval),
            "wooldridge_score_stat": float(wo.stat), "wooldridge_score_p": float(wo.pval),
        }
    return out


def simulate_iv_panel(n_entities: int = 60, n_weeks: int = 80, elasticity: float = -1.5,
                      confounding: float = 0.8, strength: float = 1.0,
                      seed: int = 0) -> pd.DataFrame:
    """Synthetic panel with an endogenous price and a valid cost-shifter instrument.

    log q = a_i + g_t + elasticity * log p + u
    log p = b_i + h_t + strength * z + confounding * u + v
    """
    rng = np.random.default_rng(seed)
    ent = np.repeat(np.arange(n_entities), n_weeks)
    wk = np.tile(np.arange(n_weeks), n_entities)
    a = rng.normal(0, 1, n_entities)[ent]
    b = rng.normal(4.5, 0.3, n_entities)[ent]
    g = rng.normal(0, 0.3, n_weeks)[wk]
    h = rng.normal(0, 0.1, n_weeks)[wk]
    z = rng.normal(0, 0.2, ent.size)
    u = rng.normal(0, 0.3, ent.size)
    v = rng.normal(0, 0.1, ent.size)
    lp = b + h + strength * z + confounding * u + v
    lq = 3 + a + g + elasticity * lp + u
    lead = rng.normal(60, 10, ent.size)
    wknd = rng.uniform(0, 1, ent.size)
    z2 = z + rng.normal(0, 0.1, ent.size)  # second valid instrument
    return pd.DataFrame({
        "entity": ent.astype(str), "week": wk, "log_room_nights": lq, "log_price": lp,
        "z_seg": z, "z_chan": z2, "lead_time": lead, "weekend_share": wknd,
    })
