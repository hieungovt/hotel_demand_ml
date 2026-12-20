"""
Uplift modelling: which bookings would a deposit requirement actually keep from cancelling?

Treatment T = deposit required (Non Refund or Refundable), outcome Y = 1 if the booking is
NOT cancelled. Learners: T-learner, X-learner (gradient boosting) and the propensity-adjusted
class-transformation (transformed outcome) approach. Models are evaluated on a held-out set
with Qini curves and the area under the Qini curve (AUQC) relative to random targeting.

Caveat: deposits were not randomized. Learners use the observed covariates and the Qini
evaluation is inverse-propensity weighted, which only removes *observed* selection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression


def _clf(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                          min_samples_leaf=50, random_state=seed)


def _reg(seed):
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                         min_samples_leaf=50, random_state=seed)


def fit_propensity(X, t, seed: int = 0):
    m = _clf(seed).fit(X, t)
    return m


class TLearner:
    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, t, y):
        t = np.asarray(t).astype(bool)
        self.m1 = _clf(self.seed).fit(X[t], y[t])
        self.m0 = _clf(self.seed).fit(X[~t], y[~t])
        return self

    def predict(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class XLearner:
    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, t, y, e=None):
        t = np.asarray(t).astype(bool)
        y = np.asarray(y, float)
        self.m1 = _clf(self.seed).fit(X[t], y[t])
        self.m0 = _clf(self.seed).fit(X[~t], y[~t])
        d1 = y[t] - self.m0.predict_proba(X[t])[:, 1]
        d0 = self.m1.predict_proba(X[~t])[:, 1] - y[~t]
        self.g1 = _reg(self.seed).fit(X[t], d1)
        self.g0 = _reg(self.seed).fit(X[~t], d0)
        self.ps = fit_propensity(X, t, self.seed)
        return self

    def predict(self, X):
        e = np.clip(self.ps.predict_proba(X)[:, 1], 0.01, 0.99)
        return e * self.g0.predict(X) + (1 - e) * self.g1.predict(X)


class ClassTransformation:
    """Transformed-outcome learner: E[Y (T - e) / (e (1 - e)) | X] = tau(X)."""

    def __init__(self, seed: int = 0, clip: float = 0.05):
        self.seed = seed
        self.clip = clip

    def fit(self, X, t, y, e=None):
        t = np.asarray(t).astype(float)
        if e is None:
            e = fit_propensity(X, t.astype(int), self.seed).predict_proba(X)[:, 1]
        e = np.clip(e, self.clip, 1 - self.clip)
        z = np.asarray(y, float) * (t - e) / (e * (1 - e))
        self.m = _reg(self.seed).fit(X, z)
        return self

    def predict(self, X):
        return self.m.predict(X)


def qini_curve(score, y, t, w=None, n_points: int = 101) -> pd.DataFrame:
    """Qini curve: incremental successes when targeting the top fraction by ``score``.

    Q(phi) = Y_T(phi) - Y_C(phi) * N_T(phi) / N_C(phi), with optional weights (e.g.
    inverse propensity), normalised by the total (weighted) population size.
    """
    score = np.asarray(score, float)
    y = np.asarray(y, float)
    t = np.asarray(t).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    order = np.argsort(-score, kind="stable")
    y, t, w = y[order], t[order], w[order]
    nt = np.cumsum(w * t)
    nc = np.cumsum(w * ~t)
    yt = np.cumsum(w * y * t)
    yc = np.cumsum(w * y * ~t)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = yt - np.where(nc > 0, yc * nt / nc, 0.0)
    total = w.sum()
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).round().astype(int))
    frac = np.concatenate([[0.0], (np.cumsum(w)[idx]) / total])
    qv = np.concatenate([[0.0], q[idx] / total])
    return pd.DataFrame({"fraction": frac, "qini": qv})


def auqc(curve: pd.DataFrame) -> float:
    """Area between the Qini curve and the random-targeting line."""
    f, q = curve["fraction"].to_numpy(), curve["qini"].to_numpy()
    random_line = f * q[-1]
    g = q - random_line
    return float(np.sum((g[1:] + g[:-1]) * np.diff(f)) / 2)


def uplift_by_decile(score, y, t, w=None, n_bins: int = 10) -> pd.DataFrame:
    score = np.asarray(score, float)
    y = np.asarray(y, float)
    t = np.asarray(t).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    ranks = pd.qcut(pd.Series(-score).rank(method="first"), n_bins, labels=False)
    rows = []
    for b in range(n_bins):
        m = (ranks == b).to_numpy()
        tt, cc = m & t, m & ~t
        r1 = np.sum(w[tt] * y[tt]) / max(np.sum(w[tt]), 1e-12)
        r0 = np.sum(w[cc] * y[cc]) / max(np.sum(w[cc]), 1e-12)
        rows.append({"decile": b + 1, "predicted_uplift": float(score[m].mean()),
                     "observed_uplift": float(r1 - r0), "n": int(m.sum()),
                     "n_treated": int(tt.sum())})
    return pd.DataFrame(rows)


def run_uplift(X_train, t_train, y_train, X_test, t_test, y_test, seed: int = 0,
               ipw: bool = True) -> dict:
    """Fit all learners; Qini/AUQC on the test set (IPW-weighted when ``ipw``)."""
    t_train = np.asarray(t_train).astype(int)
    y_train = np.asarray(y_train).astype(int)
    ps_model = LogisticRegression(max_iter=3000, C=1.0)
    mu, sd = X_train.mean(), X_train.std().replace(0, 1)
    ps_model.fit((X_train - mu) / sd, t_train)
    e_tr = ps_model.predict_proba((X_train - mu) / sd)[:, 1]
    e_te = np.clip(ps_model.predict_proba((X_test - mu) / sd)[:, 1], 0.02, 0.98)
    w = np.where(np.asarray(t_test) == 1, 1 / e_te, 1 / (1 - e_te)) if ipw else None

    learners = {
        "t_learner": TLearner(seed).fit(X_train, t_train, y_train),
        "x_learner": XLearner(seed).fit(X_train, t_train, y_train),
        "class_transformation": ClassTransformation(seed).fit(X_train, t_train, y_train, e_tr),
    }
    rng = np.random.default_rng(seed)
    scores = {k: m.predict(X_test) for k, m in learners.items()}
    scores["random"] = rng.random(len(X_test))
    curves, results, deciles = {}, {}, {}
    for k, s in scores.items():
        c = qini_curve(s, y_test, t_test, w)
        curves[k] = c
        results[k] = {"auqc": auqc(c), "mean_predicted_uplift": float(np.mean(s)),
                      "qini_at_30pct": float(np.interp(0.3, c["fraction"], c["qini"]))}
        deciles[k] = uplift_by_decile(s, y_test, t_test, w)
    return {"results": results, "curves": curves, "deciles": deciles, "scores": scores,
            "overall_effect_ipw": float(curves["random"]["qini"].iloc[-1])}


def simulate_uplift(n: int = 8000, seed: int = 0):
    """Randomized experiment with heterogeneous effect tau(x) = 0.4*1[x1>0] - 0.15."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                      "x3": rng.uniform(size=n)})
    t = rng.binomial(1, 0.5, n)
    tau = 0.4 * (X["x1"] > 0) - 0.15
    base = 0.4 + 0.1 * np.tanh(X["x2"])
    y = rng.binomial(1, np.clip(base + tau * t, 0, 1))
    return X, t, y, tau.to_numpy()
