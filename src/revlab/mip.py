"""
Pricing + room-allocation mixed-integer programme.

For each room type i and week w choose exactly one price level l from a discrete grid
(binary x[i,w,l]). Demand at that level is d[i,w,l] (from a fitted demand curve). Requests
for room type i can be served by room type j >= i (free upgrade, with an internal cost
per step), subject to the capacity of each room type. Prices must be non-decreasing in
room quality within a week.

Variables (in this order): x[i,w,l] binary, s[i,w,l] >= 0 (sales of i at level l),
y[i,j,w] >= 0 (requests of type i served in room j, j >= i).

    max  sum p[i,l] s[i,w,l] - sum u (j - i) y[i,j,w]
    s.t. sum_l x[i,w,l] = 1                                  (one price)
         s[i,w,l] <= d[i,w,l] x[i,w,l]                        (sell only at chosen price)
         sum_l s[i,w,l] = sum_{j>=i} y[i,j,w]                 (allocate sales to rooms)
         sum_{i<=j} y[i,j,w] <= cap[j]                        (capacity)
         sum_l p[i,l] x[i,w,l] <= sum_l p[i+1,l] x[i+1,w,l]   (price ladder)

The model is assembled once as (c, A, lb_row, ub_row, bounds, integrality) and handed to
HiGHS (``scipy.optimize.milp``) and, when available, Gurobi (``gurobipy``). The default
instance stays below 2,000 variables and constraints so that Gurobi's size-limited pip
licence can solve it.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


@dataclass
class PricingInstance:
    room_types: list
    weeks: list
    prices: np.ndarray          # (R, L)
    demand: np.ndarray          # (R, W, L)
    capacity: np.ndarray        # (R,)
    upgrade_cost: float = 10.0
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        R, W, L = self.demand.shape
        return R, W, L


@dataclass
class MatrixModel:
    c: np.ndarray
    A: sparse.csr_matrix
    lb: np.ndarray
    ub: np.ndarray
    var_lb: np.ndarray
    var_ub: np.ndarray
    integrality: np.ndarray
    index: dict

    @property
    def n_vars(self):
        return len(self.c)

    @property
    def n_cons(self):
        return self.A.shape[0]


def build_matrix(inst: PricingInstance) -> MatrixModel:
    R, W, L = inst.shape
    pairs = [(i, j) for i in range(R) for j in range(i, R)]
    nx = R * W * L
    ny = len(pairs) * W

    def xi(i, w, l):  # noqa: E741
        return (i * W + w) * L + l

    def si(i, w, l):  # noqa: E741
        return nx + (i * W + w) * L + l

    pidx = {p: k for k, p in enumerate(pairs)}

    def yi(i, j, w):
        return 2 * nx + pidx[(i, j)] * W + w

    n = 2 * nx + ny
    c = np.zeros(n)
    for i, w, l in itertools.product(range(R), range(W), range(L)):
        c[si(i, w, l)] = -inst.prices[i, l]
    for (i, j), w in itertools.product(pairs, range(W)):
        c[yi(i, j, w)] = inst.upgrade_cost * (j - i)

    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0

    def add(entries, lo, hi):
        nonlocal r
        for col, v in entries:
            rows.append(r)
            cols.append(col)
            vals.append(v)
        lb.append(lo)
        ub.append(hi)
        r += 1

    for i, w in itertools.product(range(R), range(W)):
        add([(xi(i, w, l), 1.0) for l in range(L)], 1.0, 1.0)
    for i, w, l in itertools.product(range(R), range(W), range(L)):
        add([(si(i, w, l), 1.0), (xi(i, w, l), -inst.demand[i, w, l])], -np.inf, 0.0)
    for i, w in itertools.product(range(R), range(W)):
        add([(si(i, w, l), 1.0) for l in range(L)]
            + [(yi(i, j, w), -1.0) for j in range(i, R)], 0.0, 0.0)
    for j, w in itertools.product(range(R), range(W)):
        add([(yi(i, j, w), 1.0) for i in range(j + 1)], -np.inf, float(inst.capacity[j]))
    for i, w in itertools.product(range(R - 1), range(W)):
        add([(xi(i, w, l), inst.prices[i, l]) for l in range(L)]
            + [(xi(i + 1, w, l), -inst.prices[i + 1, l]) for l in range(L)], -np.inf, 0.0)

    A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, n))
    var_lb = np.zeros(n)
    var_ub = np.full(n, np.inf)
    var_ub[:nx] = 1.0
    integrality = np.zeros(n, dtype=int)
    integrality[:nx] = 1
    return MatrixModel(c, A, np.array(lb), np.array(ub), var_lb, var_ub, integrality,
                       {"nx": nx, "ny": ny, "pairs": pairs, "R": R, "W": W, "L": L})


def solve_highs(m: MatrixModel, time_limit: float = 60.0, mip_rel_gap: float = 1e-6) -> dict:
    t0 = time.perf_counter()
    res = milp(c=m.c, constraints=LinearConstraint(m.A, m.lb, m.ub),
               integrality=m.integrality, bounds=Bounds(m.var_lb, m.var_ub),
               options={"time_limit": time_limit, "mip_rel_gap": mip_rel_gap, "disp": False})
    dt = time.perf_counter() - t0
    out = {"solver": "HiGHS (scipy.optimize.milp)", "status": res.message,
           "success": bool(res.success), "runtime_s": dt}
    if res.x is not None:
        out.update(objective=float(-res.fun), x=res.x,
                   mip_gap=float(getattr(res, "mip_gap", np.nan) or 0.0),
                   dual_bound=float(-getattr(res, "mip_dual_bound", res.fun)))
    return out


def gurobi_available() -> bool:
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        return True
    except Exception:
        return False


def solve_gurobi(m: MatrixModel, time_limit: float = 60.0, mip_rel_gap: float = 1e-6) -> dict:
    """Solve the same matrix model with Gurobi; returns {'skipped': reason} if unavailable."""
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError:
        return {"solver": "Gurobi", "skipped": "gurobipy not installed"}
    try:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        model = gp.Model(env=env)
        vtype = np.where(m.integrality == 1, GRB.BINARY, GRB.CONTINUOUS)
        x = model.addMVar(m.n_vars, lb=m.var_lb, ub=m.var_ub, vtype=vtype)
        A = m.A.tocsr()
        eq = np.isclose(m.lb, m.ub)
        le = ~eq & np.isfinite(m.ub)
        ge = ~eq & np.isfinite(m.lb)
        if eq.any():
            model.addMConstr(A[eq], x, "=", m.ub[eq])
        if le.any():
            model.addMConstr(A[le], x, "<", m.ub[le])
        if ge.any():
            model.addMConstr(A[ge], x, ">", m.lb[ge])
        model.setObjective(m.c @ x, GRB.MINIMIZE)
        model.Params.TimeLimit = time_limit
        model.Params.MIPGap = mip_rel_gap
        t0 = time.perf_counter()
        model.optimize()
        dt = time.perf_counter() - t0
        out = {"solver": f"Gurobi {'.'.join(map(str, gp.gurobi.version()))}",
               "status": int(model.Status), "success": model.Status == GRB.OPTIMAL,
               "runtime_s": dt}
        if model.SolCount:
            out.update(objective=float(-model.ObjVal), x=np.array(x.X), mip_gap=float(model.MIPGap),
                       dual_bound=float(-model.ObjBound))
        model.dispose()
        env.dispose()
        return out
    except Exception as exc:  # licence / size-limit errors
        return {"solver": "Gurobi", "skipped": f"{type(exc).__name__}: {exc}"}


def decode(inst: PricingInstance, m: MatrixModel, x: np.ndarray) -> pd.DataFrame:
    R, W, L = inst.shape
    nx = m.index["nx"]
    xs = x[:nx].reshape(R, W, L)
    ss = x[nx:2 * nx].reshape(R, W, L)
    rows = []
    for i, w in itertools.product(range(R), range(W)):
        lvl = int(np.argmax(xs[i, w]))
        rows.append({"room_type": inst.room_types[i], "week": str(inst.weeks[w]),
                     "price_level": lvl, "price": float(inst.prices[i, lvl]),
                     "demand_at_price": float(inst.demand[i, w, lvl]),
                     "sold": float(ss[i, w].sum())})
    return pd.DataFrame(rows)


def brute_force(inst: PricingInstance) -> float:
    """Enumerate every price assignment and solve the allocation LP (tiny instances only)."""
    R, W, L = inst.shape
    best = -np.inf
    for combo in itertools.product(range(L), repeat=R * W):
        lv = np.array(combo).reshape(R, W)
        ok = all(inst.prices[i, lv[i, w]] <= inst.prices[i + 1, lv[i + 1, w]]
                 for i in range(R - 1) for w in range(W))
        if not ok:
            continue
        total = 0.0
        for w in range(W):
            pairs = [(i, j) for i in range(R) for j in range(i, R)]
            c = np.array([-(inst.prices[i, lv[i, w]]) + inst.upgrade_cost * (j - i) for i, j in pairs])
            A, b = [], []
            for i in range(R):
                A.append([1.0 if p[0] == i else 0.0 for p in pairs])
                b.append(inst.demand[i, w, lv[i, w]])
            for j in range(R):
                A.append([1.0 if p[1] == j else 0.0 for p in pairs])
                b.append(inst.capacity[j])
            r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=(0, None), method="highs")
            total += -r.fun
        best = max(best, total)
    return float(best)


def instance_from_data(df: pd.DataFrame, hotel: str = "City Hotel", n_rooms: int = 5,
                       n_weeks: int = 12, multipliers=(0.8, 0.9, 1.0, 1.1, 1.2, 1.3),
                       elasticity: float = -1.2, upgrade_cost: float = 10.0,
                       capacity: dict | None = None, realized: bool = True) -> PricingInstance:
    """Build the default instance from the last ``n_weeks`` full weeks of ``hotel``.

    Base demand = realized (non-cancelled) room-nights per room type and arrival week at
    the observed mean ADR (``realized=False`` uses all booked room-nights); demand at other
    grid prices follows a constant-elasticity curve with the supplied (assumed) elasticity.
    Capacity = estimated rooms x 7 nights.
    """
    from .data import priced_stays

    s = priced_stays(df.loc[df["hotel"] == hotel])
    vol = s.groupby("reserved_room_type")["nights"].sum().sort_values(ascending=False)
    rooms = list(vol.index[:n_rooms])
    rooms = list(s.loc[s["reserved_room_type"].isin(rooms)].groupby("reserved_room_type")["adr"]
                 .mean().sort_values().index)
    days = s.groupby("week_start")["arrival_date"].nunique()
    full = days.index[days == 7]
    weeks = list(sorted(full)[-n_weeks:])
    s["realized_nights"] = s["nights"] * (1 - s["is_canceled"])
    demand_col = "realized_nights" if realized else "nights"
    g = (s.loc[s["week_start"].isin(weeks) & s["reserved_room_type"].isin(rooms)]
         .groupby(["reserved_room_type", "week_start"])
         .agg(rn=(demand_col, "sum"), adr=("adr", "mean")))
    pr = (s.loc[s["week_start"].isin(weeks) & s["reserved_room_type"].isin(rooms)]
          .groupby("reserved_room_type")["adr"].mean().sort_values())
    rooms = list(pr.index)  # quality ladder = ascending reference price
    p_ref = pr.to_numpy()
    mult = np.asarray(multipliers)
    prices = np.round(p_ref[:, None] * mult[None, :], 2)
    R, W, L = len(rooms), len(weeks), len(mult)
    demand = np.zeros((R, W, L))
    for i, rt in enumerate(rooms):
        for w, wk in enumerate(weeks):
            base = g["rn"].get((rt, wk), 0.0)
            demand[i, w, :] = base * mult ** elasticity
    if capacity is None:
        rooms_est = estimate_rooms(df, hotel)
        cap = np.array([7.0 * rooms_est.get(rt, 0.0) for rt in rooms])
    else:
        cap = np.array([capacity[rt] for rt in rooms], float)
    return PricingInstance(rooms, [str(pd.Timestamp(w).date()) for w in weeks], prices, demand,
                           cap, upgrade_cost, meta={"hotel": hotel, "p_ref": p_ref.tolist(),
                                                    "elasticity": elasticity,
                                                    "multipliers": list(mult)})


def estimate_rooms(df: pd.DataFrame, hotel: str, q: float = 0.99) -> dict:
    """Rooms per type ~ high quantile of nightly occupied rooms (non-cancelled stays by
    assigned room type). The dataset has no inventory, so this is an estimate."""
    d = df.loc[(df["hotel"] == hotel) & (df["is_canceled"] == 0) & (df["nights"] > 0)]
    n = d["nights"].to_numpy()
    rep = np.repeat(np.arange(len(d)), n)
    offs = np.concatenate([np.arange(k) for k in n]) if len(n) else np.array([], int)
    nights = d["arrival_date"].to_numpy()[rep] + offs.astype("timedelta64[D]")
    occ = pd.DataFrame({"room": d["assigned_room_type"].to_numpy()[rep], "night": nights})
    lo, hi = d["arrival_date"].min(), d["arrival_date"].max()
    occ = occ.loc[(occ["night"] >= lo) & (occ["night"] <= hi)]
    daily = occ.groupby(["room", "night"]).size().unstack(0, fill_value=0)
    return {k: float(np.ceil(np.quantile(v, q))) for k, v in daily.items()}


def random_instance(R: int = 3, W: int = 2, L: int = 3, seed: int = 0) -> PricingInstance:
    rng = np.random.default_rng(seed)
    base_p = np.sort(rng.uniform(60, 150, R))
    mult = np.linspace(0.8, 1.2, L)
    prices = np.round(base_p[:, None] * mult[None, :], 2)
    base_d = rng.uniform(20, 80, (R, W))
    demand = base_d[:, :, None] * (mult ** -1.5)[None, None, :]
    cap = rng.uniform(15, 60, R)
    return PricingInstance([f"R{i}" for i in range(R)], list(range(W)), prices, demand, cap, 8.0)


def run_mip(inst: PricingInstance, time_limit: float = 60.0) -> dict:
    m = build_matrix(inst)
    h = solve_highs(m, time_limit)
    g = solve_gurobi(m, time_limit)
    out = {"n_vars": m.n_vars, "n_binary": int(m.integrality.sum()), "n_constraints": m.n_cons,
           "highs": {k: v for k, v in h.items() if k != "x"},
           "gurobi": {k: v for k, v in g.items() if k != "x"}}
    if "objective" in h and "objective" in g:
        out["abs_objective_diff"] = abs(h["objective"] - g["objective"])
        out["rel_objective_diff"] = out["abs_objective_diff"] / max(abs(h["objective"]), 1e-9)
    if "x" in h:
        plan = decode(inst, m, h["x"])
        out["_plan"] = plan
        # baseline: always charge the reference price (multiplier 1.0) with the same allocation
        ref = int(np.argmin(np.abs(np.asarray(inst.meta.get("multipliers", [1.0])) - 1.0))) \
            if inst.meta.get("multipliers") else None
        if ref is not None:
            out["baseline_ref_price_revenue"] = fixed_price_revenue(inst, ref)
            out["lift_vs_ref_price_pct"] = 100 * (h["objective"] / out["baseline_ref_price_revenue"] - 1)
    return out


def fixed_price_revenue(inst: PricingInstance, level: int) -> float:
    """Optimal allocation (LP) when every room type/week is priced at grid level ``level``."""
    R, W, L = inst.shape
    fixed = PricingInstance(inst.room_types, inst.weeks, inst.prices[:, [level]],
                            inst.demand[:, :, [level]], inst.capacity, inst.upgrade_cost)
    m = build_matrix(fixed)
    return float(solve_highs(m)["objective"])
