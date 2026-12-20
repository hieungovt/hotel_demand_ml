"""
FastAPI router for the Revenue Management Lab.

Endpoints work without any trained model files:

- ``POST /revlab/optimal-price``     revenue/profit-maximising price for a constant-elasticity
                                      demand curve anchored at a reference price and demand
- ``POST /revlab/booking-control``   DP accept/reject decision (bid price) for a request
- ``GET  /revlab/results``           the latest ``reports/results.json`` produced by run_lab
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import demand, dp
from .reporting import load_results

router = APIRouter(prefix="/revlab", tags=["revenue-lab"])

# Fallback DP instance (used when reports/results.json is not available): 4 fare classes,
# demand arriving over 3 lead-time blocks (far -> near).
_DEFAULT_DP = {
    "fares": [150.0, 112.0, 95.0, 74.0],
    "capacity": 100,
    "demand_bucket_class": [[5.0, 8.0, 10.0, 12.0], [10.0, 9.0, 9.0, 8.0], [9.0, 4.0, 3.0, 3.0]],
    "source": "built-in default",
}


class OptimalPriceRequest(BaseModel):
    reference_price: float = Field(..., gt=0, description="current price (e.g. ADR)")
    reference_demand: float = Field(..., gt=0, description="demand at the reference price")
    elasticity: float = Field(-1.5, lt=0, description="constant price elasticity (assumed)")
    unit_cost: float = Field(0.0, ge=0, description="variable cost per unit sold")
    capacity: float | None = Field(None, gt=0, description="optional capacity limit")
    min_multiplier: float = Field(0.5, gt=0)
    max_multiplier: float = Field(2.0, gt=0)


class OptimalPriceResponse(BaseModel):
    price: float
    quantity: float
    revenue: float
    profit: float
    capacity_binding: bool
    at_bound: bool
    reference_profit: float


class BookingControlRequest(BaseModel):
    remaining_capacity: int = Field(..., ge=0)
    periods_remaining: int = Field(..., ge=1, description="booking periods left before arrival")
    fare_class: int | None = Field(None, ge=0, description="0 = highest fare class")
    fare: float | None = Field(None, gt=0, description="offered rate (alternative to fare_class)")


class BookingControlResponse(BaseModel):
    accept: bool
    fare: float
    bid_price: float
    remaining_capacity: int
    period: int
    total_periods: int
    fares: list[float]
    instance: str


@router.post("/optimal-price", response_model=OptimalPriceResponse)
def optimal_price(req: OptimalPriceRequest):
    if req.min_multiplier >= req.max_multiplier:
        raise HTTPException(status_code=400, detail="min_multiplier must be < max_multiplier")
    A = req.reference_demand / req.reference_price ** req.elasticity

    def q(p):
        return A * p ** req.elasticity

    lo, hi = req.min_multiplier * req.reference_price, req.max_multiplier * req.reference_price
    res = demand.optimal_price(q, (lo, hi), unit_cost=req.unit_cost, capacity=req.capacity)
    ref_q = min(req.reference_demand, req.capacity) if req.capacity else req.reference_demand
    return {**res, "reference_profit": (req.reference_price - req.unit_cost) * ref_q}


@lru_cache(maxsize=1)
def _dp_model():
    inst = dict(_DEFAULT_DP)
    res = load_results()
    try:
        cal = res["dp"]["city_all_year_net"]["calibration"]
        inst = {"fares": cal["fares"], "capacity": int(cal["capacity"]),
                "demand_bucket_class": cal["demand_bucket_class"],
                "source": "reports/results.json: city_all_year_net"}
    except (TypeError, KeyError):
        pass
    lam = dp.build_lambda(np.asarray(inst["demand_bucket_class"], float))
    sol = dp.solve_dp(lam, np.asarray(inst["fares"], float), inst["capacity"])
    return inst, lam.shape[0], sol["bid"]


@router.post("/booking-control", response_model=BookingControlResponse)
def booking_control(req: BookingControlRequest):
    inst, T, bid = _dp_model()
    fares = [float(f) for f in inst["fares"]]
    if req.fare is None and req.fare_class is None:
        raise HTTPException(status_code=400, detail="Provide fare_class or fare")
    if req.fare is not None:
        fare = float(req.fare)
    else:
        if req.fare_class >= len(fares):
            raise HTTPException(status_code=400, detail=f"fare_class must be < {len(fares)}")
        fare = fares[req.fare_class]
    x = min(req.remaining_capacity, inst["capacity"])
    t = T - min(req.periods_remaining, T)
    b = float(bid[t, x]) if x > 0 else float("inf")
    return {
        "accept": bool(x > 0 and fare >= b - 1e-9),
        "fare": fare,
        "bid_price": b if np.isfinite(b) else 1e12,
        "remaining_capacity": x,
        "period": t,
        "total_periods": T,
        "fares": fares,
        "instance": inst["source"],
    }


@router.get("/results")
def results():
    res = load_results()
    if res is None:
        raise HTTPException(status_code=404, detail="No results yet: run `python scripts/run_lab.py`")
    return res
