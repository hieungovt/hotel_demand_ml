# Hotel Revenue Management Lab — Build Plan

Upgrade of `hotel_demand_ml` from a cancellation classifier + demand forecaster into a
revenue-management lab covering econometrics, causal inference, and optimization.
Existing pieces (FastAPI, Docker, CI, cancellation model, Prophet forecaster) carry over.

Data: `data/raw/hotel_bookings.csv` (119,390 bookings, arrivals 2015-07-01 → 2017-08-31,
114 arrival weeks). H1 = Resort Hotel (Algarve), H2 = City Hotel (Lisbon).

## Package layout

```
src/revlab/
  __init__.py
  data.py           # load/clean, arrival date, weekly panel builder, optional Snowflake loader
  panel.py          # FE / RE / pooled OLS + Hausman test (linearmodels)
  iv.py             # 2SLS price elasticity, first-stage F, Stock-Yogo / Kleibergen-Paap, Sargan/Hansen
  demand.py         # scipy curve_fit demand curves, scipy minimize revenue-optimal price,
                    # scipy.stats fit of arrival rates (Poisson vs NegBin, KS / chi2 GOF)
  did.py            # Lisbon tourist tax (2016-01-01) DiD, weekly event study, placebo dates,
                    # randomization inference over placebo treatment dates
  matching.py       # propensity score (logit), NN caliper matching, IPW, balance table (SMD), ATT
  uplift.py         # T-learner / X-learner / class-transformation, Qini + uplift curves, AUQC
  mip.py            # price-level + room-allocation MIP; one matrix formulation solved by
                    # HiGHS (scipy.optimize.milp / highspy) and Gurobi (gurobipy, optional)
  dp.py             # capacity-control DP (Bellman), bid prices, EMSR-b, Monte Carlo sim
                    # with bootstrap CIs on RevPAR lift
  reporting.py      # figure/table helpers writing to reports/figures, reports/tables
scripts/run_lab.py  # runs every module end-to-end, writes reports/results.json + figures
```

## Module specs

1. **Panel** — aggregate to hotel × reserved_room_type × market_segment × arrival ISO week.
   Outcomes: room-nights booked (and log), realized (non-cancelled) room-nights.
   Regressors: log mean ADR, lead time mean, share weekend, week-of-year seasonality.
   Entity = hotel×room×segment, time = week. Fit PooledOLS, PanelOLS (entity + time FE,
   clustered SE), RandomEffects; Hausman test (implement the statistic; chi2 df = #common coefs).
2. **IV / 2SLS** — endogenous log price. Instrument: leave-one-out mean log ADR of the
   *same hotel × room type × week* in **other** market segments / distribution channels
   (Hausman-style instrument), with entity + time FE. Report OLS vs 2SLS elasticities,
   first-stage F / partial R², Kleibergen-Paap rk Wald F vs Stock-Yogo 10% critical value,
   overid test when 2 instruments (segments-based + channels-based), Durbin-Wu-Hausman endogeneity.
3. **SciPy** — `curve_fit` for constant-elasticity, logit and linear demand per hotel×room;
   compare by AIC/RMSE. `minimize`/`minimize_scalar` for revenue-maximizing price (with
   bounds, and capacity-constrained version). `scipy.stats`: fit daily booking-arrival
   counts by lead-time bucket to Poisson vs negative binomial (MLE), GOF tests; these rates
   feed the DP simulator.
4. **DiD** — Lisbon municipal tourist tax started 2016-01-01 (€1/night). Treated = City
   Hotel, control = Resort Hotel. Outcomes: weekly bookings, mean ADR, cancellation rate,
   lead time. Two-way FE DiD + weekly event study (leads/lags) + placebo test (fake dates
   in pre-period). With only 2 clusters cluster-robust SE are invalid → randomization
   inference: permute treatment date over admissible weeks, report exact p-value; also
   wild cluster bootstrap noted as infeasible with G=2. Be honest about limits.
5. **Matching** — naive: Non Refund cancels ~99% vs ~28% No Deposit. Treatment = Non Refund.
   Covariates: lead_time, market_segment, distribution_channel, agent (top-k + other),
   company flag, customer_type, hotel, arrival month, country (top-k), previous cancellations,
   adults, special requests. Logit propensity, 1:1 NN with caliper 0.2·sd(logit ps),
   common support trimming, SMD balance table before/after, ATT with bootstrap CI, IPW
   comparison, Rosenbaum-style sensitivity remark. Discuss selection from group / TA-TO blocks.
6. **Uplift** — treatment = deposit required (Non Refund or Refundable) vs none; outcome =
   NOT cancelling. Learners: T-learner, X-learner (gradient boosting), class-transformation.
   Train/test split, Qini curves + AUQC, uplift-by-decile, compare to random targeting.
   Clearly caveat that treatment is non-random (use propensity weighting in the Qini eval).
7. **MIP** — choose one price level per hotel × room type × week from a discrete grid
   (binary x) using fitted demand curves; allocate demand to rooms with upgrade matrix
   (room type j can serve request type i if j ≥ i), capacity per room type, upgrade cost.
   Build once as (c, A, bounds, integrality); solve with HiGHS and Gurobi; compare
   objective, gap, runtime. Keep the default instance under 2000 vars/constraints so the
   pip-bundled size-limited Gurobi license works; skip Gurobi gracefully if unavailable.
8. **DP** — single-resource capacity control: capacity C, T booking periods, K fare classes
   with arrival probabilities from module 3 fits. Solve Bellman recursion → protection
   levels / bid prices. Implement EMSR-b (Belobaba). Monte Carlo simulation (≥10k
   paths, common random numbers) comparing DP vs EMSR-b vs FCFS: revenue, RevPAR, load factor,
   lift % with bootstrap 95% CI.

## Integration
- `requirements.txt`: add scipy, linearmodels, highspy, gurobipy (optional section), statsmodels.
- FastAPI: new endpoints `/revlab/optimal-price`, `/revlab/booking-control` (DP accept/reject
  decision given remaining capacity, period, fare), `/revlab/results`.
- Streamlit: a "Revenue Lab" page summarizing results.
- Tests for every module (synthetic data with known ground truth where possible, e.g. IV
  recovers known elasticity, DP ≥ EMSR-b on simulated demand, MIP HiGHS == Gurobi objective).
- CI: ruff + pytest; keep CI green.
- `reports/REVENUE_LAB_REPORT.md` with real numbers produced by `scripts/run_lab.py`.
- Notebook `notebooks/04_revenue_lab.ipynb` (optional, executed).
- README: new section + fix badge/clone URLs to `hieungovt/hotel_demand_ml`.

## Authorship
Sole author/contributor: **hieungovt <hieu@vt.edu>**. Commits use that identity only, with
no co-author trailers or tool attributions in commit messages or PR text.
