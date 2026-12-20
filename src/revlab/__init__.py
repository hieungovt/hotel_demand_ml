"""
Hotel Revenue Management Lab.

Econometrics, causal inference and optimisation on the hotel bookings data:

- ``data``      weekly hotel x room type x market segment panel (+ optional Snowflake loader)
- ``panel``     pooled OLS / fixed effects / random effects + Hausman test
- ``iv``        2SLS price elasticity with leave-one-out instruments and weak-IV diagnostics
- ``demand``    SciPy demand curves, revenue-maximising prices, arrival-rate distributions
- ``did``       Lisbon tourist-tax difference-in-differences with randomization inference
- ``matching``  propensity-score matching for the non-refundable cancellation puzzle
- ``uplift``    uplift models for a deposit policy, evaluated with Qini curves
- ``mip``       pricing + room-allocation MIP solved with HiGHS and (optionally) Gurobi
- ``dp``        capacity-control dynamic programme vs EMSR-b vs FCFS, Monte Carlo evaluation
- ``reporting`` figure / table / JSON / markdown helpers

The package is importable as ``revlab`` once ``src/`` is on ``sys.path``
(this keeps it independent of the heavier ``src`` package imports such as Prophet).
"""

__version__ = "0.1.0"
