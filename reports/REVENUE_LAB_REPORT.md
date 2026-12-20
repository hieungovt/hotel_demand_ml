# Hotel Revenue Management Lab - Results

All figures below are produced by `python scripts/run_lab.py` from `data/raw/hotel_bookings.csv` and stored in `reports/results.json`, `reports/tables/` and `reports/figures/`.

Data: 119,390 bookings, arrivals 2015-07-01 to 2017-08-31 (114 arrival weeks). Resort Hotel = Algarve, City Hotel = Lisbon. The weekly panel has 3,818 hotel x room type x market segment x week cells over 42 entities observed in at least 30 weeks.

## Headline numbers

| Question | Result |
|---|---|
| Fixed or random effects? | Hausman chi2(8) = 92.9, p < 0.001 -> **fixed effects** |
| Price elasticity, OLS vs 2SLS (entity + week FE, z = other-segment price) | OLS 0.421 vs 2SLS 0.750 (SE 0.277); first-stage KP F = 109.3 |
| Same, with hotel x week FE (both instruments) | 2SLS 1.360 (SE 3.425); KP F = 0.48 vs Stock-Yogo 19.93 -> weak |
| Lisbon tax DiD, log bookings (seasonal spec) | 0.337 (randomization-inference p = 0.103, 97 placebo dates) |
| Lisbon tax DiD, log ADR (seasonal spec) | 0.162 (RI p = 0.062) |
| Non Refund effect on cancellation | naive 71.0% pts -> matched ATT 36.2% pts [35.5%, 37.1%], IPW 28.0% pts |
| Uplift (deposit -> not cancelling), best AUQC (IPW) | class_transformation: 0.0176 vs random -0.0002 |
| Pricing + allocation MIP (900 vars, 588 rows) | HiGHS 2,368,291; Gurobi 2,368,291 (abs diff = 3.41e-07) |
| DP vs EMSR-b RevPAR lift (Lisbon, firm demand) | 0.34% [95% CI 0.33%, 0.36%] |
| DP vs EMSR-b RevPAR lift (Lisbon, gross requests, tight capacity) | 0.64% [0.55%, 0.72%] |

## 1. Panel data: fixed vs random effects

Outcome: log room-nights booked per hotel x room type x segment x arrival week. Regressors: log mean ADR, mean lead time, weekend-night share; seasonal Fourier terms and a trend in the FE/RE comparison. Two-way FE uses entity and week effects with entity-clustered SEs.

| Model | log price coef | SE | p |
|---|---|---|---|
| Pooled OLS | -0.769 | 0.236 | 0.001 |
| Entity FE | 0.480 | 0.052 | < 0.001 |
| Two-way FE (clustered) | 0.463 | 0.170 | 0.006 |
| Random effects | 0.456 | 0.052 | < 0.001 |

Hausman statistic 92.86 on 8 df (p < 0.001): the entity effects are correlated with the regressors, so random effects is inconsistent and **fixed effects** is preferred. Note: V_FE - V_RE not positive definite; generalized inverse used; rank of V_FE - V_RE is 1 < 8.

Within entities the price coefficient is **positive**: weeks with higher prices are weeks with more bookings. This is not an upward-sloping demand curve; it is the price-setting response to demand that motivates the IV section.

![IV elasticities](figures/iv_elasticities.png)

## 2. Instrumental variables: price elasticity

Instruments are leave-one-out mean log ADRs for the same hotel x room type x week in *other* market segments (`z_seg`) and *other* distribution channels (`z_chan`). Kleibergen-Paap F is the cluster-robust first-stage Wald F (one endogenous regressor).

| Spec | Time FE | n | OLS | 2SLS (SE) | KP F | Stock-Yogo 10% | partial R2 | DWH p | Sargan p |
|---|---|---|---|---|---|---|---|---|---|
| week_fe_z_seg | week | 3,638 | 0.421 | 0.750 (0.277) | 109.31 | 16.38 | 0.293 | 0.028 | n/a |
| week_fe_z_chan | week | 3,618 | 0.426 | 0.710 (0.268) | 119.71 | 16.38 | 0.302 | 0.040 | n/a |
| week_fe_both | week | 3,615 | 0.426 | 0.726 (0.271) | 57.22 | 19.93 | 0.310 | 0.033 | 0.340 |
| hotel_week_fe_both | hotel_week | 3,615 | 0.175 | 1.360 (3.425) | 0.48 | 19.93 | 0.001 | 0.656 | 0.284 |

With entity + week effects the instruments are strong (KP F = 109.3), but 2SLS gives a *positive* elasticity (0.750). Strength is not validity: prices in other segments of the same room and week respond to the same room-week demand shock (events, city-wide demand), so the exclusion restriction fails and the estimate inherits the simultaneity bias. The Sargan test cannot detect this because both instruments share the same flaw. Absorbing hotel x week effects removes the common shock, but then the instruments have almost no first-stage power (KP F = 0.48, below the Stock-Yogo critical value of 19.93); the 2SLS estimate (1.360, SE 3.425) is uninformative. Conclusion: this dataset does not identify a credible demand elasticity with Hausman-style instruments. A cost shifter or a randomized price test is needed. The optimization modules below therefore treat the elasticity as an explicit assumption and report sensitivity to it.

## 3. SciPy: demand curves, optimal prices, arrival rates

`curve_fit` was used on weekly room-nights vs mean ADR with slopes restricted to be non-positive:

| Cell | weeks | raw log-log slope | best by AIC | fit on bound? |
|---|---|---|---|---|
| City Hotel / A | 114 | 1.587 | constant_elasticity | yes |
| City Hotel / D | 112 | 3.745 | constant_elasticity | yes |
| Resort Hotel / A | 114 | 0.190 | linear | yes |

The raw relation slopes upward and the constrained fits sit at the zero-slope bound, which is the same endogeneity seen in sections 1-2.

Revenue-maximizing price (`minimize_scalar`, SLSQP when capacity binds) for City Hotel A over the last 12 full weeks, **assuming** elasticity -1.5 and a variable cost of EUR 20 per occupied room-night, with capacity 1015 room-nights/week (estimated from occupancy): capacity binds in 100% of weeks; mean optimal price EUR 116.88 vs observed EUR 117.56; profit change 2.14% (assumption-driven, not an estimate).

Booking-request arrivals (daily counts by lead-time bucket, `scipy.stats` + MLE):

| Hotel | lead bucket | days | mean | variance | NB size | LR p (NB vs Poisson) | GOF p Poisson | GOF p NB |
|---|---|---|---|---|---|---|---|---|
| City Hotel | 0-7 | 786 | 13.70 | 87.1 | 2.59 | < 0.001 | < 0.001 | < 0.001 |
| City Hotel | 8-30 | 771 | 16.12 | 204.3 | 1.51 | < 0.001 | < 0.001 | < 0.001 |
| City Hotel | 31-90 | 734 | 27.58 | 1144.9 | 1.10 | < 0.001 | < 0.001 | < 0.001 |
| City Hotel | 91-180 | 704 | 23.50 | 987.9 | 0.58 | < 0.001 | < 0.001 | 0.035 |
| City Hotel | 181-365 | 609 | 14.34 | 1437.7 | 0.26 | < 0.001 | < 0.001 | < 0.001 |
| City Hotel | 366-800 | 359 | 0.90 | 132.6 | 0.00 | < 0.001 | < 0.001 | 1.000 |
| Resort Hotel | 0-7 | 786 | 11.31 | 83.0 | 2.11 | < 0.001 | < 0.001 | 0.050 |
| Resort Hotel | 8-30 | 771 | 8.13 | 50.5 | 1.89 | < 0.001 | < 0.001 | < 0.001 |
| Resort Hotel | 31-90 | 734 | 10.73 | 126.9 | 1.34 | < 0.001 | < 0.001 | < 0.001 |
| Resort Hotel | 91-180 | 704 | 10.33 | 187.1 | 0.78 | < 0.001 | < 0.001 | < 0.001 |
| Resort Hotel | 181-365 | 609 | 8.85 | 660.0 | 0.31 | < 0.001 | < 0.001 | 0.528 |
| Resort Hotel | 366-800 | 359 | 0.23 | 7.6 | 0.01 | < 0.001 | < 0.001 | 0.008 |

Counts are strongly overdispersed: the negative binomial is preferred in 12/12 buckets, but it passes the chi-square GOF test (p > 0.05) in only 2/12. The remaining misfit comes from seasonality and day-of-week effects that a single distribution per bucket does not capture. The NB dispersion feeds the DP simulator as a gamma demand multiplier.

![Demand curves](figures/demand_curves.png)

![Arrival fits](figures/arrival_rate_fits.png)

## 4. Difference-in-differences: Lisbon tourist tax (2016-01-01)

Treated: Lisbon (City Hotel); control: Algarve (Resort Hotel); weekly arrivals, full weeks only. With two units, TWFE DiD = regression of the weekly Lisbon-Algarve gap on a post indicator. Cluster-robust SEs (G = 2) and the wild cluster bootstrap (only 4 sign patterns) are not usable, so inference is by randomization over admissible start weeks (at least 8 weeks on each side). HAC p-values are shown for contrast only.

| Outcome | spec | estimate | HAC p | RI p (two-sided) | placebo estimate (pre-period) | placebo RI p |
|---|---|---|---|---|---|---|
| log_bookings | basic | 0.284 | 0.014 | 0.247 | -0.099 | 0.800 |
| log_bookings | seasonal | 0.337 | < 0.001 | 0.103 | -0.099 | 0.800 |
| log_adr | basic | 0.173 | 0.430 | 0.340 | 0.742 | 0.533 |
| log_adr | seasonal | 0.162 | 0.020 | 0.062 | 0.742 | 0.533 |
| cancel_rate | basic | -0.053 | 0.274 | 0.443 | -0.113 | 0.600 |
| cancel_rate | seasonal | -0.078 | 0.238 | 0.392 | -0.113 | 0.600 |
| lead_time | basic | -9.673 | 0.528 | 0.247 | -24.011 | 0.533 |
| lead_time | seasonal | -8.093 | 0.663 | 0.320 | -24.011 | 0.533 |

No outcome shows a tax effect that is significant at 5% under randomization inference. Where HAC p-values look significant and RI p-values do not, the gap series has persistent swings that a single post dummy picks up at many placebo dates. There are only 26 pre-tax weeks, and the EUR 1/night tax is about 1% of ADR, so the design has little power. Treat these estimates as descriptive.

![DiD](figures/did_event_study_ri.png)

## 5. Matching: does a non-refundable deposit raise cancellations?

Treated: Non Refund (14,587 bookings, cancel rate 99.4%); control: No Deposit (104,641, 28.4%). Logit propensity on lead time, segment, channel, top agents, company flag, customer type, hotel, arrival month, top countries, previous cancellations, party size, requests and more; 1:1 nearest neighbour with replacement within a 0.2 sd caliper on the logit score, after common-support trimming.

| Estimate | value |
|---|---|
| Naive difference | 71.0% pts |
| Matched ATT (95% bootstrap CI) | 36.2% pts [35.5%, 37.1%] |
| Matched ATT, caliper 0.05 sd | 36.6% pts |
| IPW ATT | 28.0% pts |
| Treated matched / unique controls used | 13,328 / 382 |
| max abs SMD before -> after matching | 1.79 -> 0.90 (68% of covariates below 0.1) |
| Smallest Rosenbaum Gamma tested with p > 0.05 | 200 |

Adjusting for who books Non Refund more than halves the gap (naive 71.0% -> matched 36.2% pts). Non Refund bookings are concentrated in Groups (62.9%), Offline TA/TO (34.3%) bookings, which points to group and tour-operator allotments that are released in bulk. Overlap is poor: mean propensity is 0.87 for treated vs 0.019 for controls, and only 382 distinct controls serve as matches for 13,328 treated bookings. Balance remains imperfect after matching (some SMDs above 0.1), so the matched effect is better read as an upper bound on the effect of the deposit policy than as a causal estimate. The residual most likely reflects block-release behaviour that the covariates do not capture.

![Matching](figures/matching_balance.png)

## 6. Uplift: which bookings would a deposit keep from cancelling?

Treatment = deposit required (Non Refund or Refundable) (12.4% of bookings); outcome = not cancelled; 50/50 train/test split (59,528/59,862). Qini curves on the test set are inverse-propensity weighted.

| Model | AUQC (IPW) | AUQC (unweighted) | Qini at 30% (IPW) | share predicted uplift > 0 |
|---|---|---|---|---|
| t_learner | 0.0078 | -0.0081 | -0.0297 | 10.3% |
| x_learner | -0.0010 | -0.0168 | -0.0215 | 3.5% |
| class_transformation | 0.0176 | -0.0068 | 0.0014 | 6.3% |
| random | -0.0002 | -0.0001 | -0.0346 | - |

The IPW overall effect of a deposit on not-cancelling is -0.114 per booking. It is negative, the same selection pattern as in section 5. The best learner (class_transformation) has a top-decile observed uplift of 0.191 vs predicted 0.202. Unweighted AUQCs differ from the IPW ones, which shows how much the ranking depends on correcting for non-random deposits. Treatment was not randomized, so use these models to rank candidates for a randomized deposit test, not to set policy directly.

![Qini](figures/uplift_qini.png)

## 7. Pricing and room-allocation MIP (HiGHS vs Gurobi)

Lisbon, room types B, A, D, E, F (ordered by price), last 12 full weeks, 6 price levels (0.8x to 1.3x reference ADR), upgrades to higher room types at EUR 10 per step, and a price ladder (higher room type >= lower) each week. Demand is realized room-nights scaled by an **assumed** constant elasticity.

| Elasticity | vars / binaries / rows | HiGHS obj | HiGHS s | Gurobi obj | Gurobi s | abs diff | lift vs reference prices | mean price multiplier |
|---|---|---|---|---|---|---|---|---|
| -0.8 | 900 / 360 / 588 | 2,479,159 | 0.06 | 2,479,159 | 0.11 | 4.7e-10 | 5.88% | 1.275 |
| -1.5 | 900 / 360 / 588 | 2,368,291 | 17.08 | 2,368,291 | 0.23 | 3.4e-07 | 1.15% | 0.952 |
| -2.5 | 900 / 360 / 588 | 2,393,227 | 10.33 | 2,393,227 | 0.17 | 1.0e-07 | 2.21% | 0.950 |

HiGHS and Gurobi reach the same optimum (relative difference < 1e-6) for every elasticity, so the formulation does not depend on the solver. The model stays under 2,000 variables and constraints, the limit of Gurobi's pip license.
The optimal price level depends on the assumed elasticity, as expected: with inelastic demand (|e| < 1) raising price always increases revenue, so the grid maximum is chosen.

## 8. Dynamic programming vs EMSR-b vs FCFS

Single-night capacity control with 4 fare classes. Classes are quartiles of the rate relative to the week's mean ADR. Arrivals come from data by lead-time bucket and class, with negative-binomial overdispersion (gamma multiplier per path), and capacity is the 99th percentile of nightly occupied rooms. EMSR-b is re-optimized 20 times over the booking horizon; a static EMSR-b is shown too. Policies are simulated on identical demand paths (10,000 paths, common random numbers) with paired bootstrap CIs.

| Scenario | capacity | demand / capacity | RevPAR FCFS | EMSR-b static | EMSR-b | DP | DP vs EMSR-b | DP vs FCFS | EMSR-b vs FCFS |
|---|---|---|---|---|---|---|---|---|---|
| city_all_year_net | 224 | 0.75 | 74.14 | 72.25 | 74.81 | 75.07 | 0.34% [0.33%, 0.36%] | 1.26% [1.20%, 1.31%] | 0.91% [0.87%, 0.95%] |
| city_all_year_gross | 224 | 1.32 | 95.54 | 94.71 | 103.61 | 104.28 | 0.64% [0.55%, 0.72%] | 9.15% [8.90%, 9.38%] | 8.45% [8.29%, 8.60%] |
| resort_summer_net | 183 | 0.96 | 156.08 | 137.62 | 157.06 | 157.32 | 0.17% [0.16%, 0.18%] | 0.80% [0.76%, 0.83%] | 0.62% [0.59%, 0.66%] |

The DP policy beats re-optimized EMSR-b in every scenario, with lifts of 0.17-0.64% and CIs that exclude zero. EMSR-b is close to optimal once it is re-optimized, which matches the literature. Static EMSR-b, set once at the start of the horizon, does worse than FCFS here because fare classes do not arrive in strict low-before-high order. Limitations: one night at a time (no multi-night stays or network effects), no cancellations or overbooking in the control model, and capacity is estimated because the data has no inventory.

![DP](figures/dp_revpar_lift.png)

## Limitations

- Two hotels, one in each region: DiD inference relies on randomization over dates, with low power.
- No exogenous price variation: elasticities are not credibly identified, and the optimization modules use assumed elasticities with sensitivity.
- Deposit policy is self-selected: matching and uplift adjust only for observed covariates.
- Capacities are estimated from occupancy.

_Run time: 152.6 s._
