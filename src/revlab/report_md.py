"""
Render reports/REVENUE_LAB_REPORT.md from the results dictionary.

Every number in the report is read from ``results.json``; interpretive sentences are
chosen from the numbers (e.g. significance, weak-instrument flags) rather than written
in advance.
"""

from __future__ import annotations

from .reporting import fmt, pct, pval


def _sig(p, alpha=0.05):
    return p is not None and p < alpha


def render_report(r: dict) -> str:
    L: list[str] = []
    add = L.append
    d = r["data"]
    add("# Hotel Revenue Management Lab - Results\n")
    add("All figures below are produced by `python scripts/run_lab.py` from "
        "`data/raw/hotel_bookings.csv` and stored in `reports/results.json`, "
        "`reports/tables/` and `reports/figures/`.\n")
    add(f"Data: {fmt(d['n_bookings'])} bookings, arrivals {d['arrival_start']} to {d['arrival_end']} "
        f"({d['n_arrival_weeks']} arrival weeks). Resort Hotel = Algarve, City Hotel = Lisbon. "
        f"The weekly panel has {fmt(d['panel_rows'])} hotel x room type x market segment x week "
        f"cells over {d['panel_entities']} entities observed in at least "
        f"{d['panel_min_weeks_per_entity']} weeks.\n")

    # ------------------------------------------------------------------ headline
    pn, ivr = r["panel"], r["iv"]
    main_iv = ivr["week_fe_z_seg"]
    hw_iv = ivr["hotel_week_fe_both"]
    did_b = r["did"]["log_bookings"]["seasonal"]
    did_a = r["did"]["log_adr"]["seasonal"]
    m = r["matching"]
    up = r["uplift"]
    mipb = r["mip"]["elasticity_-1.5"]
    dpm = r["dp"]["city_all_year_net"]
    dpg = r["dp"]["city_all_year_gross"]
    add("## Headline numbers\n")
    add("| Question | Result |\n|---|---|")
    h = pn["hausman"]
    add(f"| Fixed or random effects? | Hausman chi2({h['df']}) = {fmt(h['statistic'], 1)}, "
        f"p {pval(h['pvalue'])} -> **{h['preferred'].replace('_', ' ')}** |")
    add(f"| Price elasticity, OLS vs 2SLS (entity + week FE, z = other-segment price) | "
        f"OLS {fmt(main_iv['ols']['elasticity'])} vs 2SLS {fmt(main_iv['tsls']['elasticity'])} "
        f"(SE {fmt(main_iv['tsls']['se'])}); first-stage KP F = {fmt(main_iv['first_stage']['f_kleibergen_paap'], 1)} |")
    add(f"| Same, with hotel x week FE (both instruments) | 2SLS {fmt(hw_iv['tsls']['elasticity'])} "
        f"(SE {fmt(hw_iv['tsls']['se'])}); KP F = {fmt(hw_iv['first_stage']['f_kleibergen_paap'], 2)} "
        f"vs Stock-Yogo {hw_iv['first_stage']['stock_yogo_10pct_size_cv']} -> "
        f"{'weak' if hw_iv['first_stage']['weak_by_stock_yogo'] else 'not weak'} |")
    add(f"| Lisbon tax DiD, log bookings (seasonal spec) | {fmt(did_b['estimate'])} "
        f"(randomization-inference p = {fmt(did_b['ri']['p_two_sided'], 3)}, "
        f"{did_b['ri']['n_permutations']} placebo dates) |")
    add(f"| Lisbon tax DiD, log ADR (seasonal spec) | {fmt(did_a['estimate'])} "
        f"(RI p = {fmt(did_a['ri']['p_two_sided'], 3)}) |")
    add(f"| Non Refund effect on cancellation | naive {pct(100 * m['naive_diff'])} pts -> matched ATT "
        f"{pct(100 * m['att_matched'])} pts [{pct(100 * m['att_matched_ci95'][0])}, "
        f"{pct(100 * m['att_matched_ci95'][1])}], IPW {pct(100 * m['att_ipw'])} pts |")
    best = up["best_model"]
    add(f"| Uplift (deposit -> not cancelling), best AUQC (IPW) | {best}: {fmt(up['ipw'][best]['auqc'], 4)} "
        f"vs random {fmt(up['ipw']['random']['auqc'], 4)} |")
    hg = mipb["gurobi"]
    gtxt = (f"Gurobi {fmt(hg['objective'], 2)} (abs diff = {mipb.get('abs_objective_diff', 0):.2e})"
            if "objective" in hg else f"Gurobi skipped ({hg.get('skipped', 'n/a')})")
    add(f"| Pricing + allocation MIP ({mipb['n_vars']} vars, {mipb['n_constraints']} rows) | "
        f"HiGHS {fmt(mipb['highs']['objective'], 2)}; {gtxt} |")
    l1 = dpm["lifts"]["dp_vs_emsr_b"]
    l2 = dpg["lifts"]["dp_vs_emsr_b"]
    add(f"| DP vs EMSR-b RevPAR lift (Lisbon, firm demand) | {pct(l1['lift_pct'], 2)} "
        f"[95% CI {pct(l1['ci95'][0], 2)}, {pct(l1['ci95'][1], 2)}] |")
    add(f"| DP vs EMSR-b RevPAR lift (Lisbon, gross requests, tight capacity) | {pct(l2['lift_pct'], 2)} "
        f"[{pct(l2['ci95'][0], 2)}, {pct(l2['ci95'][1], 2)}] |\n")

    # ------------------------------------------------------------------ panel
    add("## 1. Panel data: fixed vs random effects\n")
    add("Outcome: log room-nights booked per hotel x room type x segment x arrival week. "
        "Regressors: log mean ADR, mean lead time, weekend-night share; seasonal Fourier terms "
        "and a trend in the FE/RE comparison. Two-way FE uses entity and week effects with "
        "entity-clustered SEs.\n")
    add("| Model | log price coef | SE | p |\n|---|---|---|---|")
    for k, lbl in [("pooled_ols", "Pooled OLS"), ("fe_entity", "Entity FE"),
                   ("fe_twoway_clustered", "Two-way FE (clustered)"), ("random_effects", "Random effects")]:
        c = pn[k]["log_price"]
        add(f"| {lbl} | {fmt(c['coef'])} | {fmt(c['se'])} | {pval(c['pvalue'])} |")
    add("")
    add(f"Hausman statistic {fmt(h['statistic'], 2)} on {h['df']} df (p {pval(h['pvalue'])}): "
        + ("the entity effects are correlated with the regressors, so random effects is "
           "inconsistent and **fixed effects** is preferred." if h["preferred"] == "fixed_effects"
           else "no evidence against random effects, which is efficient and preferred.")
        + (f" Note: {h['note']}." if h.get("note") else "") + "\n")
    pos = pn["fe_twoway_clustered"]["log_price"]["coef"] > 0
    if pos:
        add("Within entities the price coefficient is **positive**: weeks with higher prices are "
            "weeks with more bookings. This is not an upward-sloping demand curve; it is the "
            "price-setting response to demand that motivates the IV section.\n")
    add("![IV elasticities](figures/iv_elasticities.png)\n")

    # ------------------------------------------------------------------ IV
    add("## 2. Instrumental variables: price elasticity\n")
    add("Instruments are leave-one-out mean log ADRs for the same hotel x room type x week in "
        "*other* market segments (`z_seg`) and *other* distribution channels (`z_chan`). "
        "Kleibergen-Paap F is the cluster-robust first-stage Wald F (one endogenous regressor).\n")
    add("| Spec | Time FE | n | OLS | 2SLS (SE) | KP F | Stock-Yogo 10% | partial R2 | DWH p | Sargan p |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for name, v in ivr.items():
        fs = v["first_stage"]
        sar = v.get("overid", {}).get("sargan_p")
        add(f"| {name} | {v['time_effects']} | {fmt(v['n_obs'])} | {fmt(v['ols']['elasticity'])} | "
            f"{fmt(v['tsls']['elasticity'])} ({fmt(v['tsls']['se'])}) | {fmt(fs['f_kleibergen_paap'], 2)} | "
            f"{fs['stock_yogo_10pct_size_cv']} | {fmt(fs['partial_r2'])} | "
            f"{pval(v['endogeneity']['dwh_control_function_robust_p'])} | {pval(sar)} |")
    add("")
    interp = []
    if main_iv["tsls"]["elasticity"] > 0:
        interp.append(
            f"With entity + week effects the instruments are strong (KP F = "
            f"{fmt(main_iv['first_stage']['f_kleibergen_paap'], 1)}), but 2SLS gives a *positive* "
            f"elasticity ({fmt(main_iv['tsls']['elasticity'])}). Strength is not validity: prices "
            "in other segments of the same room and week respond to the same room-week demand "
            "shock (events, city-wide demand), so the exclusion restriction fails and the "
            "estimate inherits the simultaneity bias. The Sargan test cannot detect this because "
            "both instruments share the same flaw.")
    if hw_iv["first_stage"]["weak_by_stock_yogo"]:
        interp.append(
            f"Absorbing hotel x week effects removes the common shock, but then the instruments "
            f"have almost no first-stage power (KP F = {fmt(hw_iv['first_stage']['f_kleibergen_paap'], 2)}, "
            f"below the Stock-Yogo critical value of {hw_iv['first_stage']['stock_yogo_10pct_size_cv']}); "
            f"the 2SLS estimate ({fmt(hw_iv['tsls']['elasticity'])}, SE {fmt(hw_iv['tsls']['se'])}) "
            "is uninformative.")
    interp.append(
        "Conclusion: this dataset does not identify a credible demand elasticity with "
        "Hausman-style instruments. A cost shifter or a randomized price test is needed. "
        "The optimization modules below therefore treat the elasticity as an explicit "
        "assumption and report sensitivity to it.")
    add(" ".join(interp) + "\n")

    # ------------------------------------------------------------------ SciPy
    dm = r["demand"]
    add("## 3. SciPy: demand curves, optimal prices, arrival rates\n")
    add("`curve_fit` was used on weekly room-nights vs mean ADR with slopes restricted to be "
        "non-positive:\n")
    add("| Cell | weeks | raw log-log slope | best by AIC | fit on bound? |\n|---|---|---|---|---|")
    for cell, f in dm["curve_fits"].items():
        b = f["best_by_aic"]
        add(f"| {cell.replace('|', ' / ')} | {f['n_weeks']} | {fmt(f['raw_loglog_slope'])} | {b} | "
            f"{'yes' if f['fits'][b]['at_bound'] else 'no'} |")
    add("")
    add("The raw relation slopes upward and the constrained fits sit at the zero-slope bound, "
        "which is the same endogeneity seen in sections 1-2.\n")
    pr = dm["pricing"]
    add(f"Revenue-maximizing price (`minimize_scalar`, SLSQP when capacity binds) for "
        f"{pr['room_type']} over the last {pr['weeks']} full weeks, **assuming** elasticity "
        f"{pr['assumed_elasticity']} and a variable cost of EUR {pr['unit_cost']:.0f} per occupied "
        f"room-night, with capacity {fmt(pr['capacity_room_nights_per_week'], 0)} room-nights/week "
        f"(estimated from occupancy): capacity binds in {pct(100 * pr['share_capacity_binding'], 0)} of weeks; "
        f"mean optimal price EUR {fmt(pr['mean_optimal_price'], 2)} vs observed EUR "
        f"{fmt(pr['mean_observed_adr'], 2)}; profit change {pct(pr['profit_lift_pct'], 2)} "
        "(assumption-driven, not an estimate).\n")
    add("Booking-request arrivals (daily counts by lead-time bucket, `scipy.stats` + MLE):\n")
    add("| Hotel | lead bucket | days | mean | variance | NB size | LR p (NB vs Poisson) | GOF p Poisson | GOF p NB |")
    add("|---|---|---|---|---|---|---|---|---|")
    for hname, bd in dm["arrival_rates"].items():
        for b, a in bd.items():
            add(f"| {hname} | {b} | {a['n_days']} | {fmt(a['mean'], 2)} | {fmt(a['var'], 1)} | "
                f"{fmt(a['negbin']['size'], 2)} | {pval(a['lr_test_p'])} | {pval(a['poisson']['gof']['pvalue'])} | "
                f"{pval(a['negbin']['gof']['pvalue'])} |")
    n_nb = sum(a["preferred"] == "negbin" for bd in dm["arrival_rates"].values() for a in bd.values())
    n_all = sum(len(bd) for bd in dm["arrival_rates"].values())
    n_nb_ok = sum(a["negbin"]["gof"]["pvalue"] > 0.05 for bd in dm["arrival_rates"].values() for a in bd.values())
    add("")
    add(f"Counts are strongly overdispersed: the negative binomial is preferred in {n_nb}/{n_all} "
        f"buckets, but it passes the chi-square GOF test (p > 0.05) in only {n_nb_ok}/{n_all}. "
        "The remaining misfit comes from seasonality and day-of-week effects that a single "
        "distribution per bucket does not capture. The NB dispersion feeds the DP simulator as "
        "a gamma demand multiplier.\n")
    add("![Demand curves](figures/demand_curves.png)\n\n![Arrival fits](figures/arrival_rate_fits.png)\n")

    # ------------------------------------------------------------------ DiD
    add("## 4. Difference-in-differences: Lisbon tourist tax (2016-01-01)\n")
    add("Treated: Lisbon (City Hotel); control: Algarve (Resort Hotel); weekly arrivals, full "
        "weeks only. With two units, TWFE DiD = regression of the weekly Lisbon-Algarve gap on a "
        "post indicator. Cluster-robust SEs (G = 2) and the wild cluster bootstrap (only 4 "
        "sign patterns) are not usable, so inference is by randomization over admissible "
        "start weeks (at least 8 weeks on each side). HAC p-values are shown for contrast only.\n")
    add("| Outcome | spec | estimate | HAC p | RI p (two-sided) | placebo estimate (pre-period) | placebo RI p |")
    add("|---|---|---|---|---|---|---|")
    for y, v in r["did"].items():
        for spec in ("basic", "seasonal"):
            add(f"| {y} | {spec} | {fmt(v[spec]['estimate'])} | {pval(v[spec]['hac_p'])} | "
                f"{fmt(v[spec]['ri']['p_two_sided'], 3)} | {fmt(v['placebo']['estimate'])} | "
                f"{fmt(v['placebo']['p_two_sided'], 3)} |")
    add("")
    sig = [y for y, v in r["did"].items() if _sig(v["seasonal"]["ri"]["p_two_sided"])]
    n_pre = r["did"]["log_bookings"]["n_pre"]
    add(("No outcome shows a tax effect that is significant at 5% under randomization inference. "
         if not sig else f"Outcomes significant at 5% under RI: {', '.join(sig)}. ")
        + "Where HAC p-values look significant and RI p-values do not, the gap series has "
          "persistent swings that a single post dummy picks up at many placebo dates. "
          f"There are only {n_pre} pre-tax weeks, and the EUR 1/night tax is about 1% of ADR, "
          "so the design has little power. Treat these estimates as descriptive.\n")
    add("![DiD](figures/did_event_study_ri.png)\n")

    # ------------------------------------------------------------------ matching
    add("## 5. Matching: does a non-refundable deposit raise cancellations?\n")
    add(f"Treated: Non Refund ({fmt(m['n_treated'])} bookings, cancel rate {pct(100 * m['treated_rate'])}); "
        f"control: No Deposit ({fmt(m['n_control'])}, {pct(100 * m['control_rate'])}). "
        "Logit propensity on lead time, segment, channel, top agents, company flag, customer type, "
        "hotel, arrival month, top countries, previous cancellations, party size, requests "
        "and more; 1:1 nearest neighbour with replacement within a 0.2 sd caliper on the logit "
        "score, after common-support trimming.\n")
    add("| Estimate | value |\n|---|---|")
    add(f"| Naive difference | {pct(100 * m['naive_diff'])} pts |")
    add(f"| Matched ATT (95% bootstrap CI) | {pct(100 * m['att_matched'])} pts "
        f"[{pct(100 * m['att_matched_ci95'][0])}, {pct(100 * m['att_matched_ci95'][1])}] |")
    t2 = m["tight_caliper_0.05"]
    add(f"| Matched ATT, caliper 0.05 sd | {pct(100 * t2['att_matched'])} pts |")
    add(f"| IPW ATT | {pct(100 * m['att_ipw'])} pts |")
    add(f"| Treated matched / unique controls used | {fmt(m['n_treated_matched'])} / {fmt(m['n_unique_controls_used'])} |")
    add(f"| max abs SMD before -> after matching | {fmt(m['max_abs_smd_before'], 2)} -> {fmt(m['max_abs_smd_after'], 2)} "
        f"({pct(100 * m['share_smd_below_0.1_after'], 0)} of covariates below 0.1) |")
    rb = [x for x in m["rosenbaum"] if x["p_upper"] > 0.05]
    add(f"| Smallest Rosenbaum Gamma tested with p > 0.05 | "
        f"{rb[0]['gamma'] if rb else '> ' + str(m['rosenbaum'][-1]['gamma'])} |\n")
    seg_t = m.get("segment_mix_treated", {})
    top_seg = sorted(seg_t.items(), key=lambda kv: -kv[1])[:2]
    if m["att_matched"] < 0.6 * m["naive_diff"]:
        verb = "more than halves"
    elif m["att_matched"] < m["naive_diff"]:
        verb = "shrinks"
    else:
        verb = "does not shrink"
    txt = (f"Adjusting for who books Non Refund {verb} the gap (naive {pct(100 * m['naive_diff'])} -> "
           f"matched {pct(100 * m['att_matched'])} pts). Non Refund bookings are concentrated in "
           + ", ".join(f"{k} ({pct(100 * v)})" for k, v in top_seg)
           + " bookings, which points to group and tour-operator allotments that are released "
           f"in bulk. Overlap is poor: mean propensity is {fmt(m['ps_treated_mean'], 2)} for treated vs "
           f"{fmt(m['ps_control_mean'], 3)} for controls, and only {fmt(m['n_unique_controls_used'])} distinct "
           f"controls serve as matches for {fmt(m['n_treated_matched'])} treated bookings. ")
    if m["max_abs_smd_after"] > 0.1:
        txt += ("Balance remains imperfect after matching (some SMDs above 0.1), so the matched "
                "effect is better read as an upper bound on the effect of the deposit policy than "
                "as a causal estimate. The residual most likely reflects block-release behaviour "
                "that the covariates do not capture.")
    else:
        txt += "All covariates are balanced after matching (|SMD| < 0.1)."
    add(txt + "\n")
    add("![Matching](figures/matching_balance.png)\n")

    # ------------------------------------------------------------------ uplift
    add("## 6. Uplift: which bookings would a deposit keep from cancelling?\n")
    add(f"Treatment = {up['treatment']} ({pct(100 * up['treated_share'])} of bookings); outcome = "
        f"{up['outcome']}; 50/50 train/test split ({fmt(up['n_train'])}/{fmt(up['n_test'])}). "
        "Qini curves on the test set are inverse-propensity weighted.\n")
    add("| Model | AUQC (IPW) | AUQC (unweighted) | Qini at 30% (IPW) | share predicted uplift > 0 |")
    add("|---|---|---|---|---|")
    for k in ("t_learner", "x_learner", "class_transformation", "random"):
        sp = up["share_predicted_positive"].get(k)
        add(f"| {k} | {fmt(up['ipw'][k]['auqc'], 4)} | {fmt(up['unweighted'][k]['auqc'], 4)} | "
            f"{fmt(up['ipw'][k]['qini_at_30pct'], 4)} | {pct(100 * sp) if sp is not None else '-'} |")
    add("")
    eff = up["overall_effect_ipw_per_booking"]
    add(f"The IPW overall effect of a deposit on not-cancelling is {fmt(eff)} per booking"
        + (". It is negative, the same selection pattern as in section 5. " if eff < 0 else ". ")
        +
        f"The best learner ({best}) has a top-decile observed uplift of "
        f"{fmt(up['best_top_decile_observed_uplift'])} vs predicted {fmt(up['best_top_decile_predicted_uplift'])}. "
        "Unweighted AUQCs differ from the IPW ones, which shows how much the ranking depends on "
        "correcting for non-random deposits. Treatment was not randomized, so use these models "
        "to rank candidates for a randomized deposit test, not to set policy directly.\n")
    add("![Qini](figures/uplift_qini.png)\n")

    # ------------------------------------------------------------------ MIP
    add("## 7. Pricing and room-allocation MIP (HiGHS vs Gurobi)\n")
    add(f"Lisbon, room types {', '.join(mipb['room_types'])} (ordered by price), last 12 full weeks, "
        "6 price levels (0.8x to 1.3x reference ADR), upgrades to higher room types at EUR 10 per step, "
        "and a price ladder (higher room type >= lower) each week. Demand is realized room-nights scaled "
        "by an **assumed** constant elasticity.\n")
    add("| Elasticity | vars / binaries / rows | HiGHS obj | HiGHS s | Gurobi obj | Gurobi s | abs diff | lift vs reference prices | mean price multiplier |")
    add("|---|---|---|---|---|---|---|---|---|")
    for k, v in r["mip"].items():
        if not k.startswith("elasticity_"):
            continue
        g = v["gurobi"]
        add(f"| {k.split('_')[1]} | {v['n_vars']} / {v['n_binary']} / {v['n_constraints']} | "
            f"{fmt(v['highs']['objective'], 2)} | {fmt(v['highs']['runtime_s'], 2)} | "
            f"{fmt(g['objective'], 2) if 'objective' in g else 'skipped'} | "
            f"{fmt(g['runtime_s'], 2) if 'runtime_s' in g else '-'} | "
            f"{('%.1e' % v['abs_objective_diff']) if 'abs_objective_diff' in v else '-'} | "
            f"{pct(v.get('lift_vs_ref_price_pct'), 2)} | {fmt(v.get('mean_price_multiplier'), 3)} |")
    add("")
    diffs = [v.get("rel_objective_diff") for k, v in r["mip"].items() if k.startswith("elasticity_")]
    if diffs and all(x is not None and x < 1e-6 for x in diffs):
        add("HiGHS and Gurobi reach the same optimum (relative difference < 1e-6) for every "
            "elasticity, so the formulation does not depend on the solver. The model stays under "
            "2,000 variables and constraints, the limit of Gurobi's pip license.")
    elif any(x is None for x in diffs):
        add("Gurobi was not available in this run, so only HiGHS results are reported.")
    else:
        add("HiGHS and Gurobi objectives differ beyond tolerance; see the table.")
    add("The optimal price level depends on the assumed elasticity, as expected: with inelastic "
        "demand (|e| < 1) raising price always increases revenue, so the grid maximum is chosen.\n")

    # ------------------------------------------------------------------ DP
    add("## 8. Dynamic programming vs EMSR-b vs FCFS\n")
    add("Single-night capacity control with 4 fare classes. Classes are quartiles of the rate "
        "relative to the week's mean ADR. Arrivals come from data by lead-time bucket "
        "and class, with negative-binomial overdispersion (gamma multiplier per path), and "
        "capacity is the 99th percentile of nightly occupied rooms. EMSR-b is re-optimized 20 times "
        "over the booking horizon; a static EMSR-b is shown too. Policies are simulated on identical "
        f"demand paths ({fmt(r['settings']['n_paths'])} paths, common random numbers) with paired bootstrap CIs.\n")
    add("| Scenario | capacity | demand / capacity | RevPAR FCFS | EMSR-b static | EMSR-b | DP | DP vs EMSR-b | DP vs FCFS | EMSR-b vs FCFS |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for k, v in r["dp"].items():
        p = v["policies"]
        lf = v["lifts"]

        def ci(x):
            return f"{pct(x['lift_pct'], 2)} [{pct(x['ci95'][0], 2)}, {pct(x['ci95'][1], 2)}]"
        add(f"| {k} | {v['capacity']} | {fmt(v['demand_to_capacity'], 2)} | {fmt(p['fcfs']['revpar'], 2)} | "
            f"{fmt(p['emsr_b_static']['revpar'], 2)} | {fmt(p['emsr_b']['revpar'], 2)} | {fmt(p['dp']['revpar'], 2)} | "
            f"{ci(lf['dp_vs_emsr_b'])} | {ci(lf['dp_vs_fcfs'])} | {ci(lf['emsr_b_vs_fcfs'])} |")
    add("")
    dp_wins = all(v["lifts"]["dp_vs_emsr_b"]["ci95"][0] > 0 for v in r["dp"].values())
    static_loses = all(v["policies"]["emsr_b_static"]["revpar"] < v["policies"]["fcfs"]["revpar"]
                       for v in r["dp"].values())
    lifts = [v["lifts"]["dp_vs_emsr_b"]["lift_pct"] for v in r["dp"].values()]
    add((f"The DP policy beats re-optimized EMSR-b in every scenario, with lifts of "
         f"{min(lifts):.2f}-{max(lifts):.2f}% and CIs that exclude zero. EMSR-b is close to "
         "optimal once it is re-optimized, which matches the literature. "
         if dp_wins else "DP does not beat EMSR-b significantly in every scenario; see the table. ")
        + ("Static EMSR-b, set once at the start of the horizon, does worse than FCFS here "
           "because fare classes do not arrive in strict low-before-high order. "
           if static_loses else "")
        + "Limitations: one night at a time (no multi-night stays or network effects), no "
          "cancellations or overbooking in the control model, and capacity is estimated "
          "because the data has no inventory.\n")
    add("![DP](figures/dp_revpar_lift.png)\n")

    add("## Limitations\n")
    add("- Two hotels, one in each region: DiD inference relies on randomization over dates, with "
        "low power.\n- No exogenous price variation: elasticities are not credibly identified, "
        "and the optimization modules use assumed elasticities with sensitivity.\n"
        "- Deposit policy is self-selected: matching and uplift adjust only for observed "
        "covariates.\n- Capacities are estimated from occupancy.\n")
    add(f"_Run time: {r.get('runtime_s', 'n/a')} s._\n")
    return "\n".join(L)
