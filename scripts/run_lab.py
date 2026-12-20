"""
Run the Hotel Revenue Management Lab end to end on the bookings data.

Writes reports/results.json, reports/tables/*.csv, reports/figures/*.png and
reports/REVENUE_LAB_REPORT.md (all numbers in the report come from results.json).

    python scripts/run_lab.py            # full run (~ a few minutes)
    python scripts/run_lab.py --quick    # fewer bootstrap / simulation draws
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from revlab import data, demand, did, dp, iv, matching, mip, panel, uplift  # noqa: E402
from revlab import reporting as rep  # noqa: E402
from revlab.report_md import render_report  # noqa: E402

warnings.filterwarnings("ignore")
P = rep.PALETTE


def log(msg: str) -> None:
    print(f"[run_lab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- sections


def section_data(df, pnl):
    return {
        "n_bookings": int(len(df)),
        "arrival_start": str(df["arrival_date"].min().date()),
        "arrival_end": str(df["arrival_date"].max().date()),
        "n_arrival_weeks": int(df["week_start"].nunique()),
        "cancel_rate_by_deposit": df.groupby("deposit_type")["is_canceled"].mean().round(4).to_dict(),
        "bookings_by_deposit": df["deposit_type"].value_counts().to_dict(),
        "panel_rows": int(len(pnl)),
        "panel_entities": int(pnl["entity"].nunique()),
        "panel_weeks": int(pnl["week"].nunique()),
        "panel_min_weeks_per_entity": 30,
    }


def section_panel(pnl):
    res = panel.fit_panel_models(pnl)
    tbl = panel.coefficient_table(res)
    rep.save_table(tbl, "panel_coefficients")
    return res


def section_iv(pnl):
    pnl = pnl.copy()
    pnl["hotel_week"] = pnl["hotel"] + "|" + pnl["week"].astype(str)
    specs = {
        "week_fe_z_seg": dict(instruments=["z_seg"], time="week"),
        "week_fe_z_chan": dict(instruments=["z_chan"], time="week"),
        "week_fe_both": dict(instruments=["z_seg", "z_chan"], time="week"),
        "hotel_week_fe_both": dict(instruments=["z_seg", "z_chan"], time="hotel_week"),
    }
    out, rows = {}, []
    for name, kw in specs.items():
        r = iv.iv_elasticity(pnl, **kw)
        r["time_effects"] = kw["time"]
        out[name] = r
        rows.append({
            "spec": name, "time_fe": kw["time"], "instruments": "+".join(kw["instruments"]),
            "n": r["n_obs"], "ols": r["ols"]["elasticity"], "ols_se": r["ols"]["se"],
            "tsls": r["tsls"]["elasticity"], "tsls_se": r["tsls"]["se"],
            "first_stage_F_conv": r["first_stage"]["f_conventional"],
            "first_stage_F_KP": r["first_stage"]["f_kleibergen_paap"],
            "stock_yogo_cv": r["first_stage"]["stock_yogo_10pct_size_cv"],
            "partial_r2": r["first_stage"]["partial_r2"],
            "dwh_p": r["endogeneity"]["dwh_control_function_robust_p"],
            "sargan_p": r.get("overid", {}).get("sargan_p"),
        })
    tbl = pd.DataFrame(rows)
    rep.save_table(tbl, "iv_results")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(tbl))
    ax.errorbar(tbl["ols"], y + 0.12, xerr=1.96 * tbl["ols_se"], fmt="o", color=P["grey"], label="OLS (FE)")
    ax.errorbar(tbl["tsls"], y - 0.12, xerr=1.96 * tbl["tsls_se"], fmt="s", color=P["lisbon"], label="2SLS")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, tbl["spec"])
    ax.set_xlabel("price elasticity of room-nights (95% CI)")
    ax.set_xlim(-6, 6)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("OLS vs 2SLS elasticity by specification")
    rep.save_fig(fig, "iv_elasticities")
    return out


def section_demand(df, pricing_elasticity, unit_cost):
    s = data.priced_stays(df)
    g = (s.groupby(["hotel", "reserved_room_type", "week_start"])
         .agg(q=("nights", "sum"), p=("adr", "mean")).reset_index())
    curves, rows = {}, []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for k, (h, rt) in enumerate([("City Hotel", "A"), ("City Hotel", "D"), ("Resort Hotel", "A")]):
        x = g[(g["hotel"] == h) & (g["reserved_room_type"] == rt)]
        f = demand.fit_demand_curves(x["p"], x["q"])
        raw_slope = float(np.polyfit(np.log(x["p"]), np.log(x["q"]), 1)[0])
        key = f"{h}|{rt}"
        curves[key] = {**f, "raw_loglog_slope": raw_slope, "n_weeks": int(len(x))}
        for name, fit in f["fits"].items():
            if "params" in fit:
                rows.append({"cell": key, "model": name, "params": str(np.round(fit["params"], 4).tolist()),
                             "rmse": fit["rmse"], "aic": fit["aic"], "at_bound": fit["at_bound"]})
        ax = axes[k]
        ax.scatter(x["p"], x["q"], s=10, color=P["grey"], alpha=0.7)
        grid = np.linspace(x["p"].min(), x["p"].max(), 100)
        for name, col in [("constant_elasticity", P["lisbon"]), ("logit", P["algarve"])]:
            fit = f["fits"].get(name, {})
            if "params" in fit:
                ax.plot(grid, demand.MODELS[name](grid, *fit["params"]), color=col, label=name)
        ax.set_title(f"{key}  (raw log-log slope {raw_slope:+.2f})", fontsize=9)
        ax.set_xlabel("mean weekly ADR")
        ax.set_ylabel("room-nights booked")
    axes[0].legend(frameon=False, fontsize=8)
    rep.save_fig(fig, "demand_curves")
    rep.save_table(pd.DataFrame(rows), "demand_curve_fits")

    # arrival-rate distributions
    arr_rows, arrivals = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for h in ["City Hotel", "Resort Hotel"]:
        counts = demand.daily_request_counts(df, h)
        arrivals[h] = {}
        for b, x in counts.items():
            r = demand.fit_arrival_distribution(x.to_numpy())
            arrivals[h][b] = r
            arr_rows.append({"hotel": h, "lead_bucket": b, "n_days": r["n_days"], "mean": r["mean"],
                             "var": r["var"], "nb_size": r["negbin"]["size"],
                             "aic_poisson": r["poisson"]["aic"], "aic_negbin": r["negbin"]["aic"],
                             "lr_p": r["lr_test_p"], "gof_p_poisson": r["poisson"]["gof"]["pvalue"],
                             "gof_p_negbin": r["negbin"]["gof"]["pvalue"], "preferred": r["preferred"]})
    rep.save_table(pd.DataFrame(arr_rows), "arrival_rate_fits")
    city = demand.daily_request_counts(df, "City Hotel")
    for ax, b in zip(axes, ["0-7", "8-30", "31-90"]):
        x = city[b].to_numpy()
        r = arrivals["City Hotel"][b]
        ks = np.arange(0, int(np.quantile(x, 0.995)) + 1)
        ax.hist(x, bins=np.arange(-0.5, ks[-1] + 1.5), density=True, color=P["grey"], alpha=0.6)
        ax.plot(ks, stats.poisson.pmf(ks, r["poisson"]["lambda"]), color=P["algarve"], label="Poisson")
        nb = r["negbin"]
        ax.plot(ks, stats.nbinom.pmf(ks, nb["size"], nb["size"] / (nb["size"] + nb["mu"])),
                color=P["lisbon"], label="Neg. binomial")
        ax.set_title(f"City Hotel, lead {b} days", fontsize=9)
        ax.set_xlabel("booking requests per day")
    axes[0].legend(frameon=False, fontsize=8)
    rep.save_fig(fig, "arrival_rate_fits")

    # revenue-maximising prices (assumed elasticity, capacity from estimated room counts)
    rooms = mip.estimate_rooms(df, "City Hotel")
    s["realized_nights"] = s["nights"] * (1 - s["is_canceled"])
    full = data.full_weeks(df)
    last = sorted(full)[-12:]
    cityA = s[(s["hotel"] == "City Hotel") & (s["reserved_room_type"] == "A") & s["week_start"].isin(last)]
    wk = cityA.groupby("week_start").agg(q=("realized_nights", "sum"), p=("adr", "mean"))
    cap = 7 * rooms["A"]
    price_rows = []
    for w, r in wk.iterrows():
        A = r["q"] / r["p"] ** pricing_elasticity
        o = demand.optimal_price(lambda p, A=A: A * p ** pricing_elasticity,
                                 (0.5 * r["p"], 2.0 * r["p"]), unit_cost=unit_cost, capacity=cap)
        price_rows.append({"week": str(w.date()), "observed_adr": r["p"], "realized_room_nights": r["q"],
                           "optimal_price": o["price"], "optimal_room_nights": o["quantity"],
                           "capacity_binding": o["capacity_binding"],
                           "profit_observed": (r["p"] - unit_cost) * min(r["q"], cap),
                           "profit_optimal": o["profit"]})
    pt = pd.DataFrame(price_rows)
    rep.save_table(pt, "optimal_prices_city_A")
    return {
        "curve_fits": curves,
        "arrival_rates": {h: {b: {k: v for k, v in r.items()} for b, r in d.items()} for h, d in arrivals.items()},
        "pricing": {
            "assumed_elasticity": pricing_elasticity, "unit_cost": unit_cost,
            "room_type": "City Hotel A", "capacity_room_nights_per_week": cap,
            "weeks": len(pt), "share_capacity_binding": float(pt["capacity_binding"].mean()),
            "mean_observed_adr": float(pt["observed_adr"].mean()),
            "mean_optimal_price": float(pt["optimal_price"].mean()),
            "profit_lift_pct": float(100 * (pt["profit_optimal"].sum() / pt["profit_observed"].sum() - 1)),
        },
        "estimated_rooms_city": rooms,
    }


def section_did(df):
    hp = data.hotel_week_panel(df)
    weeks = data.full_weeks(df)
    res = did.run_did(hp, weeks=weeks)
    rows = []
    for y, r in res.items():
        for spec in ("basic", "seasonal"):
            rows.append({"outcome": y, "spec": spec, "estimate": r[spec]["estimate"],
                         "hac_se": r[spec]["hac_se"], "hac_p": r[spec]["hac_p"],
                         "ri_p_two_sided": r[spec]["ri"]["p_two_sided"],
                         "ri_permutations": r[spec]["ri"]["n_permutations"]})
        rows.append({"outcome": y, "spec": "placebo_pre_period", "estimate": r["placebo"]["estimate"],
                     "hac_se": None, "hac_p": None, "ri_p_two_sided": r["placebo"]["p_two_sided"],
                     "ri_permutations": r["placebo"]["n_permutations"]})
    rep.save_table(pd.DataFrame(rows), "did_results")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for ax, y in zip(axes[0], ["log_bookings", "log_adr"]):
        gap = did.gap_series(hp, y, weeks=weeks)
        es = did.event_study(gap)
        x = es["bin"] * 4
        ax.errorbar(x, es["coef"], yerr=1.96 * es["se"], fmt="o-", color=P["lisbon"], ms=3, lw=1)
        ax.axvline(-0.5, color=P["bad"], ls="--", lw=1)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"Event study: Lisbon - Algarve gap in {y}", fontsize=9)
        ax.set_xlabel("weeks relative to tax start (4-week bins)")
    for ax, y in zip(axes[1], ["log_bookings", "log_adr"]):
        gap = did.gap_series(hp, y, weeks=weeks)
        ri = did.randomization_inference(gap, seasonal=True)
        ax.hist(ri["placebo_estimates"], bins=25, color=P["grey"], alpha=0.7)
        ax.axvline(ri["estimate"], color=P["bad"], lw=2, label=f"actual (RI p = {ri['p_two_sided']:.2f})")
        ax.set_title(f"Randomization inference over {ri['n_permutations']} start weeks: {y}", fontsize=9)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    rep.save_fig(fig, "did_event_study_ri")
    return res


def section_matching(df, n_boot):
    res = matching.run_matching(df, n_boot=n_boot)
    tight = matching.run_matching(df, n_boot=max(n_boot // 2, 50), caliper_sd=0.05)
    bal = res["_balance"].copy()
    bal.index.name = "covariate"
    rep.save_table(bal.reset_index(), "matching_balance")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ps = res["_ps"]
    d = df.loc[df["deposit_type"].isin(["Non Refund", "No Deposit"])]
    t = (d["deposit_type"] == "Non Refund").to_numpy()
    axes[0].hist(ps[~t], bins=50, alpha=0.6, density=True, color=P["grey"], label="No Deposit")
    axes[0].hist(ps[t], bins=50, alpha=0.6, density=True, color=P["bad"], label="Non Refund")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("propensity score")
    axes[0].set_title("Propensity overlap", fontsize=9)
    axes[0].legend(frameon=False)
    top = bal.reindex(bal["smd_before"].abs().sort_values(ascending=False).index[:20])
    yy = np.arange(len(top))
    axes[1].scatter(top["smd_before"].abs(), yy, color=P["grey"], label="before")
    axes[1].scatter(top["smd_after_matching"].abs(), yy, color=P["lisbon"], label="after matching")
    axes[1].scatter(top["smd_after_ipw"].abs(), yy, color=P["algarve"], marker="x", label="after IPW")
    axes[1].axvline(0.1, color="k", ls="--", lw=0.8)
    axes[1].set_yticks(yy, top.index, fontsize=7)
    axes[1].set_xlabel("|standardized mean difference|")
    axes[1].set_title("Covariate balance (20 most imbalanced)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    rep.save_fig(fig, "matching_balance")
    res["tight_caliper_0.05"] = {k: v for k, v in tight.items()
                                 if k in ("att_matched", "att_matched_ci95", "n_treated_matched",
                                          "max_abs_smd_after", "share_smd_below_0.1_after", "caliper_logit")}
    return res


def section_uplift(df, seed=0):
    d = df.reset_index(drop=True)
    X = matching.build_covariates(d)
    t = (d["deposit_type"] != "No Deposit").to_numpy().astype(int)
    y = (1 - d["is_canceled"]).to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    test = rng.random(len(d)) < 0.5
    res = uplift.run_uplift(X[~test], t[~test], y[~test], X[test], t[test], y[test], seed=seed, ipw=True)
    unweighted = uplift.run_uplift(X[~test], t[~test], y[~test], X[test], t[test], y[test],
                                   seed=seed, ipw=False)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    cols = {"t_learner": P["lisbon"], "x_learner": P["algarve"], "class_transformation": P["good"],
            "random": P["grey"]}
    for k, c in res["curves"].items():
        ax.plot(c["fraction"], c["qini"], color=cols[k], label=f"{k} (AUQC {res['results'][k]['auqc']:.4f})")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("fraction of bookings targeted (by predicted uplift)")
    ax.set_ylabel("incremental non-cancellations / booking (IPW)")
    ax.set_title("Qini curves: deposit requirement -> not cancelling", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    rep.save_fig(fig, "uplift_qini")
    dec = pd.concat([v.assign(model=k) for k, v in res["deciles"].items()])
    rep.save_table(dec, "uplift_deciles")
    best = max((k for k in res["results"] if k != "random"), key=lambda k: res["results"][k]["auqc"])
    top_dec = res["deciles"][best].iloc[0]
    return {
        "treatment": "deposit required (Non Refund or Refundable)", "outcome": "not cancelled",
        "n_train": int((~test).sum()), "n_test": int(test.sum()),
        "treated_share": float(t.mean()),
        "ipw": res["results"], "unweighted": unweighted["results"],
        "overall_effect_ipw_per_booking": res["overall_effect_ipw"],
        "best_model": best,
        "best_top_decile_observed_uplift": float(top_dec["observed_uplift"]),
        "best_top_decile_predicted_uplift": float(top_dec["predicted_uplift"]),
        "share_predicted_positive": {k: float(np.mean(v > 0)) for k, v in res["scores"].items() if k != "random"},
    }


def section_mip(df, elasticities):
    out, plan = {}, None
    for e in elasticities:
        inst = mip.instance_from_data(df, elasticity=e)
        r = mip.run_mip(inst)
        key = f"elasticity_{e}"
        out[key] = {k: v for k, v in r.items() if not k.startswith("_")}
        out[key]["room_types"] = inst.room_types
        out[key]["capacity_room_nights_per_week"] = inst.capacity.tolist()
        out[key]["reference_prices"] = inst.meta["p_ref"]
        if "_plan" in r:
            p = r["_plan"].assign(elasticity=e)
            plan = p if plan is None else pd.concat([plan, p])
            lv = r["_plan"]["price_level"].map(lambda i: inst.meta["multipliers"][i])
            out[key]["mean_price_multiplier"] = float(lv.mean())
    if plan is not None:
        rep.save_table(plan, "mip_price_plan")
    out["gurobi_available"] = mip.gurobi_available()
    return out


def section_dp(df, n_paths, n_boot):
    scen = {
        "city_all_year_net": dict(hotel="City Hotel", net_of_cancellations=True),
        "city_all_year_gross": dict(hotel="City Hotel", net_of_cancellations=False),
        "resort_summer_net": dict(hotel="Resort Hotel", months=[7, 8], net_of_cancellations=True),
    }
    out, rows = {}, []
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (name, kw) in enumerate(scen.items()):
        cal = dp.calibrate_from_data(df, **kw)
        lam = dp.build_lambda(cal["demand_bucket_class"])
        res = dp.compare_policies(lam, np.array(cal["fares"]), cal["capacity"], n_paths=n_paths,
                                  seed=i, dispersion_size=cal["negbin_size"], n_boot=n_boot)
        cal_out = {k: v for k, v in cal.items() if k != "demand_bucket_class"}
        cal_out["demand_bucket_class"] = np.round(cal["demand_bucket_class"], 3).tolist()
        out[name] = {"calibration": cal_out, **{k: v for k, v in res.items() if not k.startswith("_")}}
        for pol, s in res["policies"].items():
            rows.append({"scenario": name, "policy": pol, **s})
        for j, (lk, lv) in enumerate(res["lifts"].items()):
            ax.errorbar(lv["lift_pct"], i * 5 + j, xerr=[[lv["lift_pct"] - lv["ci95"][0]], [lv["ci95"][1] - lv["lift_pct"]]],
                        fmt="o", color=[P["lisbon"], P["good"], P["algarve"], P["grey"]][j],
                        label=lk if i == 0 else None)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks([i * 5 + 1.5 for i in range(len(scen))], list(scen))
    ax.set_xlabel("RevPAR lift % (paired bootstrap 95% CI)")
    ax.set_title(f"Capacity control: {n_paths:,} Monte Carlo paths, common random numbers", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    rep.save_fig(fig, "dp_revpar_lift")
    rep.save_table(pd.DataFrame(rows), "dp_policy_comparison")
    return out


# ----------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer simulation/bootstrap draws")
    ap.add_argument("--snowflake", action="store_true", help="load bookings from Snowflake")
    args = ap.parse_args(argv)
    n_paths = 2000 if args.quick else 10000
    n_boot = 200 if args.quick else 1000

    t0 = time.time()
    rep.ensure_dirs()
    df = data.load_data(prefer_snowflake=args.snowflake)
    pnl = data.build_weekly_panel(df)
    results = {"generated_by": "scripts/run_lab.py", "settings": {"n_paths": n_paths, "n_boot": n_boot}}
    log("data")
    results["data"] = section_data(df, pnl)
    log("panel")
    results["panel"] = section_panel(pnl)
    log("iv")
    results["iv"] = section_iv(pnl)
    log("demand (scipy)")
    results["demand"] = section_demand(df, pricing_elasticity=-1.5, unit_cost=20.0)
    log("did")
    results["did"] = section_did(df)
    log("matching")
    results["matching"] = section_matching(df, n_boot)
    log("uplift")
    results["uplift"] = section_uplift(df)
    log("mip")
    results["mip"] = section_mip(df, elasticities=[-0.8, -1.5, -2.5])
    log("dp")
    results["dp"] = section_dp(df, n_paths, n_boot)
    results["runtime_s"] = round(time.time() - t0, 1)
    rep.write_json(results)
    clean = rep.load_results()
    (rep.REPORTS / "REVENUE_LAB_REPORT.md").write_text(render_report(clean), encoding="utf-8")
    log(f"done in {results['runtime_s']} s -> {rep.REPORTS}")


if __name__ == "__main__":
    main()
