"""Phase 3: token cost and efficiency analysis.

Uses the measured token counts from Phase 1 and the Phase 1 quality gate routing
to project 30 days of spend. Writes CSV and JSON files into cost/outputs/:
  daily_cost_30d.csv               simulated daily volume and spend under the 75/25 canary split
  cost_projection_by_model.csv     30 day spend and token totals per model
  cost_projection_by_feature.csv   30 day spend per clinical feature and model
  cost_per_request_by_prompt.csv   cost per request, gpt-4o-mini vs gpt-4o, for each prompt configuration
  routing_savings_analysis.csv     all gpt-4o vs canary split vs quality gated routing vs all gpt-4o-mini (what-if)
  hitl_vs_cloud_cost.csv           token cost compared with clinician review cost
  budget_state.json                budget utilisation and month end forecast (read by the dashboard)

Run from the repository root:  python cost/cost_analysis.py [--as-of-day 18]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

WEEKDAY_FACTOR = [1.00, 1.02, 1.03, 1.02, 0.98, 0.80, 0.70]  # Monday to Sunday
DAILY_GROWTH = 0.002  # 0.2 percent more traffic each day


def cost_of(model: str, in_tok: float, out_tok: float) -> float:
    """Dollar cost of one request: tokens / 1,000,000 times the per 1M price, input plus output."""
    p = config.PRICING[model]
    return in_tok / 1e6 * p["input"] + out_tok / 1e6 * p["output"]


def load_token_profile() -> pd.DataFrame:
    """Load mean tokens and cost per request for every model and feature from Phase 1.

    How it works: groups full_evaluation_results.csv by model and feature and
    takes the mean input and output tokens, then prices them with cost_of. Exits
    with a clear message if Phase 1 has not been run.
    """
    if not config.FULL_RESULTS_CSV.exists():
        sys.exit("Run evaluation/run_evaluation.py first: full_evaluation_results.csv not found")
    df = pd.read_csv(config.FULL_RESULTS_CSV)
    prof = df.groupby(["model", "feature"]).agg(
        mean_in=("input_tokens", "mean"), mean_out=("output_tokens", "mean")).reset_index()
    prof["cost_per_request"] = [cost_of(r.model, r.mean_in, r.mean_out) for r in prof.itertuples()]
    return prof


def simulate_daily_volume(days: int = config.PROJECTION_DAYS) -> pd.DataFrame:
    """Simulate request volume for each of the next `days` days.

    How it works: volume = base daily requests * weekday factor (weekends are
    quieter) * (1 + 0.2 percent growth per day) * a random factor Normal(1, 0.04),
    rounded to whole requests. The start date is the first day of the current
    simulated month and the seed is fixed for reproducibility.
    """
    rng = np.random.default_rng(config.SEED)
    dates = pd.date_range("2026-12-01", periods=days)
    vol = [int(round(config.DAILY_REQUESTS_BASE * WEEKDAY_FACTOR[d.weekday()]
                     * (1 + DAILY_GROWTH) ** i * rng.normal(1, 0.04))) for i, d in enumerate(dates)]
    return pd.DataFrame({"day": range(1, days + 1), "date": dates.date, "requests": vol})


def project_scenario(volume: pd.DataFrame, prof: pd.DataFrame, assign) -> pd.DataFrame:
    """Price a routing scenario for every day, model and feature.

    `assign(feature)` returns {model: share of that feature's requests}. How it
    works: requests for (day, feature, model) = daily requests * feature mix *
    share; cost = requests * measured cost per request for that model and
    feature. Returns one row per day, feature and model.
    """
    lookup = prof.set_index(["model", "feature"])
    rows = []
    for v in volume.itertuples():
        for feature in config.FEATURES:
            for model, share in assign(feature).items():
                if share == 0:
                    continue
                n = v.requests * config.FEATURE_MIX[feature] * share
                r = lookup.loc[(model, feature)]
                rows.append({"day": v.day, "date": v.date, "feature": feature, "model": model, "requests": n,
                             "input_tokens": n * r.mean_in, "output_tokens": n * r.mean_out,
                             "cost_usd": n * r.cost_per_request})
    return pd.DataFrame(rows)


def prompt_config_costs(prof: pd.DataFrame) -> pd.DataFrame:
    """Compare cost per request for each model across the three prompt configurations.

    How it works: for each model, takes the measured mean input tokens of the
    standard configuration, swaps the standard system prompt's token estimate for
    the configuration's own system prompt estimate, and scales the measured mean
    output tokens by the configuration's output_factor (concise 0.55, standard
    1.0, detailed 1.7, a planning assumption). Cost = tokens times price. Also
    reports the gpt-4o to gpt-4o-mini cost ratio per configuration.
    """
    std_sys = config.estimate_tokens(config.PROMPT_CONFIGS["standard"]["system"])
    rows = []
    for model in config.MODELS:
        sub = prof[prof.model == model]
        base_in, base_out = sub["mean_in"].mean(), sub["mean_out"].mean()
        for name, spec in config.PROMPT_CONFIGS.items():
            in_tok = base_in - std_sys + config.estimate_tokens(spec["system"])
            out_tok = base_out * spec["output_factor"]
            rows.append({"model": model, "prompt_config": name, "input_tokens": round(in_tok, 1),
                         "output_tokens": round(out_tok, 1),
                         "cost_per_request_usd": round(cost_of(model, in_tok, out_tok), 6),
                         "cost_per_1000_requests_usd": round(cost_of(model, in_tok, out_tok) * 1000, 3)})
    out = pd.DataFrame(rows)
    mini = out[out.model == "gpt-4o-mini"].set_index("prompt_config")["cost_per_request_usd"]
    out["cost_ratio_vs_mini"] = [round(r.cost_per_request_usd / mini[r.prompt_config], 1) for r in out.itertuples()]
    return out


def main(as_of_day: int) -> None:
    """Run the Phase 3 analysis and write all output files.

    Builds four routing scenarios: A all gpt-4o, B the 75/25 canary split,
    C quality gated routing from Phase 1 (the cheapest model that clears each
    feature's predefined gate), and D all gpt-4o-mini, the ceiling on savings if a
    later, larger revalidation shows gpt-4o-mini is safe for every feature. D is a
    what-if for planning, not a routing the current gates allow. computes savings, the human review
    comparison and the budget state, and prints a short summary.
    """
    config.COST_OUT.mkdir(parents=True, exist_ok=True)
    prof = load_token_profile()
    volume = simulate_daily_volume()
    routing = json.loads(config.ROUTING_JSON.read_text())["features"]

    scen_a = project_scenario(volume, prof, lambda f: {"gpt-4o": 1.0})
    scen_b = project_scenario(volume, prof, lambda f: config.CANARY_SPLIT)
    scen_c = project_scenario(volume, prof, lambda f: {routing[f]["model"]: 1.0})
    scen_d = project_scenario(volume, prof, lambda f: {"gpt-4o-mini": 1.0})

    # Daily series under the current canary split
    daily = scen_b.pivot_table(index=["day", "date"], columns="model", values=["requests", "cost_usd"],
                               aggfunc="sum").fillna(0)
    daily.columns = [f"{a}_{b}".replace("gpt-", "").replace("-", "_") for a, b in daily.columns]
    daily = daily.reset_index()
    daily["requests"] = volume["requests"].values
    daily["total_cost_usd"] = daily.filter(like="cost_usd_").sum(axis=1)
    daily["cumulative_cost_usd"] = daily["total_cost_usd"].cumsum()
    daily.round(4).to_csv(config.COST_OUT / "daily_cost_30d.csv", index=False)

    # 30 day projection by model and by feature (current canary split)
    by_model = scen_b.groupby("model").agg(requests=("requests", "sum"), input_tokens=("input_tokens", "sum"),
                                           output_tokens=("output_tokens", "sum"), cost_usd=("cost_usd", "sum")).reset_index()
    by_model["share_of_spend"] = (by_model["cost_usd"] / by_model["cost_usd"].sum()).round(4)
    by_model.round(2).to_csv(config.COST_OUT / "cost_projection_by_model.csv", index=False)
    by_feat = scen_b.groupby(["feature", "model"]).agg(requests=("requests", "sum"), cost_usd=("cost_usd", "sum")).reset_index()
    by_feat["share_of_spend"] = (by_feat["cost_usd"] / by_feat["cost_usd"].sum()).round(4)
    by_feat.round(2).to_csv(config.COST_OUT / "cost_projection_by_feature.csv", index=False)

    # Cost per request across prompt configurations
    prompt_df = prompt_config_costs(prof)
    prompt_df.to_csv(config.COST_OUT / "cost_per_request_by_prompt.csv", index=False)

    # Structural savings: quality gated routing
    total = {"A_all_gpt-4o": scen_a["cost_usd"].sum(), "B_canary_75_25": scen_b["cost_usd"].sum(),
             "C_quality_gated_routing": scen_c["cost_usd"].sum(),
             "D_all_gpt-4o-mini_if_revalidated": scen_d["cost_usd"].sum()}
    sav = pd.DataFrame([{"scenario": k, "projected_30d_cost_usd": round(v, 2),
                         "saving_vs_all_gpt4o_usd": round(total["A_all_gpt-4o"] - v, 2),
                         "saving_vs_all_gpt4o_pct": round((total["A_all_gpt-4o"] - v) / total["A_all_gpt-4o"] * 100, 1),
                         "saving_vs_canary_usd": round(total["B_canary_75_25"] - v, 2),
                         "saving_vs_canary_pct": round((total["B_canary_75_25"] - v) / total["B_canary_75_25"] * 100, 1)}
                        for k, v in total.items()])
    sav.to_csv(config.COST_OUT / "routing_savings_analysis.csv", index=False)
    feat_sav = []
    for f in config.FEATURES:
        a = scen_a[scen_a.feature == f]["cost_usd"].sum()
        b = scen_b[scen_b.feature == f]["cost_usd"].sum()
        c = scen_c[scen_c.feature == f]["cost_usd"].sum()
        feat_sav.append({"feature": f, "routed_model": routing[f]["model"], "routing_status": routing[f]["status"],
                         "cost_all_gpt4o": round(a, 2), "cost_canary": round(b, 2), "cost_gated": round(c, 2),
                         "saving_vs_all_gpt4o": round(a - c, 2), "saving_vs_canary": round(b - c, 2)})
    pd.DataFrame(feat_sav).to_csv(config.COST_OUT / "routing_savings_by_feature.csv", index=False)

    # Human in the loop review overhead vs cloud token cost
    reqs = float(volume["requests"].sum())
    reviews = reqs * config.HITL_SAMPLE_RATE
    review_cost = reviews * config.HITL_MINUTES_PER_REVIEW / 60 * config.HITL_HOURLY_COST_USD
    hitl = pd.DataFrame([{"requests_30d": int(reqs), "clinician_review_sample_rate": config.HITL_SAMPLE_RATE,
                          "reviews_30d": int(reviews), "minutes_per_review": config.HITL_MINUTES_PER_REVIEW,
                          "clinician_hourly_cost_usd": config.HITL_HOURLY_COST_USD,
                          "clinician_review_cost_30d_usd": round(review_cost, 2),
                          "cloud_token_cost_30d_usd": round(total["B_canary_75_25"], 2),
                          "token_cost_as_pct_of_review_cost": round(total["B_canary_75_25"] / review_cost * 100, 1)}])
    hitl.to_csv(config.COST_OUT / "hitl_vs_cloud_cost.csv", index=False)

    # Budget state as of a given day of the month (daily and monthly caps)
    day = daily[daily["day"] == as_of_day].iloc[0]
    mtd = float(daily[daily["day"] <= as_of_day]["total_cost_usd"].sum())
    forecast = mtd / as_of_day * config.PROJECTION_DAYS
    daily_rate = mtd / as_of_day
    days_to_cap = (config.MONTHLY_BUDGET_CAP_USD - mtd) / daily_rate if daily_rate else None
    level = "critical" if forecast >= config.MONTHLY_BUDGET_CAP_USD else ("warning" if forecast >= 0.8 * config.MONTHLY_BUDGET_CAP_USD else "ok")
    state = {"run_mode": config.RUN_MODE, "as_of_day": as_of_day, "days_in_month": config.PROJECTION_DAYS,
             "today_spend_usd": round(float(day["total_cost_usd"]), 2), "daily_cap_usd": config.DAILY_BUDGET_CAP_USD,
             "mtd_spend_usd": round(mtd, 2), "monthly_cap_usd": config.MONTHLY_BUDGET_CAP_USD,
             "forecast_month_end_usd": round(forecast, 2), "days_until_cap_at_current_rate": round(days_to_cap, 1) if days_to_cap else None,
             "alert_level": level,
             "spend_by_model_mtd": {m: round(float(daily[daily["day"] <= as_of_day][f"cost_usd_{m.replace('gpt-', '').replace('-', '_')}"].sum()), 2)
                                    for m in config.MODELS}}
    (config.COST_OUT / "budget_state.json").write_text(json.dumps(state, indent=2))

    print("30 day projection by model:\n", by_model.round(2).to_string(index=False))
    print("\nCost per request by prompt configuration:\n", prompt_df.to_string(index=False))
    print("\nRouting savings:\n", sav.to_string(index=False))
    print("\nBy feature:\n", pd.DataFrame(feat_sav).to_string(index=False))
    print("\nHuman review vs token cost:\n", hitl.T.to_string(header=False))
    print("\nBudget state:", json.dumps(state, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of-day", type=int, default=18, help="day of the 30 day month used for the budget bars")
    main(ap.parse_args().as_of_day)