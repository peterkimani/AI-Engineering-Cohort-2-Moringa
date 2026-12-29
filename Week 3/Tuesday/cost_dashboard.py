# lab5_cost_dashboard.py
import pandas as pd, json, numpy as np
from datetime import datetime, timedelta
from cost_tracker import CostTracker, InferenceCost
from cost_model import calculate_cost, USD_TO_KSH

FEATURES = {
    "triage_advisor":     {"daily_requests": 8000,  "avg_prompt_toks": 300, "avg_completion_toks": 180},
    "epidemic_alerts":    {"daily_requests": 25000, "avg_prompt_toks": 250, "avg_completion_toks": 80},
    "clinical_summaries": {"daily_requests": 15000, "avg_prompt_toks": 200, "avg_completion_toks": 120},
}

tracker = CostTracker("lab5_costs.jsonl")
base = datetime(2026, 6, 1)

for day in range(7):
    for feature, cfg in FEATURES.items():
        for model, share in [("gpt-4o-mini", 0.75), ("gpt-4o", 0.25)]:
            n = int(cfg["daily_requests"] * share * 0.02)  # 2% sample
            for _ in range(n):
                p = max(50, int(np.random.normal(cfg["avg_prompt_toks"], 30)))
                c = max(20, int(np.random.normal(cfg["avg_completion_toks"], 20)))
                cost = calculate_cost(model, p, c)
                tracker.record(InferenceCost(
                    request_id=str(np.random.randint(1000, 9999)),
                    timestamp=(base + timedelta(days=day)).isoformat(),
                    model=model, feature=feature,
                    prompt_tokens=p, completion_tokens=c, total_tokens=p+c,
                    cost_usd=cost, cost_ksh=round(cost * USD_TO_KSH, 4),
                    latency_ms=round(np.random.normal(700 if "mini" in model else 1800, 120), 1),
                    success=np.random.random() > 0.01,
                ))

# Scale 2% sample to full production (SCALE = 50)
SCALE = 50
with open("lab5_costs.jsonl") as f:
    records = [json.loads(l) for l in f]
df = pd.DataFrame(records)
summary = df.groupby("model").agg(
    Requests_Audited=("request_id", "count"),
    Sample_Cost_USD =("cost_usd",   "sum"),
).assign(Projected_7d_USD=lambda x: (x.Sample_Cost_USD * SCALE).round(2))
summary["Projected_30d_USD"] = (summary["Projected_7d_USD"] * 30 / 7).round(2)
print(summary.to_string())