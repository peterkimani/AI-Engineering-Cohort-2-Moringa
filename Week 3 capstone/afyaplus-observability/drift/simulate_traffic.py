"""Simulate AfyaPlus production traffic for a baseline period and three months.

Each simulated request carries the columns the drift monitor watches:
rouge_l (answer quality against a clinical reference), latency_ms and
input_tokens, plus channel, feature and model for context.

Baseline values come from the Phase 1 evaluation outputs when they exist, so
the simulation is anchored to measured model behaviour. The monthly drift
scenario below is a planted, documented assumption used to exercise the
detector. It is not real production data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

DATA_DIR = config.DRIFT_DIR / "data"

# Planted drift scenario. Shifts are applied on top of the baseline distribution.
#   latency_mult   multiplies latency (for example a provider slowdown)
#   input_add      adds tokens to the input (longer symptom descriptions)
#   rouge_rel      relative change in ROUGE-L (-0.10 = 10 percent lower; negative means quality erosion)
#   web_share      share of traffic on the Web Portal, which writes longer inputs
SCENARIO = {
    0: {"label": "Baseline", "latency_mult": 1.00, "input_add": 0, "rouge_rel": 0.000, "web_share": 0.20},
    1: {"label": "Month 1", "latency_mult": 1.00, "input_add": 0, "rouge_rel": 0.000, "web_share": 0.20},
    2: {"label": "Month 2", "latency_mult": 1.25, "input_add": 0, "rouge_rel": -0.005, "web_share": 0.20},
    3: {"label": "Month 3", "latency_mult": 1.45, "input_add": 38, "rouge_rel": -0.100, "web_share": 0.40},
}


def baseline_stats() -> dict:
    """Read per model baseline means from the Phase 1 outputs, with fallbacks.

    How it works: loads model_comparison.csv and takes each model's mean ROUGE-L,
    latency and input tokens. If the file is missing (Phase 1 not run yet) it
    returns fixed defaults so the drift pipeline can still run.
    """
    defaults = {m: {"rouge_l": 0.75, "latency_ms": 1800.0 if m == "gpt-4o-mini" else 4000.0,
                    "input_tokens": 95.0} for m in config.MODELS}
    if not config.MODEL_COMPARISON_CSV.exists():
        return defaults
    comp = pd.read_csv(config.MODEL_COMPARISON_CSV).set_index("model")
    return {m: {"rouge_l": float(comp.loc[m, "rouge_l"]),
                "latency_ms": float(comp.loc[m, "mean_latency_ms"]),
                "input_tokens": float(comp.loc[m, "mean_input_tokens"])} for m in config.MODELS}


def simulate_month(period: int, n: int = None, seed: int = None) -> pd.DataFrame:
    """Generate n simulated requests for one period (0 = baseline, 1 to 3 = months).

    How it works, per request:
    - feature, channel and model are drawn from the configured mixes (the Web
      Portal share is overridden by the scenario to model a channel shift);
    - input_tokens = Normal(baseline mean, 18) + channel offset (USSD -12,
      Mobile App 0, Web Portal +14) + scenario input_add, floored at 15;
    - latency_ms = baseline model latency * LogNormal(0, 0.25) * latency_mult;
    - rouge_l = Normal(baseline model ROUGE-L, 12 percent of that baseline) * (1 + rouge_rel),
      clipped to [0, 1]. Using relative terms keeps the planted erosion realistic
      whether the live baseline ROUGE-L is 0.18 or 0.80;
    - output_tokens = Normal(190, 40) floored at 20.
    A fixed seed per period keeps every run reproducible.
    """
    n = n or config.DRIFT_MONTH_REQUESTS
    sc = SCENARIO[period]
    rng = np.random.default_rng((seed if seed is not None else config.SEED) * 100 + period)
    base = baseline_stats()

    web = sc["web_share"]
    rest = 1 - web
    ch_p = [config.CHANNEL_MIX["USSD"] / (1 - config.CHANNEL_MIX["Web Portal"]) * rest,
            config.CHANNEL_MIX["Mobile App"] / (1 - config.CHANNEL_MIX["Web Portal"]) * rest, web]
    channels = rng.choice(config.CHANNELS, n, p=ch_p)
    features = rng.choice(config.FEATURES, n, p=[config.FEATURE_MIX[f] for f in config.FEATURES])
    models = rng.choice(config.MODELS, n, p=[config.CANARY_SPLIT[m] for m in config.MODELS])
    offset = pd.Series(channels).map({"USSD": -12, "Mobile App": 0, "Web Portal": 14}).to_numpy()

    mean_in = np.array([base[m]["input_tokens"] for m in models])
    mean_lat = np.array([base[m]["latency_ms"] for m in models])
    mean_rouge = np.array([base[m]["rouge_l"] for m in models])

    input_tokens = np.maximum(15, rng.normal(mean_in, 18) + offset + sc["input_add"]).round()
    latency = mean_lat * rng.lognormal(0, 0.25, n) * sc["latency_mult"]
    rouge = np.clip(rng.normal(mean_rouge, 0.12 * mean_rouge) * (1 + sc["rouge_rel"]), 0, 1)
    out_tokens = np.maximum(20, rng.normal(190, 40, n)).round()

    start = pd.Timestamp("2026-01-01") + pd.DateOffset(months=period)
    stamps = start + pd.to_timedelta(rng.uniform(0, 28 * 24 * 3600, n), unit="s")
    return pd.DataFrame({
        "request_id": [f"P{period}-{i:05d}" for i in range(n)],
        "timestamp": stamps, "period": sc["label"], "channel": channels, "feature": features,
        "model": models, "input_tokens": input_tokens.astype(int), "output_tokens": out_tokens.astype(int),
        "latency_ms": latency.round(1), "rouge_l": rouge.round(4),
    }).sort_values("timestamp").reset_index(drop=True)


def simulate_all() -> dict:
    """Simulate the baseline and the three months, save each to drift/data/*.csv.

    Returns a dict {period_number: DataFrame}.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames = {}
    for period in SCENARIO:
        df = simulate_month(period)
        name = "baseline_reference.csv" if period == 0 else f"month_{period}_traffic.csv"
        df.to_csv(DATA_DIR / name, index=False)
        frames[period] = df
    return frames


if __name__ == "__main__":
    for p, d in simulate_all().items():
        print(SCENARIO[p]["label"], len(d), "requests")