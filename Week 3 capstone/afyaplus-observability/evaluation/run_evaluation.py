"""Phase 1: clinical evaluation pipeline.

Runs gpt-4o-mini and gpt-4o over the 15 question dataset, scores every answer
with BLEU, ROUGE-L, Token F1 and an LLM-as-a-Judge, then writes:
  full_evaluation_results.csv  row by row metrics, judge scores and token cost
  raw_metrics_log.csv          BLEU, ROUGE-L, Token F1 only
  llm_judge_matrix.csv         five judge dimensions per row
  model_comparison.csv         mean scores per model
  feature_comparison.csv       mean scores per model and clinical feature
  quality_gate_report.csv      PASS/FAIL per model against the clinical gates
  quality_gate_by_feature.csv  PASS/FAIL per model and feature
  model_routing.json           cheapest model that clears the gates per feature

Run from the repository root:  python evaluation/run_evaluation.py
"""
import json
import operator
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from evaluation_data import EVAL_DATA, validate_dataset  # noqa: E402
from llm_client import JUDGE_DIMENSIONS, LLMClient  # noqa: E402
from metrics import bleu_score, rouge_l_score, token_f1  # noqa: E402

_OPS = {">=": operator.ge, "<=": operator.le}


def request_cost(model: str, input_tokens: float, output_tokens: float) -> float:
    """Return the dollar cost of one request.

    How it works: cost = input_tokens / 1,000,000 * input price
    + output_tokens / 1,000,000 * output price, using config.PRICING per 1M tokens.
    """
    p = config.PRICING[model]
    return input_tokens / 1e6 * p["input"] + output_tokens / 1e6 * p["output"]


def evaluate_all(client: LLMClient) -> pd.DataFrame:
    """Evaluate every model on every dataset row and return one row per pair.

    How it works: for each model and question it generates an answer, computes
    BLEU, ROUGE-L and Token F1 against the clinical reference, asks the judge for
    five scores, and records tokens, latency and dollar cost. 2 models x 15 rows
    gives 30 output rows.
    """
    rows = []
    for model in config.MODELS:
        for item in EVAL_DATA:
            gen = client.generate(model, item)
            judge = client.judge(item, gen["answer"], model)
            rows.append({
                "run_mode": client.mode, "model": model, "question_id": item["id"],
                "channel": item["channel"], "feature": item["feature"],
                "safety_critical": item["safety_critical"], "question": item["question"],
                "clinical_reference": item["clinical_reference"], "model_answer": gen["answer"],
                "bleu": round(bleu_score(item["clinical_reference"], gen["answer"]), 4),
                "rouge_l": round(rouge_l_score(item["clinical_reference"], gen["answer"]), 4),
                "token_f1": round(token_f1(item["clinical_reference"], gen["answer"]), 4),
                "input_tokens": gen["input_tokens"], "output_tokens": gen["output_tokens"],
                "latency_ms": gen["latency_ms"], "finish_reason": gen["finish_reason"],
                "cost_usd": round(request_cost(model, gen["input_tokens"], gen["output_tokens"]), 6),
                **{f"judge_{d}": judge[d] for d in JUDGE_DIMENSIONS},
                "judge_rationale": judge["rationale"],
            })
            print(f"  {model:12s} {item['id']} done")
    return pd.DataFrame(rows)


def gate_metrics(df: pd.DataFrame) -> dict:
    """Reduce a group of evaluation rows to the metrics the quality gates test.

    How it works: means of ROUGE-L, Token F1, correctness, groundedness and
    overall alignment, plus the single lowest correctness score in the group
    (so one dangerous answer cannot hide behind a good average).
    """
    return {
        "mean_rouge_l": df["rouge_l"].mean(), "mean_token_f1": df["token_f1"].mean(),
        "mean_correctness": df["judge_correctness"].mean(),
        "mean_groundedness": df["judge_groundedness"].mean(),
        "mean_overall": df["judge_overall_alignment"].mean(),
        "min_correctness": float(df["judge_correctness"].min()),
    }


def apply_gates(metrics: dict) -> dict:
    """Compare gate metrics with config.QUALITY_GATES and return PASS/FAIL per gate.

    How it works: for each gate applies its operator (for example value >= 4.0)
    and records "PASS" or "FAIL".
    """
    return {g: ("PASS" if _OPS[spec["op"]](round(metrics[g], 4), spec["threshold"]) else "FAIL")
            for g, spec in config.QUALITY_GATES.items()}


def build_gate_reports(df: pd.DataFrame):
    """Build the model level and feature level quality gate tables.

    Returns (model_gate_df, feature_gate_df). The model table has one row per
    model and gate plus an OVERALL row (PASS only if every gate passes). The
    feature table has one row per model and feature with an overall verdict.
    """
    model_rows, feat_rows = [], []
    for model, grp in df.groupby("model", sort=False):
        m = gate_metrics(grp)
        res = apply_gates(m)
        for g, spec in config.QUALITY_GATES.items():
            model_rows.append({"model": model, "gate": spec["label"], "metric": g,
                               "value": round(m[g], 3), "rule": f"{spec['op']} {spec['threshold']}",
                               "result": res[g]})
        model_rows.append({"model": model, "gate": "OVERALL", "metric": "all_gates", "value": "",
                           "rule": "all PASS", "result": "PASS" if all(v == "PASS" for v in res.values()) else "FAIL"})
        for feature, fgrp in grp.groupby("feature", sort=False):
            fm = gate_metrics(fgrp)
            fres = apply_gates(fm)
            feat_rows.append({"model": model, "feature": feature, **{k: round(v, 3) for k, v in fm.items()},
                              **{f"{k}_gate": v for k, v in fres.items()},
                              "feature_gate": "PASS" if all(v == "PASS" for v in fres.values()) else "FAIL"})
    return pd.DataFrame(model_rows), pd.DataFrame(feat_rows)


def build_routing(feature_gates: pd.DataFrame, comparison: pd.DataFrame) -> dict:
    """Choose, per feature, the lowest cost model that clears that feature's gates.

    How it works: models are ordered by mean measured cost per request (cheapest
    first). For each feature the first model whose feature_gate is PASS is chosen.
    If no model passes, the most expensive model is kept as the safest default and
    the feature is flagged "needs_human_review".
    """
    order = comparison.sort_values("mean_cost_usd")["model"].tolist()
    routing = {"run_mode": config.RUN_MODE, "model_cost_order": order, "features": {}}
    for feature in config.FEATURES:
        sub = feature_gates[feature_gates["feature"] == feature].set_index("model")
        passing = [m for m in order if m in sub.index and sub.loc[m, "feature_gate"] == "PASS"]
        routing["features"][feature] = {
            "model": passing[0] if passing else order[-1],
            "status": "gates_cleared" if passing else "needs_human_review",
            "gate_results": {m: sub.loc[m, "feature_gate"] for m in order if m in sub.index},
        }
    return routing


def main() -> None:
    """Run the full Phase 1 pipeline and write every output file."""
    validate_dataset()
    print(f"Run mode: {config.RUN_MODE}  (judge model: {config.JUDGE_MODEL})")
    client = LLMClient()
    df = evaluate_all(client)
    print(f"\nAPI usage this run: {client.usage['calls']} calls, {client.usage['input_tokens']:,} input and "
          f"{client.usage['output_tokens']:,} output tokens, at most ${client.usage_cost_usd():.4f}")
    cut = df[df["finish_reason"] == "length"]
    if len(cut):
        print(f"WARNING: {len(cut)} answers were cut off at the token limit: {cut['question_id'].tolist()}")
    df.to_csv(config.FULL_RESULTS_CSV, index=False)
    df[["run_mode", "model", "question_id", "channel", "feature", "bleu", "rouge_l", "token_f1"]].to_csv(
        config.EVAL_DIR / "raw_metrics_log.csv", index=False)
    judge_cols = ["run_mode", "model", "question_id", "channel", "feature"] + \
                 [f"judge_{d}" for d in JUDGE_DIMENSIONS] + ["judge_rationale"]
    df[judge_cols].to_csv(config.JUDGE_MATRIX_CSV, index=False)

    agg = {c: "mean" for c in ["bleu", "rouge_l", "token_f1", "judge_correctness", "judge_groundedness",
                                "judge_relevance", "judge_helpfulness", "judge_overall_alignment",
                                "input_tokens", "output_tokens", "latency_ms", "cost_usd"]}
    comp = df.groupby("model", sort=False).agg(agg).round(4).reset_index()
    comp = comp.rename(columns={"cost_usd": "mean_cost_usd", "input_tokens": "mean_input_tokens",
                                "output_tokens": "mean_output_tokens", "latency_ms": "mean_latency_ms"})
    comp.insert(0, "run_mode", config.RUN_MODE)
    comp.to_csv(config.MODEL_COMPARISON_CSV, index=False)
    feat = df.groupby(["model", "feature"], sort=False).agg(agg).round(4).reset_index()
    feat = feat.rename(columns={"cost_usd": "mean_cost_usd", "input_tokens": "mean_input_tokens",
                                "output_tokens": "mean_output_tokens", "latency_ms": "mean_latency_ms"})
    feat.insert(0, "run_mode", config.RUN_MODE)
    feat.to_csv(config.FEATURE_COMPARISON_CSV, index=False)

    model_gates, feature_gates = build_gate_reports(df)
    model_gates.insert(0, "run_mode", config.RUN_MODE)
    model_gates.to_csv(config.QUALITY_GATE_CSV, index=False)
    feature_gates.insert(0, "run_mode", config.RUN_MODE)
    feature_gates.to_csv(config.FEATURE_GATE_CSV, index=False)
    routing = build_routing(feature_gates, comp)
    config.ROUTING_JSON.write_text(json.dumps(routing, indent=2))

    print("\nModel comparison:\n", comp.to_string(index=False))
    print("\nQuality gate verdicts:")
    for _, r in model_gates[model_gates["gate"] == "OVERALL"].iterrows():
        print(f"  {r['model']}: {r['result']}")
    print("\nFeature routing:")
    for f, v in routing["features"].items():
        print(f"  {f}: {v['model']} ({v['status']})")


if __name__ == "__main__":
    main()