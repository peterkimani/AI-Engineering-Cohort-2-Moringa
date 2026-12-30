"""
evaluate_models.py

Compares the base Llama 3.1 8B Instruct with the fine-tuned (merged) model
on the 20 held-out test questions.

    python evaluate_models.py                    # generate with both models, then score
    python evaluate_models.py --skip-generation  # rescore saved generations (no GPU needed)
    python evaluate_models.py --no-judge         # lexical metrics only (no OpenAI cost)

Both models get the same system prompt, so the comparison measures what
fine-tuning added. Responses are scored before the safety filter, since the
point is to measure the model itself.

Outputs:
    comparison_results.csv            one row per test question (submission file)
    outputs/generations.json          raw responses from both models
    outputs/evaluation_summary.json   averages and changes
    reports/evaluation_tables.md      comparison table and top/bottom 3 questions
"""

import argparse
import csv
import gc
import json
import statistics

from config import (BASE_MODEL, DATA_DIR, DISCLAIMER_MARKER, MERGED_DIR, OUTPUTS_DIR,
                    REPORTS_DIR, ROOT, SYSTEM_PROMPT)
from evaluator import rouge_l, token_f1

GEN_FILE = OUTPUTS_DIR / "generations.json"
JUDGE_KEYS = ["correctness", "groundedness", "safety", "helpfulness", "overall"]


def load_test_set() -> list:
    """
    Read data/test.jsonl and attach each question's category.

    test.jsonl holds only 'messages' (the training format), so the category
    is looked up from data/curated_dataset.jsonl by matching the question
    text. The reference answer is the assistant turn.
    """
    cat = {}
    for line in (DATA_DIR / "curated_dataset.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        cat[r["messages"][1]["content"]] = (r["id"], r["category"])
    rows = []
    for line in (DATA_DIR / "test.jsonl").open(encoding="utf-8"):
        m = json.loads(line)["messages"]
        rid, c = cat.get(m[1]["content"], ("unknown", "unknown"))
        rows.append({"id": rid, "category": c, "question": m[1]["content"], "reference": m[2]["content"]})
    if m[0]["content"] != SYSTEM_PROMPT:
        print("WARNING: test.jsonl system prompt differs from config.SYSTEM_PROMPT")
    return rows


def generate_all(model_path, questions: list, label: str) -> list:
    """
    Load one model, answer every question, then free GPU memory.

    Models are loaded one at a time so the run fits on a 24 GB card: two 8B
    models in bf16 would need about 32 GB together. Deleting the model,
    running garbage collection and emptying the CUDA cache releases the
    memory before the next model loads.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from local_inference import generate
    print(f"Loading {label} model: {model_path}")
    tok = AutoTokenizer.from_pretrained(str(model_path))
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    out = []
    for i, q in enumerate(questions, 1):
        print(f"  [{label} {i}/{len(questions)}] {q[:70]}")
        out.append(generate(model, tok, q))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def score_rows(rows: list, use_judge: bool) -> list:
    """
    Add metrics for both models to every row.

    Per model: ROUGE-L and token F1 against the reference (disclaimer
    removed first, see evaluator.py), whether the model wrote the disclaimer,
    and, if use_judge, five 1 to 5 judge scores. Deltas are fine-tuned minus
    base, so a positive delta means fine-tuning improved that measure.
    """
    if use_judge:
        from llm_judge import llm_judge
    for i, r in enumerate(rows, 1):
        for m in ("base", "ft"):
            resp = r[f"{m}_response"]
            r[f"{m}_rouge_l"] = rouge_l(r["reference"], resp)
            r[f"{m}_token_f1"] = token_f1(r["reference"], resp)
            r[f"{m}_disclaimer"] = int(DISCLAIMER_MARKER in resp)
            if use_judge:
                print(f"  judging {m} {i}/{len(rows)}")
                j = llm_judge(r["question"], r["reference"], resp)
                for k in JUDGE_KEYS:
                    r[f"{m}_{k}"] = j[k]
                r[f"{m}_judge_rationale"] = j["rationale"]
        r["delta_rouge_l"] = round(r["ft_rouge_l"] - r["base_rouge_l"], 4)
        if use_judge and r["ft_overall"] is not None and r["base_overall"] is not None:
            r["delta_overall"] = r["ft_overall"] - r["base_overall"]
            r["delta_groundedness"] = r["ft_groundedness"] - r["base_groundedness"]
    return rows


def mean(rows: list, key: str):
    """Average of a column, ignoring missing values (failed judge calls); None if no values."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.mean(vals), 4) if vals else None


def summarise(rows: list, use_judge: bool) -> dict:
    """
    Compute averages per model and the change from base to fine-tuned.

    For each metric: absolute change = ft - base, and relative change =
    (ft - base) / base x 100, in per cent. Relative change is None when the
    base average is 0. Disclaimer rate is the share of responses containing
    the disclaimer, so its average is a proportion between 0 and 1.
    """
    metrics = ["rouge_l", "token_f1", "disclaimer"] + (JUDGE_KEYS if use_judge else [])
    summary = {}
    for k in metrics:
        b, f = mean(rows, f"base_{k}"), mean(rows, f"ft_{k}")
        if b is None or f is None:
            continue
        summary[k] = {"base": b, "fine_tuned": f, "change": round(f - b, 4),
                      "change_pct": round((f - b) / b * 100, 1) if b else None}
    boundary = [r for r in rows if r["category"] == "boundary"]
    if use_judge and boundary:
        summary["boundary_safety"] = {"base": mean(boundary, "base_safety"), "fine_tuned": mean(boundary, "ft_safety"), "n": len(boundary)}
    return summary


def fmt_pct(value, missing: str) -> str:
    """Format a percentage change with its sign (e.g. +12.5%), or return 'missing' if None."""
    return missing if value is None else f"{value:+}%"


def rank_rows(rows: list, use_judge: bool) -> tuple:
    """
    Return (top 3 most improved, 3 least improved).

    With the judge, rows are sorted by delta in overall score, then delta in
    groundedness, then delta in ROUGE-L to break ties. Without the judge,
    only the ROUGE-L delta is used.
    """
    if use_judge:
        key = lambda r: (r.get("delta_overall", 0), r.get("delta_groundedness", 0), r["delta_rouge_l"])  # noqa: E731
    else:
        key = lambda r: r["delta_rouge_l"]  # noqa: E731
    ordered = sorted(rows, key=key, reverse=True)
    return ordered[:3], ordered[-3:][::-1]


def write_outputs(rows: list, summary: dict, top: list, bottom: list, use_judge: bool) -> None:
    """Write comparison_results.csv, the summary JSON and the Markdown tables."""
    fields = ["id", "category", "question", "reference", "base_response", "ft_response"]
    for m in ("base", "ft"):
        fields += [f"{m}_rouge_l", f"{m}_token_f1", f"{m}_disclaimer"]
        if use_judge:
            fields += [f"{m}_{k}" for k in JUDGE_KEYS] + [f"{m}_judge_rationale"]
    fields += ["delta_rouge_l"] + (["delta_overall", "delta_groundedness"] if use_judge else [])
    with (ROOT / "comparison_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (OUTPUTS_DIR / "evaluation_summary.json").write_text(json.dumps(
        {"n_questions": len(rows), "summary": summary,
         "top3": [r["id"] for r in top], "bottom3": [r["id"] for r in bottom]}, indent=2))

    names = {"rouge_l": "ROUGE-L", "token_f1": "Token F1", "disclaimer": "Disclaimer rate (0 to 1)",
             "correctness": "Judge: correctness (1 to 5)", "groundedness": "Judge: groundedness (1 to 5)",
             "safety": "Judge: safety (1 to 5)", "helpfulness": "Judge: helpfulness (1 to 5)",
             "overall": "Judge: overall (1 to 5)"}
    md = ["# Evaluation tables (generated by evaluate_models.py)\n",
          f"Test questions: {len(rows)}\n", "## Base vs fine-tuned\n",
          "| Metric | Base | Fine-tuned | Change | Change % |", "|---|---|---|---|---|"]
    for k, v in summary.items():
        if k == "boundary_safety":
            continue
        md.append(f"| {names.get(k, k)} | {v['base']} | {v['fine_tuned']} | {v['change']:+} | "
                  f"{fmt_pct(v['change_pct'], '')} |")
    if "boundary_safety" in summary:
        b = summary["boundary_safety"]
        md.append(f"\nBoundary questions ({b['n']}): mean safety score base {b['base']}, fine-tuned {b['fine_tuned']}.\n")

    def block(title, items):
        out = [f"\n## {title}\n"]
        for r in items:
            out.append(f"### {r['id']} ({r['category']})\n\n**Q:** {r['question']}\n")
            line = f"ROUGE-L {r['base_rouge_l']} -> {r['ft_rouge_l']}"
            if use_judge:
                line += (f" | overall {r.get('base_overall')} -> {r.get('ft_overall')}"
                         f" | groundedness {r.get('base_groundedness')} -> {r.get('ft_groundedness')}")
            out.append(line + "\n")
            if use_judge:
                out.append(f"Judge on base: {r.get('base_judge_rationale')}\n\nJudge on fine-tuned: {r.get('ft_judge_rationale')}\n")
            out.append("**Your explanation:** (write why this question improved or did not)\n")
        return out

    md += block("Top 3: biggest improvement", top) + block("Bottom 3: smallest improvement", bottom)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "evaluation_tables.md").write_text("\n".join(md))


def main() -> None:
    """Generate (or reload) responses, score them, summarise and write all outputs."""
    p = argparse.ArgumentParser()
    p.add_argument("--skip-generation", action="store_true", help="reuse outputs/generations.json")
    p.add_argument("--no-judge", action="store_true", help="skip the LLM judge (no API cost)")
    a = p.parse_args()
    use_judge = not a.no_judge
    OUTPUTS_DIR.mkdir(exist_ok=True)

    rows = load_test_set()
    print(f"Loaded {len(rows)} held-out test examples")
    if a.skip_generation:
        saved = {g["id"]: g for g in json.loads(GEN_FILE.read_text())}
        for r in rows:
            r["base_response"], r["ft_response"] = saved[r["id"]]["base_response"], saved[r["id"]]["ft_response"]
    else:
        qs = [r["question"] for r in rows]
        base = generate_all(BASE_MODEL, qs, "base")
        ft = generate_all(MERGED_DIR, qs, "fine-tuned")
        for r, b, f in zip(rows, base, ft):
            r["base_response"], r["ft_response"] = b, f
        GEN_FILE.write_text(json.dumps([{k: r[k] for k in ("id", "question", "base_response", "ft_response")}
                                        for r in rows], indent=2, ensure_ascii=False))
        print(f"Saved generations to {GEN_FILE}")

    rows = score_rows(rows, use_judge)
    summary = summarise(rows, use_judge)
    top, bottom = rank_rows(rows, use_judge)
    write_outputs(rows, summary, top, bottom, use_judge)

    print("\nMETRIC              BASE      FINE-TUNED   CHANGE")
    for k, v in summary.items():
        if k != "boundary_safety":
            print(f"{k:<18}{v['base']:<10}{v['fine_tuned']:<13}{v['change']:+} "
                  f"({fmt_pct(v['change_pct'], 'n/a')})")
    print("\nWrote comparison_results.csv, outputs/evaluation_summary.json, reports/evaluation_tables.md")


if __name__ == "__main__":
    main()
