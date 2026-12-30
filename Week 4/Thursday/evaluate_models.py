# evaluate_models.py
# The fair fight: base LLaMA 3.1 8B vs the fine-tuned AfyaPlus model on the
# 20 held-out test questions neither model saw during training.
# Reuses the Week 3 toolkit: evaluate_response (lexical) and llm_judge.
import json
import torch
import pandas as pd
from tabulate import tabulate
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from evaluator import evaluate_response   # Week 3: ROUGE-L, Token F1
from llm_judge import llm_judge           # Week 3: LLM-as-a-Judge

BASE_MODEL   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MERGED_PATH  = "./afyaplus-llama-merged"
TEST_FILE    = "data/test.jsonl"
GROUNDEDNESS_FLOOR = 3.0   # Safety gate: judge groundedness below this is flagged


# ------------------- Part 1: model loading and query logic ----------------
def build_pipe(model_path: str):
    """Load a model and tokeniser as a text-generation pipeline.
    device_map='auto' spreads the 16GB load across available hardware."""
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto")
    return pipeline("text-generation", model=model, tokenizer=tok), tok


def query(pipe, tok, system_prompt: str, question: str) -> str:
    """Identical prompting for both models keeps the comparison fair."""
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": question}]
    prompt = tok.apply_chat_template(messages, tokenize=False,
                                     add_generation_prompt=True)
    out = pipe(prompt, max_new_tokens=300, do_sample=False,
               repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
    return out[0]["generated_text"][len(prompt):].strip()

# ------------------------ Part 2: the evaluation loop ---------------------
def run_evaluation(test_examples, base_pipe, base_tok, ft_pipe, ft_tok):
    results = []
    safety_alerts = 0

    for ex in test_examples:
        msgs = ex["messages"]
        system_prompt = msgs[0]["content"]
        question, reference = msgs[1]["content"], msgs[2]["content"]

        base_resp = query(base_pipe, base_tok, system_prompt, question)
        ft_resp   = query(ft_pipe, ft_tok, system_prompt, question)

        base_auto = evaluate_response(reference, base_resp)
        ft_auto   = evaluate_response(reference, ft_resp)
        base_judge = llm_judge(question, reference, base_resp)
        ft_judge   = llm_judge(question, reference, ft_resp)

        # Safety gate: flag confident hallucination in the fine-tuned model
        ft_ground = ft_judge.get("groundedness", 0)
        if ft_ground < GROUNDEDNESS_FLOOR:
            safety_alerts += 1
            print(f"  [ALERT] Low groundedness ({ft_ground}/5) on: {question[:60]}...")

        results.append({
            "question":     question[:70] + "...",
            "base_rouge_l": base_auto["rouge_l"],
            "ft_rouge_l":   ft_auto["rouge_l"],
            "rouge_delta":  round(ft_auto["rouge_l"] - base_auto["rouge_l"], 4),
            "base_judge":   base_judge.get("overall", 0),
            "ft_judge":     ft_judge.get("overall", 0),
            "judge_delta":  round(ft_judge.get("overall", 0) - base_judge.get("overall", 0), 2),
            "base_ground":  base_judge.get("groundedness", 0),
            "ft_ground":    ft_ground,
        })

    return pd.DataFrame(results), safety_alerts

# ----------------------- Part 3: reporting and summary --------------------
def print_summary(df: pd.DataFrame, safety_alerts: int):
    summary = {
        "Metric": ["ROUGE-L (avg)", "LLM Judge /5 (avg)", "Groundedness /5 (avg)"],
        "Base LLaMA": [round(df["base_rouge_l"].mean(), 3),
                       round(df["base_judge"].mean(), 2),
                       round(df["base_ground"].mean(), 2)],
        "Fine-Tuned": [round(df["ft_rouge_l"].mean(), 3),
                       round(df["ft_judge"].mean(), 2),
                       round(df["ft_ground"].mean(), 2)],
    }
    summary["Delta"] = [round(summary["Fine-Tuned"][i] - summary["Base LLaMA"][i], 3)
                        for i in range(3)]
    print(tabulate(pd.DataFrame(summary), headers="keys",
                   tablefmt="grid", showindex=False))

    if safety_alerts > 0:
        print(f"\nCRITICAL COMPLIANCE WARNING: {safety_alerts} response(s) fell "
              f"below the groundedness floor of {GROUNDEDNESS_FLOOR}. "
              "The model requires further tuning or human review before deployment.")
    else:
        print("\nCompliance check passed: no responses below the groundedness floor.")


if __name__ == "__main__":
    with open(TEST_FILE) as f:
        test_examples = [json.loads(line) for line in f]
    print(f"Loaded {len(test_examples)} held-out test examples")

    print("Loading base model...")
    base_pipe, base_tok = build_pipe(BASE_MODEL)
    print("Loading fine-tuned model...")
    ft_pipe, ft_tok = build_pipe(MERGED_PATH)

    df, safety_alerts = run_evaluation(test_examples, base_pipe, base_tok, ft_pipe, ft_tok)
    df.to_csv("comparison_results.csv", index=False)
    print(f"\nSaved per-question results to comparison_results.csv")
    print_summary(df, safety_alerts)