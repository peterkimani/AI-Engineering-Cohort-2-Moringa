# evaluation_pipeline.py
# The full head-to-head evaluation pipeline. For every question in the benchmark it
# queries each model, scores the answer against the reference with the lexical suite,
# collects everything into a table, saves it to CSV, and prints a per-model summary.
# This wires together the pieces built earlier: the dataset, the model querier, and
# the evaluator.

import pandas as pd  # Tabular storage of per-answer results and group averaging
from tabulate import tabulate  # Pretty-prints the summary table to the console
from evaluation_data import EVAL_DATASET  # The fixed list of {id, question, reference}
from model_querier import query_model  # Sends a question to a model, returns its answer
from evaluator import evaluate_response  # Returns BLEU/ROUGE/token-F1 for ref vs answer

from dotenv import load_dotenv
load_dotenv()  

# The models to compare head to head. Scores differ only by model, since the
# question, reference, and system prompt are held constant.
MODELS = ["gpt-4o-mini", "gpt-4o"]


def run_evaluation():
    """
    Query every model on every question and score each answer.

    How it works:
        Nested loop over the benchmark: for each example, and each model, it gets
        the model's answer (hypothesis), scores it against that example's reference,
        and appends one flat record. The record carries the question id, the model
        name, the raw answer, and the metric scores. **scores unpacks the metrics
        dict (bleu_4, rouge_1, ...) into separate columns in the same record.

    Returns:
        A pandas DataFrame with one row per (question, model) pair.

    Note:
        This makes len(EVAL_DATASET) * len(MODELS) live API calls, so it needs
        OPENAI_API_KEY set and will incur cost proportional to that count.
    """
    all_results = []
    for example in EVAL_DATASET:
        for model in MODELS:
            # Generate the answer to score.
            hypothesis = query_model(model, example["question"])
            # Score it against the gold reference for this question.
            scores     = evaluate_response(example["reference"], hypothesis)
            all_results.append({
                "question_id": example["id"], "model": model,
                "hypothesis": hypothesis, **scores  # spread the five metric columns
            })
    return pd.DataFrame(all_results)


def display_summary(df):
    """
    Print a per-model average of every metric, plus a single composite score.

    How the calculation works:
        groupby("model") collapses the per-question rows into one row per model,
        taking the mean of each metric across all questions (rounded to 4 dp).
        "composite" is then the mean of those averaged metrics across the row
        (axis=1), giving one overall number per model for a quick ranking. Note
        the composite weights all five metrics equally, which is a simple default
        rather than a clinically tuned score.
    """
    summary = df.groupby("model")[["bleu_4","rouge_1","rouge_2","rouge_l","token_f1"]].mean().round(4)
    summary["composite"] = summary.mean(axis=1).round(4)
    print("\n=== MODEL EVALUATION SUMMARY ===")
    # headers='keys' uses the column names; floatfmt fixes 4 decimal places.
    print(tabulate(summary, headers='keys', tablefmt='grid', floatfmt=".4f"))


if __name__ == "__main__":
    # Run the whole benchmark.
    df = run_evaluation()
    # Save the full per-answer table (including raw hypotheses) for later inspection.
    # index=False omits pandas' row numbers from the CSV.
    df.to_csv("evaluation_results.csv", index=False)
    # Print the aggregated comparison.
    display_summary(df)