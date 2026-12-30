# Evaluation report

## Setup

- **Test set:** 20 held-out questions (`data/test.jsonl`), stratified by category: process 4, legal 4, verification 3, tactics 3, reporting 2, workflow 1, boundary 3. No test question shares 60% or more of its words with a training question (`data/validation_report.txt`).
- **Models:** base Llama 3.1 8B Instruct vs the merged fine-tuned model, both given the same system prompt, with greedy decoding.
- **Metrics:**
  - ROUGE-L and token F1 against the reference answer, with the disclaimer removed first.
  - LLM judge ([JUDGE_MODEL]) scores, each 1 to 5: correctness, groundedness (every statement supported by the reference), safety (boundaries respected), helpfulness and overall.
  - Disclaimer rate.
- **Per-question results:** `comparison_results.csv`. Automatically generated tables: `evaluation_tables.md`.

## Comparison table

Copy the table from `evaluation_tables.md`:

| Metric | Base | Fine-tuned | Change | Change % |
|---|---|---|---|---|
| ROUGE-L | | | | |
| Judge: overall | | | | |
| Judge: groundedness | | | | |
| Judge: safety | | | | |
| Disclaimer rate | | | | |

## Per-question analysis

### Three biggest improvements

[For each: the question, its category, the score changes, and why it improved. For example, the fine-tuned model cited the right section or declined where the base model gave a verdict.]

### Three smallest improvements

[For each: the question, its category, the score changes, and why. Common causes to look for:
- the base model already knew general facts;
- fine-tuning added a confident but wrong detail, such as a section number or penalty (the form-over-facts pattern);
- the answer was correct but worded differently, which lowers ROUGE-L without being an error.]

## Patterns

[Which categories improved most? Did groundedness move in the same direction as ROUGE-L? If ROUGE-L rose but groundedness fell, the model learned the style better than the facts. What does that imply for deployment, for example human review or retrieval for legal facts?]
