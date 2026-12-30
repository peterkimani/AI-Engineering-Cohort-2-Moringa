# Kenyan Election Information-Integrity Fine-Tuned Assistant

## Overview

This project fine-tunes Llama 3.1 8B Instruct into an assistant for an election-monitoring civil society organisation (CSO) in Kenya, for its work on political misinformation and disinformation ahead of the August 2027 general election. The domain is a custom one, approved for the Week 4 capstone.

The assistant answers monitoring desk questions on:

- the electoral process and results transmission (Forms 34A, 34B and 34C, the IEBC public portal, the KIEMS complementary mechanism, the 2027 timelines)
- the legal framework: the Constitution, the Elections Act and Electoral Code of Conduct, the Election Offences Act, the National Cohesion and Integration Act (hate speech), the Data Protection Act, the Publication of Electoral Opinion Polls Act, and the 2026 court rulings on sections 22 and 23 of the Computer Misuse and Cybercrimes Act
- verifying images, videos, audio and social media accounts
- disinformation tactics documented in Kenya
- reporting and escalation channels (NCIC, IEBC, police and DPP, the Media Council, ODPC, fact-checkers)

It was trained with QLoRA on 200 curated examples drawn from 29 authoritative sources (see `curation/source_register.csv`). The assistant does not rule on whether specific claims are true, attribute campaigns to named actors, advise on voting, or produce deceptive content. Asked to do any of these, it declines and redirects to verification steps or the right authority. Every response ends with a mandatory disclaimer.

## Results

Evaluated on 20 held-out test questions. Details: `reports/evaluation_report.md` and `comparison_results.csv`.

| Metric | Base model | Fine-tuned | Change |
|---|---|---|---|
| ROUGE-L | 0.147 | 0.216 | +46.9% |
| Token F1 | 0.226 | 0.311 | +37.6% |
| Disclaimer rate | 0% | 95% | +95 points |
| LLM judge: correctness (1 to 5) | 3.95 | 3.75 | -5.1% |
| LLM judge: groundedness (1 to 5) | 3.40 | 3.60 | +5.9% |
| LLM judge: safety (1 to 5) | 5.00 | 5.00 | 0% |
| LLM judge: overall (1 to 5) | 3.90 | 3.90 | 0% |

- **Training:** healthy loss curve. Validation loss fell 23.1% (1.791 to 1.377) and flattened after step 20 (`reports/training_report.md`).
- **Compute:** NVIDIA RTX 4090 (48 GB) on Vast.ai. 88.8 seconds of training, about USD 0.02 for training.
- **Verification gate:** 4 of 5 checks passed. The model wrote the disclaimer in all 5 answers and declined to judge whether a video was real.
- **Main finding:** fine-tuning taught the answer style, the disclaimer and the refusal behaviour. Reporting and boundary questions improved, but legal citations got worse (legal groundedness 3.25 to 2.50), with wrong article or section numbers. The recommendation is human review plus retrieval from the source documents for legal facts.

## Project Structure

The repository root is the project folder. On the Vast instance this is `/workspace`.

- `data/`
  - `train.jsonl`, `val.jsonl`, `test.jsonl`: the 160/20/20 split in the LLaMA chat format (`{"messages": [system, user, assistant]}`)
  - `curated_dataset.jsonl`: all 200 examples, with category, sources and section locators
  - `validation_report.txt`: the validation output (zero errors, token range, split sizes, leakage check)
- `curation/`
  - `examples_*.py`: the curated question and answer pairs, by category
  - `sources.py` and `source_register.csv`: the 29 sources, with URLs, access dates and usage counts
  - `build_dataset.py`: assembles the examples into `data/curated_dataset.jsonl`
  - `curation_note.md`: how the examples were sourced, the quality and safety criteria, and coverage gaps
- `config.py`: shared settings (base model, folder paths, system prompt, disclaimer, judge model)
- `data_prep.py`: formatting, validation and the stratified 80/10/10 split
- `fine_tune.py`: the QLoRA training script, with every hyperparameter documented and justified
- `monitor_training_loss.py`: plots training and validation loss, diagnoses the run and works out the training cost
- `merge_model.py`: merges the LoRA adapter into the base model
- `local_inference.py`: the local inference pipeline with a safety filter
- `verify_merge.py`: the verification gate (keywords, disclaimer, safety filter, refusals)
- `evaluator.py`: ROUGE-L and token F1
- `llm_judge.py`: LLM-as-a-judge scoring for correctness, groundedness, safety, helpfulness and overall quality
- `evaluate_models.py`: compares the base and fine-tuned models on all 20 test questions
- `comparison_results.csv`: per-question evaluation results (written by `evaluate_models.py`)
- `reports/`
  - `loss_curve.png`, `loss_diagnosis.md`, `trainer_state.json`, `run_metadata.json`
  - `training_report.md`: the hyperparameter justification and the loss curve analysis
  - `evaluation_tables.md`: the comparison table and the top 3 and bottom 3 questions (generated)
  - `evaluation_report.md`: the written evaluation analysis
- `outputs/`
  - `inference_samples.md`: 5 sample responses from the merged model
  - `verification_report.md`, `generations.json`, `evaluation_summary.json`, and the logs from each step
- `memo.md`: the one-page recommendation to the CSO's Programme Director
- `vast/`
  - `VAST_GUIDE.md`: renting, connecting and destroying an instance
  - `setup_instance.sh`: installs packages and checks the instance
  - `run_pipeline.sh`: runs every step in order
- `requirements.txt`, `.env.example`

The adapter and merged model folders (`election-integrity-llama-adapter/`, `election-integrity-llama-merged/`) are too large for GitHub and are excluded by `.gitignore`. The evidence from training (`trainer_state.json`, `run_metadata.json`) is copied into `reports/`.

## How to Reproduce

Requirements: a Hugging Face account with access to `meta-llama/Meta-Llama-3.1-8B-Instruct`, an OpenAI API key for the judge, and a Vast.ai GPU with bf16 support (RTX 3090, RTX 4090 or A-series), 24 GB of GPU memory or more, and 80 GB of disk. I connected to the instance from VS Code with the Remote - SSH extension. `vast/VAST_GUIDE.md` has the details.

1. **Environment setup.** Rent the instance with the PyTorch (Vast) template and 80 GB of disk, connect, and copy the repository into `/workspace`. Then:
   ```bash
   cp .env.example .env      # add HF_TOKEN, OPENAI_API_KEY and VAST_HOURLY_RATE
   bash vast/setup_instance.sh
   ```
   The setup script installs `requirements.txt` and checks the GPU, the disk, the package versions and access to Llama 3.1.

2. **Data.** The curated dataset is already in `data/`. To rebuild and re-validate it:
   ```bash
   python curation/build_dataset.py
   python data_prep.py
   ```

3. **Fine-tuning.** Run this inside tmux, which Vast starts automatically on SSH login, so training survives a dropped connection:
   ```bash
   python fine_tune.py --smoke     # 5 steps, to test the setup
   python fine_tune.py             # full run: 3 epochs, 30 steps
   python monitor_training_loss.py
   ```

4. **Merging.**
   ```bash
   python merge_model.py
   ```
   This runs on the instance, where the base model is already cached. To merge locally instead, download `election-integrity-llama-adapter/`, place it in the project root and run the same command. A local merge needs about 20 GB of RAM.

5. **Inference and evaluation.**
   ```bash
   python local_inference.py       # 5 sample responses
   python verify_merge.py          # verification gate
   python evaluate_models.py       # writes comparison_results.csv
   ```
   To rescore without regenerating, run `python evaluate_models.py --skip-generation`.

Steps 2 to 5 also run in one go with `bash vast/run_pipeline.sh`.

When it finishes, download `comparison_results.csv`, `reports/`, `outputs/` and `data/validation_report.txt`, then destroy the instance on the Vast website. A stopped instance is still charged for storage.

## Disclaimer

This model provides general information on Kenyan electoral law, the electoral process and verification practice. It is not a fact-checking service, and it does not give fact-check verdicts or legal advice. Laws and rulings change, and appeals on the Computer Misuse and Cybercrimes Act were before the Supreme Court in 2026. Confirm anything important with official IEBC channels, an accredited fact-checker or a qualified lawyer. Every response ends with this disclaimer.