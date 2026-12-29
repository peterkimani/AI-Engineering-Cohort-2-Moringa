# AfyaPlus Executive Observability Dashboard (Week 3 capstone)

Evaluation, drift detection, cost analysis, a FastAPI dashboard and an executive memo for the AfyaPlus clinical AI layer.

## Repository layout

    config.py                 shared prices, quality gates, caps and run mode
    evaluation/               Phase 1: dataset, metrics, judge, pipeline, full_evaluation_results.csv
    drift/                    Phase 2: traffic simulation, Evidently reports (drift/reports/*.html), trend table, alert log
    cost/                     Phase 3: cost script and analytical CSVs in cost/outputs/
    dashboard/                Phase 4: FastAPI app, Prometheus /metrics, launch instructions
    reporting/                builds executive_summary.pdf from the Phase 1 to 3 outputs
    executive_summary.pdf     Phase 5: one page memo to the CTO and Medical Director
    run_all.sh                runs every phase in order

## Setup

Python 3.10 or newer.

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env               # then edit .env

## Variable configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| AFYAPLUS_MODE | mock | `mock` runs a seeded offline simulation. `live` calls the OpenAI API. |
| OPENAI_API_KEY | none | Required when AFYAPLUS_MODE=live |
| JUDGE_MODEL | gpt-4o | Model used as the LLM judge in live mode |
| AFYAPLUS_SEED | 14 | Seed for every simulation, so runs are reproducible |
| DAILY_REQUESTS_BASE | 12000 | Baseline daily request volume for the 30 day projection |
| DAILY_BUDGET_CAP_USD | 10.0 | Daily spend cap used by the dashboard |
| MONTHLY_BUDGET_CAP_USD | 275.0 | Monthly spend cap used by the dashboard |

Prices, quality gate thresholds, feature and channel mixes, and the clinician review assumptions are in `config.py`.

## Run commands

Everything in order:

    ./run_all.sh

Or phase by phase (from the repository root):

    python evaluation/run_evaluation.py        # Phase 1
    python drift/run_drift.py                  # Phase 2
    python cost/cost_analysis.py               # Phase 3 (optional: --as-of-day 18)
    uvicorn dashboard.app:app --port 8000      # Phase 4, then open http://localhost:8000
    python reporting/make_executive_summary.py # Phase 5

For real results set `AFYAPLUS_MODE=live` and your key in `.env` before Phase 1. Phase 1 makes 30 answer calls and 30 judge calls, which costs a few US cents.

## What each phase produces

| Phase | Outputs |
| --- | --- |
| 1 Evaluation | `evaluation/full_evaluation_results.csv` (30 rows: 2 models x 15 questions), `raw_metrics_log.csv` (BLEU, ROUGE-L, Token F1), `llm_judge_matrix.csv` (correctness, groundedness, relevance, helpfulness, overall alignment), `model_comparison.csv` and `feature_comparison.csv` (means per model and per feature), `quality_gate_report.csv` and `quality_gate_by_feature.csv` (PASS or FAIL), `model_routing.json` |
| 2 Drift | `drift/reports/month_1_drift_report.html`, `month_2_...`, `month_3_...` (Evidently AI), `drift_trend_table.csv`, `drift_alerts.jsonl` (machine readable), `first_drift_alerts.json` (exact month and column that first drifted) |
| 3 Cost | `cost/outputs/`: `daily_cost_30d.csv`, `cost_projection_by_model.csv`, `cost_projection_by_feature.csv`, `cost_per_request_by_prompt.csv`, `routing_savings_analysis.csv`, `routing_savings_by_feature.csv`, `hitl_vs_cloud_cost.csv`, `budget_state.json` |
| 4 Dashboard | Web page at `/`, JSON at `/api/summary`, Prometheus metrics at `/metrics` |
| 5 Summary | `executive_summary.pdf` |

## Dataset

`evaluation/evaluation_data.py` holds 15 questions: 5 USSD, 5 Mobile App, 5 Web Portal, and 5 each for the three clinical features (symptom triage, medication guidance, preventive care). Each has a `clinical_reference` answer written to follow Kenya Ministry of Health and WHO guidance in general terms. A clinician must review these references before they are used as a real safety gate.

## Method notes and assumptions

- Quality gates (in `config.py`): mean ROUGE-L at least 0.20, mean Token F1 at least 0.30, mean judge correctness, groundedness and overall alignment at least 4.0 out of 5, and no single answer below 3 for correctness. Per feature gates use the same rules on that feature's 5 questions. Routing picks the cheapest model that passes a feature's gate.
- The judge defaults to gpt-4o, which also appears as a candidate model, so judge scores can favour its own style. Use a different judge model (JUDGE_MODEL) for a fairer comparison.
- Drift uses Evidently AI `DataDriftPreset` with the normalised Wasserstein distance. A column counts as drifted when its distance from the baseline is 0.1 or more.
- Mock mode: answers, judge scores, latency and the three month traffic are synthetic. The monthly drift pattern is a planted scenario to test the detector. Every output file records `run_mode`, the dashboard shows a banner and the memo carries a data note when mode is mock. Re-run in live mode before submitting findings as real.
- Cost: prices are OpenAI list prices for gpt-4o-mini ($0.15 input, $0.60 output per 1M tokens) and gpt-4o ($2.50, $10.00), checked December 2026. Volume, feature mix, budget caps and the clinician review rate, time and pay are planning assumptions, not measurements. Output length factors for the concise and detailed prompt configurations (0.55 and 1.7) are assumptions applied to measured standard configuration output.
- Dashboard service health and exception counts are simulated unless SERVICE_URLS is set.
