#!/usr/bin/env bash
# Run the whole pipeline in order. Usage: ./run_all.sh   (set AFYAPLUS_MODE=live for real model calls)
set -euo pipefail
cd "$(dirname "$0")"
python evaluation/run_evaluation.py
python drift/run_drift.py
python cost/cost_analysis.py
python reporting/make_executive_summary.py
echo "Done. Start the dashboard with: uvicorn dashboard.app:app --port 8000"
