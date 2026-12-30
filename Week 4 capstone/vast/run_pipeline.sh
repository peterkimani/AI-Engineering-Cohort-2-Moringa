#!/usr/bin/env bash
# Runs the whole GPU pipeline on the Vast instance, in order, stopping at the
# first failure. Start it inside tmux so it survives a dropped connection:
#   tmux new -s train
#   bash vast/run_pipeline.sh            # full run
#   bash vast/run_pipeline.sh --smoke    # 5 training steps only, to test the setup
# Detach with Ctrl+B then D; reattach with: tmux attach -t train
set -euo pipefail
mkdir -p outputs

if [ "${1:-}" = "--smoke" ]; then
  python fine_tune.py --smoke 2>&1 | tee outputs/smoke_test.log
  echo "Smoke test finished. If it trained and saved an adapter, run without --smoke."
  exit 0
fi

python data_prep.py                       2>&1 | tee outputs/data_prep.log
python fine_tune.py                       2>&1 | tee outputs/fine_tune.log
python monitor_training_loss.py           2>&1 | tee outputs/monitor.log
python merge_model.py                     2>&1 | tee outputs/merge.log
python local_inference.py                 2>&1 | tee outputs/inference.log
python verify_merge.py                    2>&1 | tee outputs/verify.log || {
  echo "Verification gate failed. Read outputs/verification_report.md before evaluating."; exit 1; }
python evaluate_models.py                 2>&1 | tee outputs/evaluate.log

echo
echo "Pipeline complete. Download these before destroying the instance:"
echo "  comparison_results.csv  reports/  outputs/  data/validation_report.txt"
echo "  election-integrity-llama-adapter/ (adapter only, about 170 MB) if you want to keep the model"
