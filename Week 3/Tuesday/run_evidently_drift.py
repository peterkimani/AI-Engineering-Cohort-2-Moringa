import pandas as pd
from evidently.report import Report                       # container that runs metrics and builds the report
from evidently.metric_preset import DataDriftPreset       # ready-made bundle: drift test on every column
from evidently.metrics import ColumnDriftMetric, DatasetDriftMetric  # single-column and whole-dataset drift metrics

# Load the two CSVs produced by the data generation script.
# reference = pre-deployment baseline, production = data from 3 months later.
reference_df = pd.read_csv("reference_data.csv")
production_df = pd.read_csv("production_data.csv")

# ---------------------------------------------------------------------------
# REPORT 1: DATASET-LEVEL OVERVIEW
# Answers "has the data as a whole drifted?"
# ---------------------------------------------------------------------------
# DatasetDriftMetric: counts how many columns drifted and flags the dataset as
#   drifted if the share of drifted columns passes a threshold (default 0.5).
# DataDriftPreset: runs a drift test on every column and adds distribution plots.
overview_report = Report(metrics=[DatasetDriftMetric(), DataDriftPreset()])

# reference_data is the baseline; current_data is what we test against it.
overview_report.run(reference_data=reference_df, current_data=production_df)

# Write an interactive HTML report that can be opened in a browser.
overview_report.save_html("drift_report_overview.html")
print("Saved: drift_report_overview.html")

# ---------------------------------------------------------------------------
# REPORT 2: TARGETED COLUMN-LEVEL CHECK
# Answers "which specific columns drifted?" for the four numeric fields.
# The free-text "question" column is left out on purpose.
# ---------------------------------------------------------------------------
targeted = Report(metrics=[
    ColumnDriftMetric(column_name="input_length"),   # input drift: question word count
    ColumnDriftMetric(column_name="rouge_l"),        # output quality
    ColumnDriftMetric(column_name="latency_ms"),     # speed
    ColumnDriftMetric(column_name="token_count"),    # response size / cost
])
targeted.run(reference_data=reference_df, current_data=production_df)
targeted.save_html("drift_report_targeted.html")

# ---------------------------------------------------------------------------
# MACHINE-READABLE OUTPUT FOR ALERTING
# ---------------------------------------------------------------------------
# as_dict() returns the same results as a nested dictionary, so code can act on
# them (print, send an alert, fail a CI job) without opening the HTML.
results = targeted.as_dict()
for m in results["metrics"]:
    r = m.get("result", {})
    # Only column drift results contain the "drift_detected" key
    if "drift_detected" in r:
        col     = r.get("column_name", "unknown")
        drifted = r["drift_detected"]                 # True if the test crossed its threshold
        # FIX: Evidently stores the test result under "drift_score", not
        # "p_value". The original line always printed "N/A".
        score   = r.get("drift_score", "N/A")
        test    = r.get("stattest_name", "unknown test")
        status  = "DRIFT DETECTED" if drifted else "No drift"
        print(f"  {col:<20}: {status}  ({test}, score={score})")