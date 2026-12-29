import pandas as pd
import json
from datetime import datetime, timezone
from evidently.report import Report
from evidently.metrics import DatasetDriftMetric, ColumnDriftMetric


def run_drift_check(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """
    Compare production data against a reference dataset and report which
    monitored columns have drifted.

    How it works:
      - Builds an Evidently report with one dataset-level drift metric plus a
        per-column drift metric for each monitored column.
      - For each column, Evidently picks a statistical test based on the column
        type and sample size (for example Kolmogorov-Smirnov for numeric
        columns) and compares the reference and current distributions.
      - A column is flagged as drifted when the test result crosses the
        threshold (for p-value based tests, p < 0.05 by default).
      - Each alert stores the drift score and the name of the test that produced
        it, because the score is a p-value for some tests (smaller means more
        drift) and a distance for others (larger means more drift).

    Args:
        reference: baseline data the model was validated on.
        current:   recent production data to check against the baseline.

    Returns:
        dict with keys: timestamp (UTC ISO string), drift_alerts (list of
        {column, drift_score, stattest}), alert_count (int), needs_action (bool).
    """
    # Dataset-level drift summary, plus one drift metric per monitored column.
    # These columns track input size, output quality (ROUGE-L), speed, and
    # token usage, which are common signals of LLM behavior changing in production.
    metrics = [DatasetDriftMetric()] + [
        ColumnDriftMetric(c) for c in ["input_length", "rouge_l", "latency_ms", "token_count"]
    ]

    # Build the report and run all metrics on the reference vs current data
    report = Report(metrics=metrics)
    report.run(reference_data=reference, current_data=current)

    # Convert the report to a plain dict so results can be read programmatically
    raw = report.as_dict()

    # Collect every metric that reports drift
    alerts = []
    for m in raw["metrics"]:
        r = m.get("result", {})  # .get avoids a KeyError if a metric has no result
        if r.get("drift_detected"):
            alerts.append({
                "column":      r.get("column_name"),
                "drift_score": r.get("drift_score"),    # p-value or distance, depending on the test
                "stattest":    r.get("stattest_name"),  # which test produced the score
            })

    # Package the findings; needs_action is True if at least one alert fired
    return {
        "timestamp":    datetime.now(timezone.utc).isoformat(),  # timezone-aware UTC (utcnow is deprecated)
        "drift_alerts": alerts,
        "alert_count":  len(alerts),
        "needs_action": len(alerts) > 0,
    }


def send_alert(alert_report: dict):
    """
    Print a drift summary to the console and log it to disk when action is needed.

    How it works:
      - If no drift was found, prints an all-clear line and returns without
        writing anything.
      - Otherwise prints the alert count and one line per drifted column with its
        drift score (5 decimal places) and the statistical test used. A missing
        score is shown as N/A instead of raising an error.
      - Appends the full report as one JSON line to drift_alerts.jsonl, giving
        an append-only history that is easy to parse later.

    Args:
        alert_report: the dict returned by run_drift_check.
    """
    # Nothing drifted: report that and skip the log file
    if not alert_report["needs_action"]:
        print(f"[{alert_report['timestamp']}] All metrics nominal.")
        return

    # Drift found: show a headline and per-column details
    print(f"[{alert_report['timestamp']}] DRIFT ALERT - {alert_report['alert_count']} columns affected!")
    for a in alert_report["drift_alerts"]:
        score = a["drift_score"]
        # Format only when a score exists, since the format spec fails on None
        score_txt = f"{score:.5f}" if score is not None else "N/A"
        print(f"  {a['column']:20s}  score={score_txt}  test={a['stattest']}")

    # Persist the alert in JSON Lines format (one JSON object per line)
    with open("drift_alerts.jsonl", "a") as f:
        f.write(json.dumps(alert_report) + "\n")


if __name__ == "__main__":
    # Load the baseline and the latest production snapshot
    ref  = pd.read_csv("reference_data.csv")
    prod = pd.read_csv("production_data.csv")

    # Run the drift checks, then print and log any alerts
    alert = run_drift_check(ref, prod)
    send_alert(alert)