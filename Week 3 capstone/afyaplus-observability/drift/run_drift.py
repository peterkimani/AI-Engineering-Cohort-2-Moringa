"""Phase 2: statistical drift detection with Evidently AI.

Simulates three months of traffic, compares each month with the baseline and writes:
  reports/month_1_drift_report.html  (and month_2, month_3)  interactive Evidently reports
  drift_trend_table.csv   monthly means of ROUGE-L, latency_ms and input_tokens plus drift scores
  drift_alerts.jsonl      machine readable alert log, one JSON object per drifted month and column
  first_drift_alerts.json the exact month and column that first drifted
  drift_current_month.json  drift vector table for the latest month (read by the dashboard)

Run from the repository root:  python drift/run_drift.py
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Evidently changed its API in version 0.7. Use the new one if it is installed,
# otherwise fall back to the older evidently.report API (0.4 to 0.6). Both give the
# same drift scores and the same kind of interactive HTML report.
try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
    EVIDENTLY_API = "new"
except ImportError:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    EVIDENTLY_API = "legacy"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from simulate_traffic import SCENARIO, simulate_all  # noqa: E402

NUM_METHOD, THRESHOLD = "wasserstein", 0.1


def _scores_new_api(reference: pd.DataFrame, current: pd.DataFrame, html_path: str) -> dict:
    """Run the drift report with the Evidently 0.7+ API and return {column: drift score}.

    How it works: Report([DataDriftPreset(...)]).run() returns a snapshot. The
    snapshot is saved as HTML, then each ValueDrift(column=...) metric in
    snapshot.dict() holds that column's normalised Wasserstein distance.
    """
    preset = DataDriftPreset(columns=list(reference.columns), num_method=NUM_METHOD, threshold=THRESHOLD)
    snapshot = Report([preset]).run(current_data=current, reference_data=reference)
    snapshot.save_html(html_path)
    scores = {}
    for metric in snapshot.dict()["metrics"]:
        match = re.match(r"ValueDrift\(column=([^,]+),", metric["metric_name"])
        if match:
            scores[match.group(1)] = float(metric["value"])
    return scores


def _scores_legacy_api(reference: pd.DataFrame, current: pd.DataFrame, html_path: str) -> dict:
    """Run the drift report with the Evidently 0.4 to 0.6 API and return {column: drift score}.

    How it works: Report(metrics=[DataDriftPreset(...)]) is run in place, saved as
    HTML, then report.as_dict() is searched for the DataDriftTable metric, whose
    result["drift_by_columns"][column]["drift_score"] is the normalised Wasserstein
    distance for that column.
    """
    preset = DataDriftPreset(columns=list(reference.columns), num_stattest=NUM_METHOD,
                             num_stattest_threshold=THRESHOLD)
    report = Report(metrics=[preset])
    report.run(reference_data=reference, current_data=current)
    report.save_html(html_path)
    for metric in report.as_dict()["metrics"]:
        by_col = metric.get("result", {}).get("drift_by_columns")
        if by_col:
            return {col: float(v["drift_score"]) for col, v in by_col.items()}
    raise RuntimeError("Evidently report did not contain a DataDriftTable result")


def run_month_report(reference: pd.DataFrame, current: pd.DataFrame, month_no: int) -> list:
    """Run an Evidently data drift report for one month and save its HTML.

    How it works: runs DataDriftPreset over the three watched columns with the
    normalised Wasserstein distance and threshold 0.1 (a column drifts when its
    distribution has moved by 0.1 baseline standard deviations or more), using
    whichever Evidently API is installed. Saves the interactive HTML, then builds
    one dict per column with its score, drift flag and baseline and current means.
    """
    cols = config.DRIFT_COLUMNS
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = str(config.REPORT_DIR / f"month_{month_no}_drift_report.html")
    scores = (_scores_new_api if EVIDENTLY_API == "new" else _scores_legacy_api)(reference[cols], current[cols], html_path)

    rows = []
    for col in cols:
        score = scores[col]
        rows.append({
            "column": col, "stattest": f"normalised {NUM_METHOD} distance", "drift_score": round(score, 4),
            "threshold": THRESHOLD, "drift_detected": bool(score >= THRESHOLD),
            "baseline_mean": round(float(reference[col].mean()), 4),
            "current_mean": round(float(current[col].mean()), 4),
        })
    return rows


def main() -> None:
    """Simulate traffic, run the three monthly reports and write the trend table and alerts.

    How it works: for months 1 to 3 it collects the per column drift rows, builds the
    trend table (monthly means plus a drifted flag per column), writes one alert per
    drifted month and column, marks the first month each column drifted, and stores
    the final month's drift vector for the dashboard.
    """
    print(f"Evidently API: {EVIDENTLY_API}")
    frames = simulate_all()
    reference = frames[0]
    trend, alerts, seen = [], [], set()
    last_rows = []
    for month in (1, 2, 3):
        label = SCENARIO[month]["label"]
        rows = run_month_report(reference, frames[month], month)
        last_rows = rows
        by_col = {r["column"]: r for r in rows}
        entry = {"month": label, "requests": len(frames[month]),
                 "mean_rouge_l": round(frames[month]["rouge_l"].mean(), 4),
                 "mean_latency_ms": round(frames[month]["latency_ms"].mean(), 1),
                 "mean_input_tokens": round(frames[month]["input_tokens"].mean(), 1)}
        for col in config.DRIFT_COLUMNS:
            entry[f"{col}_drift_score"] = by_col[col]["drift_score"]
            entry[f"{col}_drifted"] = by_col[col]["drift_detected"]
        entry["drifted_columns"] = sum(by_col[c]["drift_detected"] for c in config.DRIFT_COLUMNS)
        trend.append(entry)
        for r in rows:
            if not r["drift_detected"]:
                continue
            first = r["column"] not in seen
            seen.add(r["column"])
            pct = (r["current_mean"] - r["baseline_mean"]) / r["baseline_mean"] * 100
            alerts.append({
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "alert_type": "data_drift", "severity": "critical" if first else "warning",
                "month": label, "column": r["column"], "first_detected": first,
                "drift_score": r["drift_score"], "threshold": r["threshold"], "stattest": r["stattest"],
                "baseline_mean": r["baseline_mean"], "current_mean": r["current_mean"],
                "pct_change_vs_baseline": round(pct, 1), "run_mode": config.RUN_MODE,
                "report": f"drift/reports/month_{month}_drift_report.html",
            })
        print(f"{label}: drifted columns = {[c for c in config.DRIFT_COLUMNS if by_col[c]['drift_detected']]}")

    trend_df = pd.DataFrame(trend)
    trend_df.insert(0, "baseline_mean_rouge_l", round(reference["rouge_l"].mean(), 4))
    trend_df.to_csv(config.DRIFT_DIR / "drift_trend_table.csv", index=False)
    with open(config.DRIFT_DIR / "drift_alerts.jsonl", "w") as fh:
        for a in alerts:
            fh.write(json.dumps(a) + "\n")

    firsts = [a for a in alerts if a["first_detected"]]
    summary = {"run_mode": config.RUN_MODE,
               "first_drift_overall": min(firsts, key=lambda a: a["month"]) if firsts else None,
               "first_drift_by_column": {a["column"]: a["month"] for a in firsts}}
    (config.DRIFT_DIR / "first_drift_alerts.json").write_text(json.dumps(summary, indent=2))
    (config.DRIFT_DIR / "drift_current_month.json").write_text(json.dumps(
        {"month": SCENARIO[3]["label"], "run_mode": config.RUN_MODE,
         "drifted_share": sum(r["drift_detected"] for r in last_rows) / len(last_rows), "columns": last_rows}, indent=2))

    print("\nDrift trend table:\n", trend_df[["month", "mean_rouge_l", "mean_latency_ms", "mean_input_tokens",
                                                "drifted_columns"]].to_string(index=False))
    print("\nFirst drift by column:", summary["first_drift_by_column"])


if __name__ == "__main__":
    main()
