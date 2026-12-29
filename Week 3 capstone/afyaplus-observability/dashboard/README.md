# AfyaPlus dashboard

FastAPI console with four sections: System Health, Feature Quality Matrix, Drift Vector Status and Budget Capital Utilisation.

## Launch

Run the pipeline first (see the main README) so the dashboard has data, then from the repository root:

    uvicorn dashboard.app:app --host 0.0.0.0 --port 8000

Open http://localhost:8000 . The page refreshes itself every 30 seconds.

## Endpoints

| Path | Purpose |
| --- | --- |
| / | The dashboard web page |
| /api/summary | Same data as JSON |
| /metrics | Prometheus exposition format |
| /health | Liveness check for the dashboard |

## Service health

By default the six platform services report simulated status (UP) with simulated exception counts, and the dashboard itself is probed for real. To probe real services set SERVICE_URLS to a JSON object of health check URLs:

    SERVICE_URLS='{"mobile-api":"http://mobile-api:8080/health"}' uvicorn dashboard.app:app --port 8000

To demonstrate a DOWN state: `SIMULATE_DOWN=ussd-gateway uvicorn dashboard.app:app --port 8000`

## Prometheus scrape config

    scrape_configs:
      - job_name: afyaplus-dashboard
        scrape_interval: 15s
        static_configs:
          - targets: ["localhost:8000"]

Main metric families: afyaplus_service_up, afyaplus_exceptions_total, afyaplus_feature_quality_score, afyaplus_feature_gate_pass, afyaplus_feature_routed_model, afyaplus_drift_score, afyaplus_drift_detected, afyaplus_budget_spend_usd, afyaplus_budget_cap_usd, afyaplus_budget_utilisation_ratio, afyaplus_budget_forecast_month_end_usd, plus request counters and a latency histogram for the dashboard itself.

## Grafana

Add Prometheus as a data source, then chart for example `afyaplus_budget_utilisation_ratio`, `afyaplus_drift_score` and `afyaplus_feature_quality_score`.
