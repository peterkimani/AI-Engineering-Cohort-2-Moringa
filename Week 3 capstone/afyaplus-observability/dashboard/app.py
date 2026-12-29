"""Phase 4: AfyaPlus executive observability dashboard (FastAPI).

Serves a web page with four sections (System Health, Feature Quality Matrix,
Drift Vector Status, Budget Capital Utilisation) plus:
  GET /api/summary   the same data as JSON
  GET /metrics       Prometheus exposition format for scraping
  GET /health        liveness probe for the dashboard itself

Data comes from the files written by Phases 1 to 3. Run the pipeline first.
Launch from the repository root:  uvicorn dashboard.app:app --port 8000
"""
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

app = FastAPI(title="AfyaPlus Observability Dashboard")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))

SERVICES = ["ussd-gateway", "mobile-api", "web-portal", "triage-llm-router", "evaluation-worker", "drift-monitor"]
START_TIME = time.time()

# ------------------------------------------------------------------ Prometheus
REGISTRY = CollectorRegistry()
HTTP_REQUESTS = Counter("afyaplus_dashboard_http_requests_total", "Dashboard HTTP requests",
                        ["path", "method", "status"], registry=REGISTRY)
HTTP_LATENCY = Histogram("afyaplus_dashboard_request_seconds", "Dashboard request latency in seconds",
                         ["path"], registry=REGISTRY)
EXCEPTIONS = Counter("afyaplus_exceptions_total", "Exceptions recorded per service", ["service"], registry=REGISTRY)
SERVICE_UP = Gauge("afyaplus_service_up", "1 if the service is UP, 0 if DOWN", ["service"], registry=REGISTRY)
QUALITY = Gauge("afyaplus_feature_quality_score", "Judge score (1 to 5) per feature, model and dimension",
                ["feature", "model", "dimension"], registry=REGISTRY)
GATE = Gauge("afyaplus_feature_gate_pass", "1 if the model clears the quality gate for the feature",
             ["feature", "model"], registry=REGISTRY)
ROUTED = Gauge("afyaplus_feature_routed_model", "1 for the model currently routed to each feature",
               ["feature", "model"], registry=REGISTRY)
DRIFT_SCORE = Gauge("afyaplus_drift_score", "Normalised Wasserstein drift score for the current month",
                    ["column"], registry=REGISTRY)
DRIFT_FLAG = Gauge("afyaplus_drift_detected", "1 if the column has drifted this month", ["column"], registry=REGISTRY)
DRIFT_SHARE = Gauge("afyaplus_drift_share", "Share of monitored columns that drifted", registry=REGISTRY)
BUDGET_SPEND = Gauge("afyaplus_budget_spend_usd", "Spend in USD for the window", ["window"], registry=REGISTRY)
BUDGET_CAP = Gauge("afyaplus_budget_cap_usd", "Budget cap in USD for the window", ["window"], registry=REGISTRY)
BUDGET_UTIL = Gauge("afyaplus_budget_utilisation_ratio", "Spend divided by cap for the window", ["window"], registry=REGISTRY)
BUDGET_FORECAST = Gauge("afyaplus_budget_forecast_month_end_usd", "Forecast month end spend in USD", registry=REGISTRY)
UPTIME = Gauge("afyaplus_dashboard_uptime_seconds", "Seconds since the dashboard started", registry=REGISTRY)

_exception_baseline_loaded = False
_exception_counts = {s: 0 for s in SERVICES + ["dashboard"]}


def _seed_exception_counts() -> None:
    """Load simulated starting exception counts once.

    How it works: draws a small Poisson like integer per service from a seeded
    generator (higher for the LLM router) and adds it to the Prometheus counter and
    the in memory tally. Real deployments would replace this with counts scraped
    from each service. The counts are labelled as simulated on the page.
    """
    global _exception_baseline_loaded
    if _exception_baseline_loaded:
        return
    rng = random.Random(config.SEED)
    for s in SERVICES:
        n = rng.randint(0, 3) + (rng.randint(4, 9) if s == "triage-llm-router" else 0)
        EXCEPTIONS.labels(service=s).inc(n)
        _exception_counts[s] += n
    EXCEPTIONS.labels(service="dashboard").inc(0)
    _exception_baseline_loaded = True


def record_exception(service: str) -> None:
    """Add one exception to the Prometheus counter and the in memory tally for a service."""
    EXCEPTIONS.labels(service=service).inc()
    _exception_counts[service] = _exception_counts.get(service, 0) + 1


# ---------------------------------------------------------------- data loading
def _read_json(path: Path):
    """Return parsed JSON from a path, or None if the file does not exist."""
    return json.loads(path.read_text()) if path.exists() else None


def probe_services() -> list:
    """Return UP/DOWN status and exception counts for every service.

    How it works: if the SERVICE_URLS environment variable (a JSON object of
    service name to health URL) names a service, it is probed with an HTTP GET (2
    second timeout, 200 means UP). Otherwise the status is simulated: UP unless the
    service is listed in SIMULATE_DOWN (comma separated). The dashboard itself is
    always probed as UP because it is answering the request.
    """
    urls = json.loads(os.environ.get("SERVICE_URLS", "{}"))
    down = {s.strip() for s in os.environ.get("SIMULATE_DOWN", "").split(",") if s.strip()}
    out = []
    for s in SERVICES:
        if s in urls:
            try:
                with urllib.request.urlopen(urls[s], timeout=2) as resp:
                    up, source = resp.status == 200, "live probe"
            except Exception:
                up, source = False, "live probe"
                record_exception(s)
        else:
            up, source = s not in down, "simulated"
        out.append({"service": s, "up": up, "status": "UP" if up else "DOWN", "source": source,
                    "exceptions": _exception_counts.get(s, 0)})
    out.append({"service": "dashboard", "up": True, "status": "UP", "source": "self",
                "exceptions": _exception_counts.get("dashboard", 0)})
    return out


def load_quality() -> list:
    """Build the Feature Quality Matrix rows from Phase 1 outputs.

    How it works: for each feature takes the routed model from model_routing.json,
    looks up that model's mean judge overall score and correctness in
    feature_comparison.csv and its gate verdict in quality_gate_by_feature.csv, and
    also lists each model's overall score and gate result side by side.
    """
    routing = _read_json(config.ROUTING_JSON)
    if routing is None or not config.FEATURE_COMPARISON_CSV.exists():
        return []
    comp = pd.read_csv(config.FEATURE_COMPARISON_CSV).set_index(["feature", "model"])
    gates = pd.read_csv(config.FEATURE_GATE_CSV).set_index(["feature", "model"])
    rows = []
    for feature in config.FEATURES:
        r = routing["features"][feature]
        routed = r["model"]
        per_model = {m: {"overall": float(comp.loc[(feature, m), "judge_overall_alignment"]),
                         "correctness": float(comp.loc[(feature, m), "judge_correctness"]),
                         "rouge_l": float(comp.loc[(feature, m), "rouge_l"]),
                         "gate": gates.loc[(feature, m), "feature_gate"]} for m in config.MODELS}
        rows.append({"feature": feature, "routed_model": routed, "status": r["status"],
                     "overall": per_model[routed]["overall"], "correctness": per_model[routed]["correctness"],
                     "gate": per_model[routed]["gate"], "per_model": per_model})
    return rows


def load_drift() -> dict:
    """Load the current month drift vector table from Phase 2, or an empty stub."""
    d = _read_json(config.DRIFT_DIR / "drift_current_month.json")
    if not d:
        return {"month": "n/a", "columns": [], "drifted_share": 0.0, "first": {}}
    for c in d["columns"]:
        c["pct_change"] = round((c["current_mean"] - c["baseline_mean"]) / c["baseline_mean"] * 100, 1)
    first = _read_json(config.DRIFT_DIR / "first_drift_alerts.json") or {}
    d["first"] = first.get("first_drift_by_column", {})
    return d


def load_budget() -> dict:
    """Load budget utilisation from Phase 3 and add percentages and bar colours.

    How it works: utilisation percent = spend / cap * 100 for today against the
    daily cap, month to date against the monthly cap, and the forecast month end
    against the monthly cap. Colour is green below 70 percent, amber from 70 to
    under 100, red at 100 or more.
    """
    b = _read_json(config.COST_OUT / "budget_state.json")
    if not b:
        return {}

    def bar(spend, cap):
        """Return spend, cap, percent used and a colour class for one progress bar."""
        pct = spend / cap * 100
        return {"spend": spend, "cap": cap, "pct": round(pct, 1), "width": min(pct, 100),
                "level": "red" if pct >= 100 else ("amber" if pct >= 70 else "green")}
    b["daily"] = bar(b["today_spend_usd"], b["daily_cap_usd"])
    b["monthly"] = bar(b["mtd_spend_usd"], b["monthly_cap_usd"])
    b["forecast"] = bar(b["forecast_month_end_usd"], b["monthly_cap_usd"])
    return b


def build_summary() -> dict:
    """Assemble all four dashboard sections into one dictionary."""
    _seed_exception_counts()
    services = probe_services()
    return {"run_mode": config.RUN_MODE, "services": services,
            "services_up": sum(s["up"] for s in services), "services_total": len(services),
            "quality": load_quality(), "drift": load_drift(), "budget": load_budget(),
            "uptime_s": int(time.time() - START_TIME)}


def refresh_metrics(summary: dict) -> None:
    """Copy the latest summary into the Prometheus gauges.

    How it works: sets service up flags, per model judge scores and gate flags,
    routed model flags, drift scores and flags, and spend, cap and utilisation
    ratio (spend / cap) per budget window. Called on every /metrics scrape so the
    values are current.
    """
    for s in summary["services"]:
        SERVICE_UP.labels(service=s["service"]).set(1 if s["up"] else 0)
    for row in summary["quality"]:
        for model, vals in row["per_model"].items():
            QUALITY.labels(feature=row["feature"], model=model, dimension="overall_alignment").set(vals["overall"])
            QUALITY.labels(feature=row["feature"], model=model, dimension="correctness").set(vals["correctness"])
            GATE.labels(feature=row["feature"], model=model).set(1 if vals["gate"] == "PASS" else 0)
            ROUTED.labels(feature=row["feature"], model=model).set(1 if model == row["routed_model"] else 0)
    for c in summary["drift"]["columns"]:
        DRIFT_SCORE.labels(column=c["column"]).set(c["drift_score"])
        DRIFT_FLAG.labels(column=c["column"]).set(1 if c["drift_detected"] else 0)
    DRIFT_SHARE.set(summary["drift"]["drifted_share"])
    b = summary["budget"]
    if b:
        for window, key in (("daily", "daily"), ("monthly", "monthly")):
            BUDGET_SPEND.labels(window=window).set(b[key]["spend"])
            BUDGET_CAP.labels(window=window).set(b[key]["cap"])
            BUDGET_UTIL.labels(window=window).set(b[key]["spend"] / b[key]["cap"])
        BUDGET_FORECAST.set(b["forecast_month_end_usd"])
    UPTIME.set(time.time() - START_TIME)


# ------------------------------------------------------------------- routes
@app.middleware("http")
async def instrument(request: Request, call_next):
    """Count every request and time it for Prometheus; record unhandled exceptions.

    How it works: starts a timer, calls the route, then increments the request
    counter with the response status and observes the elapsed seconds. If the route
    raises, it counts an exception for the dashboard, logs status 500 and re-raises.
    """
    start = time.perf_counter()
    path = request.url.path
    try:
        response = await call_next(request)
    except Exception:
        record_exception("dashboard")
        HTTP_REQUESTS.labels(path=path, method=request.method, status="500").inc()
        raise
    HTTP_LATENCY.labels(path=path).observe(time.perf_counter() - start)
    HTTP_REQUESTS.labels(path=path, method=request.method, status=str(response.status_code)).inc()
    return response


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Render the dashboard page with the four data sections.

    How it works: renders index.html through the Jinja2 environment directly and
    wraps it in an HTMLResponse. This avoids TemplateResponse, whose argument order
    changed between Starlette versions (name first in older FastAPI, request first
    in newer), so the page works whichever FastAPI version is installed.
    """
    html = templates.env.get_template("index.html").render(s=build_summary(), refresh=30)
    return HTMLResponse(html)


@app.get("/api/summary")
def api_summary():
    """Return the same dashboard data as JSON."""
    return JSONResponse(build_summary())


@app.get("/metrics")
def metrics():
    """Expose Prometheus metrics in the text exposition format."""
    refresh_metrics(build_summary())
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health():
    """Liveness probe: returns status ok and the dashboard uptime in seconds."""
    return {"status": "ok", "uptime_s": int(time.time() - START_TIME)}