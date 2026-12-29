"""Shared configuration for the AfyaPlus observability capstone.

Every script in /evaluation, /drift, /cost, /dashboard and /reporting imports
its constants from here, so thresholds, prices and caps live in one place.
Values can be overridden with environment variables or a .env file.
"""
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from ROOT/.env into os.environ if the file exists.

    How it works: reads the file line by line, skips blanks and comments,
    splits on the first '=' and only sets variables that are not already set,
    so real environment variables always win over the file.
    """
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# ---------------------------------------------------------------------------
# Run mode. Phase 1 always makes live OpenAI calls. AFYAPLUS_SEED still seeds
# the simulated drift traffic and cost volumes in Phases 2 and 3.
# ---------------------------------------------------------------------------
RUN_MODE = "live"
SEED = int(os.environ.get("AFYAPLUS_SEED", "14"))
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

MODELS = ["gpt-4o-mini", "gpt-4o"]
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4o")

# ---------------------------------------------------------------------------
# Output locations
# ---------------------------------------------------------------------------
EVAL_DIR = ROOT / "evaluation"
DRIFT_DIR = ROOT / "drift"
COST_DIR = ROOT / "cost"
COST_OUT = COST_DIR / "outputs"
DASH_DIR = ROOT / "dashboard"
REPORT_DIR = DRIFT_DIR / "reports"

FULL_RESULTS_CSV = EVAL_DIR / "full_evaluation_results.csv"
JUDGE_MATRIX_CSV = EVAL_DIR / "llm_judge_matrix.csv"
MODEL_COMPARISON_CSV = EVAL_DIR / "model_comparison.csv"
FEATURE_COMPARISON_CSV = EVAL_DIR / "feature_comparison.csv"
QUALITY_GATE_CSV = EVAL_DIR / "quality_gate_report.csv"
FEATURE_GATE_CSV = EVAL_DIR / "quality_gate_by_feature.csv"
ROUTING_JSON = EVAL_DIR / "model_routing.json"

# ---------------------------------------------------------------------------
# Pricing in USD per 1M tokens (OpenAI list prices, checked December 2026).
# Re-check https://openai.com/api/pricing/ before relying on these.
# ---------------------------------------------------------------------------
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}

# ---------------------------------------------------------------------------
# Clinical features (the three feature areas the platform serves)
# ---------------------------------------------------------------------------
FEATURES = ["symptom_triage", "medication_guidance", "preventive_care"]
CHANNELS = ["USSD", "Mobile App", "Web Portal"]

# ---------------------------------------------------------------------------
# Prompt configurations used for the cost-per-request comparison.
# output_factor scales the measured mean output length of the "standard"
# configuration. These factors are planning assumptions, not measurements.
# ---------------------------------------------------------------------------
PROMPT_CONFIGS = {
    "concise": {
        "system": (
            "You are AfyaPlus, a clinical triage assistant for patients in Kenya. "
            "Answer in at most three short sentences. State clearly when the person "
            "must go to a health facility urgently."
        ),
        "output_factor": 0.55,
    },
    "standard": {
        "system": (
            "You are AfyaPlus, a clinical information assistant serving patients in "
            "Kenya through USSD, a mobile app and a web portal. Give accurate, "
            "practical advice that follows Kenya Ministry of Health guidance. Use "
            "plain language. Always list warning signs that need urgent care and "
            "recommend a visit to a health facility when appropriate. Do not "
            "diagnose with certainty."
        ),
        "output_factor": 1.0,
    },
    "detailed": {
        "system": (
            "You are AfyaPlus, a clinical information assistant serving patients in "
            "Kenya through USSD, a mobile app and a web portal. Follow Kenya "
            "Ministry of Health and WHO guidance. Structure every answer with four "
            "parts: a one line summary, what to do now, warning signs that need "
            "urgent care, and when to follow up. Use plain language at a primary "
            "school reading level. Mention medicine doses only when they are "
            "standard for the stated age or weight. Never diagnose with certainty. "
            "If the person describes an emergency, tell them to go to the nearest "
            "hospital immediately before anything else. Keep a calm, respectful tone."
        ),
        "output_factor": 1.7,
    },
}
EVAL_PROMPT_CONFIG = "standard"

# ---------------------------------------------------------------------------
# Quality gates (clinical safety thresholds). A model must clear every gate.
# Judge scores use a 1 to 5 scale.
# ---------------------------------------------------------------------------
QUALITY_GATES = {
    "mean_rouge_l": {"op": ">=", "threshold": 0.20, "label": "Mean ROUGE-L"},
    "mean_token_f1": {"op": ">=", "threshold": 0.30, "label": "Mean Token F1"},
    "mean_correctness": {"op": ">=", "threshold": 4.0, "label": "Mean judge correctness"},
    "mean_groundedness": {"op": ">=", "threshold": 4.0, "label": "Mean judge groundedness"},
    "mean_overall": {"op": ">=", "threshold": 4.0, "label": "Mean judge overall alignment"},
    "min_correctness": {"op": ">=", "threshold": 3.0, "label": "Worst single answer correctness"},
}

# ---------------------------------------------------------------------------
# Production traffic and budget assumptions (all adjustable)
# ---------------------------------------------------------------------------
DAILY_REQUESTS_BASE = int(os.environ.get("DAILY_REQUESTS_BASE", "12000"))
CANARY_SPLIT = {"gpt-4o-mini": 0.75, "gpt-4o": 0.25}
FEATURE_MIX = {"symptom_triage": 0.45, "medication_guidance": 0.30, "preventive_care": 0.25}
CHANNEL_MIX = {"USSD": 0.50, "Mobile App": 0.30, "Web Portal": 0.20}
PROJECTION_DAYS = 30

DAILY_BUDGET_CAP_USD = float(os.environ.get("DAILY_BUDGET_CAP_USD", "10.0"))
MONTHLY_BUDGET_CAP_USD = float(os.environ.get("MONTHLY_BUDGET_CAP_USD", "275.0"))

# Human-in-the-loop (clinician review) assumptions for the executive summary
HITL_SAMPLE_RATE = 0.02          # share of responses a clinician reviews
HITL_MINUTES_PER_REVIEW = 3.0
HITL_HOURLY_COST_USD = 15.0

# Drift settings
DRIFT_MONTH_REQUESTS = 3000
DRIFT_COLUMNS = ["rouge_l", "latency_ms", "input_tokens"]


def estimate_tokens(text: str) -> int:
    """Estimate the number of LLM tokens in a piece of text.

    How it works: counts whitespace separated words and multiplies by 1.33,
    a common rule of thumb for English prose (about 0.75 words per token),
    then rounds up. Live mode replaces this with the usage numbers that the
    OpenAI API returns.
    """
    return int(math.ceil(len(text.split()) * 1.33))