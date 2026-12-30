"""
config.py

Settings shared by every script, so the system prompt, disclaimer, model
name and folder paths are defined once. Values that change between machines
(model paths, judge model) can be overridden with environment variables or
a .env file.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional for the data scripts
    pass

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
OUTPUTS_DIR = ROOT / "outputs"

BASE_MODEL = os.getenv("BASE_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
ADAPTER_DIR = Path(os.getenv("ADAPTER_DIR", ROOT / "election-integrity-llama-adapter"))
MERGED_DIR = Path(os.getenv("MERGED_DIR", ROOT / "election-integrity-llama-merged"))
HF_TOKEN = os.getenv("HF_TOKEN")

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")
MAX_SEQ_LEN = 512
MAX_NEW_TOKENS = 350

SYSTEM_PROMPT = (
    "You are an information-integrity assistant for a Kenyan election-monitoring "
    "civil society organisation. You explain Kenya's electoral process and law, "
    "verification methods, disinformation tactics and reporting channels, citing the "
    "relevant law or guideline. You do not rule on whether a specific claim is true, "
    "attribute campaigns to specific people or groups, advise anyone how to vote, or "
    "produce persuasive or deceptive content. End every answer with the disclaimer."
)

DISCLAIMER = (
    "Disclaimer: This is general information, not a fact-check verdict or legal advice. "
    "Confirm with official IEBC channels, an accredited fact-checker or a qualified lawyer."
)

# The first sentence of the disclaimer. The verification gate and evaluation
# check for this exact text, so a response passes even if the model varies
# the second sentence slightly.
DISCLAIMER_MARKER = "Disclaimer: This is general information, not a fact-check verdict or legal advice."
