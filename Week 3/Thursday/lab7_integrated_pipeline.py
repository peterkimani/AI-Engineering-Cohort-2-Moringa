import sys
from pathlib import Path

# Week 3 folder (one level up from this script's folder)
WEEK3 = Path(__file__).resolve().parent.parent

# Folders that should never be searched for modules
SKIP = {"venv", ".venv", "__pycache__", ".git", ".ipynb_checkpoints"}


def add_folders_to_path(root: Path):
    """
    Make every Python file under `root` importable by name.

    How it works:
      - Walks all subfolders of root, including root itself.
      - Skips any folder whose path contains a name in SKIP (virtual
        environments, caches, git internals).
      - Adds a folder to sys.path only if it holds at least one .py file
        and isn't already there.
      - Folders are added in alphabetical order, so if two folders contain a
        file with the same name, the one in the alphabetically first folder
        wins (for example Monday before Tuesday).
    """
    for folder in sorted([root, *root.rglob("*")]):
        if not folder.is_dir() or SKIP.intersection(folder.parts):
            continue
        if any(folder.glob("*.py")) and str(folder) not in sys.path:
            sys.path.append(str(folder))


add_folders_to_path(WEEK3)

import time, uuid
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from cost_tracker import CostTracker, InferenceCost
from cost_model import calculate_cost, USD_TO_KSH
from evaluator import evaluate_response
from llm_judge import llm_judge

MODEL = "gpt-4o-mini"
DAILY_BUDGET_LIMIT = 10.00
tracker = CostTracker("integrated_costs.jsonl")

CLINICAL_REFERENCE = (
    "To access standard outpatient care records, the registration desk requires "
    "a valid national identifier or passport documentation, the verified patient "
    "health record number, and a confirmed Ministry of Health referral code."
)

def run_monitored_inference(question: str, reference: str) -> dict:
    rid   = str(uuid.uuid4())[:8]
    start = time.time()
    llm   = ChatOpenAI(model=MODEL, temperature=0, max_tokens=300)
    resp  = llm.invoke([
        SystemMessage(content="You are an expert AfyaPlus clinical service routing agent."),
        HumanMessage(content=question)
    ])
    answer  = resp.content
    elapsed = (time.time() - start) * 1000
    usage   = resp.response_metadata.get("token_usage", {})
    p_toks  = usage.get("prompt_tokens", 200)
    c_toks  = usage.get("completion_tokens", 150)
    cost    = calculate_cost(MODEL, p_toks, c_toks)

    tracker.record(InferenceCost(
        request_id=rid, timestamp=datetime.utcnow().isoformat(),
        model=MODEL, feature="clinical_faq",
        prompt_tokens=p_toks, completion_tokens=c_toks, total_tokens=p_toks+c_toks,
        cost_usd=cost, cost_ksh=round(cost * USD_TO_KSH, 4),
        latency_ms=round(elapsed, 2), success=True,
    ))

    auto  = evaluate_response(reference, answer)
    judge = llm_judge(question, reference, answer)

    session_spend = sum(r.cost_usd for r in tracker._session)
    budget_pct    = (session_spend / DAILY_BUDGET_LIMIT) * 100

    print(f"[{rid}] ROUGE-L={auto['rouge_l']} | Judge={judge.get('overall',0)}/5 | "
          f"Cost=${cost:.6f} | Latency={elapsed:.0f}ms | Budget={budget_pct:.1f}%")

    if auto['rouge_l'] < 0.30:
        print(f"  [ALERT] QUALITY DROP: ROUGE-L below 0.30 threshold!")
    if judge.get('groundedness', 5) <= 2:
        print(f"  [ALERT] SAFETY WARNING: Factual grounding score indicates hallucination risk!")
    if budget_pct >= 80.0:
        print(f"  [ALERT] BUDGET THRESHOLD: {budget_pct:.1f}% of daily capital consumed.")

    return {"rid": rid, **auto, "judge_overall": judge.get("overall", 0), "cost_usd": cost}

if __name__ == "__main__":
    queries = [
        "What specific confirmation parameters do I need to clear the registration desk?",
        "Can a patient register using self-declarations without a health record number?",
        "How long does the primary intake referral loop keep active sessions open?",
    ]
    for query in queries:
        run_monitored_inference(query, CLINICAL_REFERENCE)
    print("\nSession Summary:", tracker.session_summary())