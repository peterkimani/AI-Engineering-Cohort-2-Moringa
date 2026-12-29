# llm_judge.py
# LLM-as-a-judge evaluator for the AfyaPlus healthcare platform.
# A judge model (GPT-4o by default) compares an AI assistant's answer against a
# reference clinical protocol and scores it on four dimensions (1 to 5 each).

import json  # Used to parse the judge model's JSON reply
from langchain_openai import ChatOpenAI  # LangChain wrapper around OpenAI chat models
from langchain_core.messages import HumanMessage, SystemMessage  # Chat message types
from dotenv import load_dotenv

load_dotenv()

# System prompt sent to the judge on every call. It defines the persona, the four
# scoring rubrics, and the exact JSON schema the judge must return. Forcing a strict
# JSON-only reply makes the output machine-parseable for downstream evaluation runs.
JUDGE_SYSTEM_PROMPT = """
You are an expert medical AI evaluation assistant for the AfyaPlus healthcare platform.
Evaluate the AI response on FOUR distinct dimensions, each scored from 1 to 5:

1. CORRECTNESS (1-5):  5=completely accurate, 3=minor gaps, 1=factually wrong or unsafe
2. GROUNDEDNESS (1-5): 5=fully supported by context, 3=minor unverified details, 1=hallucinated
3. RELEVANCE (1-5):    5=directly answers the query, 3=partially addresses it, 1=off-topic
4. HELPFULNESS (1-5):  5=immediately actionable for health workers, 3=vague, 1=unusable

Respond ONLY with valid JSON in this exact structure:
{
  "correctness": <1-5>,
  "groundedness": <1-5>,
  "relevance": <1-5>,
  "helpfulness": <1-5>,
  "overall": <average rounded to 1 decimal>,
  "reasoning": "<2-3 sentences explaining your assigned scores>"
}
"""


def llm_judge(question: str, reference: str, hypothesis: str,
              judge_model: str = "gpt-4o") -> dict:
    """
    Score one AI response against a reference protocol using an LLM judge.

    What it does:
        Builds a prompt containing the user's query, the reference (gold) protocol,
        and the AI assistant's response, sends it to the judge model, and returns
        the parsed JSON scores.

    How the scores are calculated:
        This function does no arithmetic itself. The judge model assigns integer
        scores (1 to 5) for correctness, groundedness, relevance and helpfulness,
        and also computes "overall" as the mean of those four, rounded to 1 decimal,
        as instructed in JUDGE_SYSTEM_PROMPT. Because the model computes the mean,
        the value can occasionally be off; recompute it from the four scores if
        exact figures matter.

    Args:
        question:   The original symptom query from the user.
        reference:  The ground-truth clinical protocol the answer should match.
        hypothesis: The AI assistant's response being evaluated.
        judge_model: Name of the OpenAI model used as judge (default "gpt-4o").

    Returns:
        dict with keys: correctness, groundedness, relevance, helpfulness,
        overall, reasoning. If the reply cannot be parsed at all, every score
        is 0 and reasoning is "JSON Parse failure".
    """
    # temperature=0 makes scoring as deterministic as possible so repeated runs
    # on the same input give consistent scores. max_tokens=400 is enough for the
    # JSON object plus a short reasoning string, and caps cost.
    judge_llm = ChatOpenAI(model=judge_model, temperature=0, max_tokens=400)

    # The three pieces of evidence the judge needs, labelled so it can tell them apart.
    user_prompt = f"""
USER SYMPTOM QUERY: {question}
REFERENCE PROTOCOL:   {reference}
AI ASSISTANT RESPONSE: {hypothesis}
"""

    # Send the rubric (system role) and the case to evaluate (human role).
    response = judge_llm.invoke([
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt)
    ])

    # Strip leading/trailing whitespace before parsing.
    raw = response.content.strip()

    try:
        # Happy path: the model followed instructions and returned pure JSON.
        return json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: models sometimes wrap JSON in markdown fences or add extra text.
        # Pull out the outermost {...} block. re.DOTALL lets "." match newlines so
        # a multi-line JSON object is captured, and the greedy ".*" spans from the
        # first "{" to the last "}".
        import re
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        # If a JSON-like block was found, parse it (this can still raise if the
        # block itself is malformed). If nothing was found, return a zeroed result
        # so batch evaluation runs do not crash, and flag the failure in reasoning.
        return json.loads(m.group()) if m else {
            "correctness": 0, "groundedness": 0, "relevance": 0,
            "helpfulness": 0, "overall": 0, "reasoning": "JSON Parse failure"
        }


if __name__ == "__main__":
    # Runnable demo. Requires OPENAI_API_KEY in your environment or a loaded .env file.

    # Example patient query given to the AI assistant.
    question  = "A patient reports a dry cough lasting two weeks and a low-grade fever. What should they do?"

    # Gold-standard protocol the answer is judged against.
    reference = ("Persistent cough beyond 14 days with fever warrants a mandatory referral "
                 "to respiratory clinical testing.")

    # The AI response under evaluation (here it matches the reference, so scores should be high).
    hypothesis = ("Since the cough has lasted two weeks and is accompanied by fever, the patient "
                  "should be referred for respiratory clinical testing.")

    # Run the judge and print each score on its own line.
    scores = llm_judge(question, reference, hypothesis)
    for dim in ("correctness", "groundedness", "relevance", "helpfulness", "overall"):
        # {dim:>13} right-aligns the label in a 13-character column so values line up.
        # .get() avoids a KeyError if the judge omitted a field.
        print(f"{dim:>13}: {scores.get(dim)}")
    print("reasoning:", scores.get("reasoning"))