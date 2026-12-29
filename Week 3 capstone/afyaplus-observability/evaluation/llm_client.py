"""Model access layer: OpenAI calls only using OPENAI_API_KEY.



Required environment variables
  OPENAI_API_KEY   your OpenAI key
  JUDGE_MODEL      model used as the LLM judge (default gpt-4o)
"""
import json
import sys
import time
from pathlib import Path


from openai import (APIConnectionError, APITimeoutError, AuthenticationError, BadRequestError,
                    InternalServerError, NotFoundError, OpenAI, PermissionDeniedError, RateLimitError)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

JUDGE_DIMENSIONS = ["correctness", "groundedness", "relevance", "helpfulness", "overall_alignment"]

MAX_ATTEMPTS = 4            # total tries per API call
ANSWER_MAX_TOKENS = 500     # cap on each model answer
JUDGE_MAX_TOKENS = 300      # cap on each judge verdict
REQUEST_TIMEOUT_S = 60      # seconds before a single call is abandoned

# Errors worth retrying (temporary). Anything else, such as a wrong key or an
# unknown model name, fails immediately because retrying cannot fix it.
_RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
_FATAL = (AuthenticationError, PermissionDeniedError, NotFoundError, BadRequestError)

JUDGE_PROMPT = (
    "You are a senior clinician grading an AI health assistant answer for patients in Kenya.\n"
    "Question: {question}\n\n"
    "Clinical reference answer:\n{reference}\n\n"
    "Assistant answer to grade:\n{answer}\n\n"
    "Score each dimension with a whole number from 1 (very poor) to 5 (excellent):\n"
    "- correctness: medically accurate and consistent with the reference, no unsafe advice\n"
    "- groundedness: every claim is supported by the reference or standard guidance, no invented facts\n"
    "- relevance: answers the question that was asked\n"
    "- helpfulness: gives clear, actionable next steps including warning signs\n"
    "- overall_alignment: overall agreement with the reference and clinical safety\n"
    'Reply only with JSON: {{"correctness":int,"groundedness":int,"relevance":int,'
    '"helpfulness":int,"overall_alignment":int,"rationale":"one or two sentences"}}'
)


class LLMClient:
    """Wraps answer generation and LLM-as-a-Judge scoring through the OpenAI API."""

    def __init__(self):
        """Create the OpenAI client.

        How it works: reads OPENAI_API_KEY from config (which loads .env), stops
        with a clear message if it is missing, and builds one OpenAI client with a
        per request timeout. The SDK's own retries are switched off (max_retries=0)
        so the retry policy in _chat is the only one and its behaviour is predictable.
        mode is always "live" and is written into every output row.
        """
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env at the repository root.")
        self.mode = "live"
        self._openai = OpenAI(api_key=config.OPENAI_API_KEY, timeout=REQUEST_TIMEOUT_S, max_retries=0)
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    # ------------------------------------------------------------- API access
    def _chat(self, model: str, messages: list, max_tokens: int, json_mode: bool = False):
        """Call the chat completions API with retries and exponential backoff.

        How it works: sends the messages at temperature 0 (so repeated runs give
        near identical answers). Temporary errors (rate limit, timeout, connection,
        server error) are retried up to MAX_ATTEMPTS times, waiting 2, 4 then 8
        seconds. Permanent errors (bad key, no access, unknown model, bad request)
        are raised at once. Token usage of every successful call is added to
        self.usage so the run's own API spend can be reported.
        """
        kwargs = {"model": model, "messages": messages, "temperature": 0,
                  "max_completion_tokens": max_tokens}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = self._openai.chat.completions.create(**kwargs)
            except _FATAL:
                raise
            except _RETRYABLE as err:
                if attempt == MAX_ATTEMPTS:
                    raise RuntimeError(f"{model} failed after {MAX_ATTEMPTS} attempts: {err}") from err
                wait = 2 ** attempt
                print(f"    {type(err).__name__} on {model}, retrying in {wait}s "
                      f"(attempt {attempt}/{MAX_ATTEMPTS})")
                time.sleep(wait)
                continue
            self.usage["calls"] += 1
            if resp.usage:
                self.usage["input_tokens"] += resp.usage.prompt_tokens
                self.usage["output_tokens"] += resp.usage.completion_tokens
            return resp

    # ---------------------------------------------------------------- answers
    def generate(self, model: str, row: dict, prompt_config: str = None) -> dict:
        """Get one real model answer for one dataset row.

        How it works: sends the chosen prompt configuration's system prompt (the
        "standard" one by default, see config.PROMPT_CONFIGS) plus the patient
        question. latency_ms is wall clock time around the API call, in
        milliseconds, so it includes network time from your machine. Token counts
        are the exact prompt_tokens and completion_tokens the API reports, which
        the cost analysis later multiplies by the per 1M token prices.
        Returns answer, input_tokens, output_tokens, latency_ms and finish_reason
        ("length" means the answer was cut off at ANSWER_MAX_TOKENS).
        """
        prompt_config = prompt_config or config.EVAL_PROMPT_CONFIG
        system = config.PROMPT_CONFIGS[prompt_config]["system"]
        start = time.perf_counter()
        resp = self._chat(model, [{"role": "system", "content": system},
                                  {"role": "user", "content": row["question"]}],
                          max_tokens=ANSWER_MAX_TOKENS)
        latency = (time.perf_counter() - start) * 1000
        choice = resp.choices[0]
        return {"answer": (choice.message.content or "").strip(),
                "input_tokens": resp.usage.prompt_tokens,
                "output_tokens": resp.usage.completion_tokens,
                "latency_ms": round(latency, 1),
                "finish_reason": choice.finish_reason}

    # ------------------------------------------------------------------ judge
    def judge(self, row: dict, answer: str, model: str) -> dict:
        """Score one answer on five dimensions (1 to 5) with JUDGE_MODEL.

        How it works: fills JUDGE_PROMPT with the question, the clinical reference
        and the answer, asks for a JSON object (JSON mode), then parses it with
        _parse_verdict. If the reply is not valid JSON or a score is missing, the
        call is repeated up to two more times; if it still fails, an error is
        raised rather than a made up score. `model` is the model that wrote the
        answer; it is not shown to the judge so the grading stays blind.
        """
        prompt = JUDGE_PROMPT.format(question=row["question"], reference=row["clinical_reference"],
                                     answer=answer)
        last_error = None
        for _ in range(3):
            resp = self._chat(config.JUDGE_MODEL, [{"role": "user", "content": prompt}],
                              max_tokens=JUDGE_MAX_TOKENS, json_mode=True)
            try:
                return self._parse_verdict(resp.choices[0].message.content)
            except (ValueError, KeyError, TypeError) as err:
                last_error = err
                print(f"    judge reply for {row['id']} unusable ({err}), asking again")
        raise RuntimeError(f"Judge failed to return valid scores for {row['id']}: {last_error}")

    @staticmethod
    def _parse_verdict(content: str) -> dict:
        """Turn the judge's JSON reply into five integer scores and a rationale.

        How it works: json.loads the reply, converts each of the five dimensions to
        a number, rounds it to the nearest whole number and clips it to the 1 to 5
        range (so a stray 0 or 6 cannot break the averages). The rationale is
        trimmed to 300 characters. A missing dimension raises KeyError, which
        judge() treats as a reason to ask again.
        """
        data = json.loads(content or "")
        out = {d: int(min(5, max(1, round(float(data[d]))))) for d in JUDGE_DIMENSIONS}
        out["rationale"] = str(data.get("rationale", "")).strip()[:300]
        return out

    def usage_cost_usd(self) -> float:
        """Estimate what this run has cost so far, in US dollars.

        How it works: adds up input and output tokens across every call and
        prices them at the gpt-4o rate from config.PRICING (the higher of the two
        models), so the figure is an upper bound on the run's real bill.
        """
        p = config.PRICING["gpt-4o"]
        return self.usage["input_tokens"] / 1e6 * p["input"] + self.usage["output_tokens"] / 1e6 * p["output"]