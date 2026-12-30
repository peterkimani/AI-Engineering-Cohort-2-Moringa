"""
evaluator.py

Lexical metrics comparing a model response with a reference answer.
Used by verify_merge.py and evaluate_models.py.
"""

import re
from collections import Counter

from rouge_score import rouge_scorer

from config import DISCLAIMER

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def strip_disclaimer(text: str) -> str:
    """
    Remove the fixed disclaimer before scoring.

    Every reference ends with the same disclaimer, so leaving it in would give
    any response containing it a free overlap bonus and hide real
    differences in the answer content.
    """
    return text.replace(DISCLAIMER, "").strip()


def rouge_l(reference: str, response: str) -> float:
    """
    ROUGE-L F1 between reference and response, rounded to 4 decimals.

    ROUGE-L finds the longest common subsequence (LCS) of words, in order but
    not necessarily adjacent. Precision = LCS / response length,
    recall = LCS / reference length, and F1 is their harmonic mean. Porter
    stemming is applied so 'verify' and 'verifying' match.
    """
    return round(_scorer.score(strip_disclaimer(reference), strip_disclaimer(response))["rougeL"].fmeasure, 4)


def token_f1(reference: str, response: str) -> float:
    """
    Bag-of-words F1, as used in SQuAD-style evaluation, rounded to 4 decimals.

    Both texts are lowercased and split into alphanumeric tokens. The overlap
    is the sum over shared tokens of the minimum count in each text.
    Precision = overlap / response tokens, recall = overlap / reference
    tokens, F1 = 2PR / (P + R). Word order is ignored, unlike ROUGE-L.
    """
    ref = re.findall(r"[a-z0-9]+", strip_disclaimer(reference).lower())
    res = re.findall(r"[a-z0-9]+", strip_disclaimer(response).lower())
    overlap = sum((Counter(ref) & Counter(res)).values())
    if not ref or not res or overlap == 0:
        return 0.0
    p, r = overlap / len(res), overlap / len(ref)
    return round(2 * p * r / (p + r), 4)


def evaluate_response(reference: str, response: str) -> dict:
    """Return both lexical metrics as {'rouge_l': ..., 'token_f1': ...}."""
    return {"rouge_l": rouge_l(reference, response), "token_f1": token_f1(reference, response)}
