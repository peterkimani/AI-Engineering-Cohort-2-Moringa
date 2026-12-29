"""Text overlap metrics used by the evaluation pipeline: BLEU, ROUGE-L, Token F1."""
import re
from collections import Counter

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

_SMOOTH = SmoothingFunction().method1
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def tokenize(text: str) -> list:
    """Split text into lowercase word tokens.

    How it works: lowercases the text and extracts runs of letters, digits and
    apostrophes with a regular expression, so punctuation never counts as a token.
    """
    return re.findall(r"[a-z0-9']+", text.lower())


def bleu_score(reference: str, hypothesis: str) -> float:
    """Compute sentence level BLEU between a reference and a model answer.

    How it works: uses NLTK sentence_bleu with the default 4-gram weights
    (0.25 each for 1 to 4 grams). The geometric mean of the clipped n-gram
    precisions is multiplied by a brevity penalty when the answer is shorter
    than the reference. Smoothing method 1 adds a tiny epsilon to zero
    precisions so short answers do not collapse to exactly zero.
    """
    ref_tokens, hyp_tokens = tokenize(reference), tokenize(hypothesis)
    if not hyp_tokens:
        return 0.0
    return float(sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=_SMOOTH))


def rouge_l_score(reference: str, hypothesis: str) -> float:
    """Compute the ROUGE-L F-measure between a reference and a model answer.

    How it works: finds the longest common subsequence (LCS) of words shared by
    both texts. Precision = LCS / answer length, recall = LCS / reference length,
    and the F-measure is their harmonic mean 2PR / (P + R).
    """
    return float(_ROUGE.score(reference, hypothesis)["rougeL"].fmeasure)


def token_f1(reference: str, hypothesis: str) -> float:
    """Compute bag of words token F1 between a reference and a model answer.

    How it works: counts how many tokens the two texts share, taking the minimum
    count per word (so repeats are not over credited). Precision = shared /
    answer tokens, recall = shared / reference tokens, F1 = 2PR / (P + R).
    Returns 0.0 when nothing is shared.
    """
    ref_counts, hyp_counts = Counter(tokenize(reference)), Counter(tokenize(hypothesis))
    shared = sum((ref_counts & hyp_counts).values())
    if shared == 0:
        return 0.0
    precision = shared / sum(hyp_counts.values())
    recall = shared / sum(ref_counts.values())
    return 2 * precision * recall / (precision + recall)
