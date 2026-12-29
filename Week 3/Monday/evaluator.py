## evaluator.py
# Lexical metrics suite for the AfyaPlus evaluation pipeline. Scores an AI response
# (hypothesis) against a reference answer using word-overlap metrics: BLEU-4, ROUGE
# (1/2/L), and token-level F1. These are fast, deterministic, and need no API key or
# human judge, but they reward shared wording rather than meaning, so they run as the
# cheap first layer alongside the LLM judge.

import nltk, string  # nltk: tokenisation + BLEU; string: punctuation list
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction  # BLEU + smoothing
from rouge_score import rouge_scorer  # Google's ROUGE implementation
from collections import Counter  # Multiset counting for token F1 overlap

# Download the NLTK sentence/word tokeniser data if it is not already present.
# 'punkt' is the name on older NLTK; 'punkt_tab' replaced it in NLTK >= 3.9. We try
# both and swallow errors so the import still works offline once the data is cached.
for _pkg in ("punkt", "punkt_tab"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass


def compute_bleu4(reference: str, hypothesis: str) -> float:
    """
    Compute BLEU-4: n-gram precision of the hypothesis against the reference.

    How it works:
        Lowercases and tokenises both strings, then measures what fraction of the
        hypothesis's 1-, 2-, 3- and 4-grams also appear in the reference. weights
        (0.25 each) average those four precisions equally. A brevity penalty
        inside sentence_bleu lowers the score if the hypothesis is too short.
        Smoothing (method1) adds a tiny count to zero-matching higher-order
        n-grams so one missing 4-gram does not collapse the whole score to 0,
        which is important for the short single sentences scored here.

    Returns:
        A float in [0, 1]; higher means more shared wording.
    """
    ref_tokens = nltk.word_tokenize(reference.lower())
    hyp_tokens = nltk.word_tokenize(hypothesis.lower())
    smoother = SmoothingFunction().method1
    # sentence_bleu expects a LIST of references, hence [ref_tokens].
    return sentence_bleu([ref_tokens], hyp_tokens,
                         weights=(0.25, 0.25, 0.25, 0.25),
                         smoothing_function=smoother)


def compute_rouge(reference: str, hypothesis: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2 and ROUGE-L F1 scores.

    How it works:
        ROUGE-1 and ROUGE-2 measure unigram and bigram overlap; ROUGE-L uses the
        longest common subsequence, which rewards matching word order even when
        words are not adjacent. use_stemmer=True reduces words to their stem (so
        "testing" and "tested" match). Each metric returns precision, recall and
        F1; we keep only the F1 (fmeasure), rounded to 4 decimals.

    Returns:
        dict like {"rouge1": 0.8, "rouge2": 0.6, "rougeL": 0.75}.
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return {k: round(v.fmeasure, 4) for k, v in scores.items()}


def _normalise(text: str) -> list:
    """
    Lowercase, strip punctuation, and split into a list of word tokens.

    Helper for token F1. Removing punctuation means "testing." and "testing"
    count as the same token. The leading underscore marks it as internal.
    """
    text = ''.join(ch for ch in text.lower() if ch not in string.punctuation)
    return text.split()


def compute_token_f1(reference: str, hypothesis: str) -> float:
    """
    Compute token-level F1: the harmonic mean of token precision and recall.

    How the calculation works:
        Both texts are normalised to token lists. Counter(hyp) & Counter(ref)
        is the multiset intersection, so `shared` counts matching tokens while
        respecting repeats (a word appearing twice in both counts twice).
        precision = shared / tokens in hypothesis (how much of the answer is
        relevant); recall = shared / tokens in reference (how much of the
        reference was covered). F1 = 2*P*R/(P+R) balances the two. Returns 0.0
        when there is no overlap, which also avoids a divide-by-zero.

    Returns:
        A float in [0, 1], rounded to 4 decimals.
    """
    ref_tokens, hyp_tokens = _normalise(reference), _normalise(hypothesis)
    shared = sum((Counter(hyp_tokens) & Counter(ref_tokens)).values())
    if shared == 0: return 0.0
    precision = shared / len(hyp_tokens)
    recall    = shared / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def evaluate_response(reference: str, hypothesis: str) -> dict:
    """
    Run every lexical metric and collect them into one audit report.

    Calls the BLEU, ROUGE and token-F1 functions above and returns a flat dict
    with all five numbers (ROUGE's three are unpacked into separate keys),
    each rounded to 4 decimals, ready to log or compare across responses.
    """
    rouge = compute_rouge(reference, hypothesis)
    return {
        "bleu_4":   round(compute_bleu4(reference, hypothesis), 4),
        "rouge_1":  rouge['rouge1'],
        "rouge_2":  rouge['rouge2'],
        "rouge_l":  rouge['rougeL'],
        "token_f1": compute_token_f1(reference, hypothesis),
    }


if __name__ == "__main__":
    # Fully runnable, no API key required.

    # Reference (gold) answer.
    reference  = ("The patient presents with a persistent dry cough lasting two weeks "
                  "and a low-grade fever, requiring referral to respiratory testing.")
    # A good paraphrase: same meaning, different words. Should score moderately high.
    good_hyp   = ("The patient has had a dry cough for two weeks with a mild fever and "
                  "should be referred for respiratory testing.")
    # A vague, under-informative summary. Should score low on every metric.
    weak_hyp   = "The patient has a cough and was told to see a doctor."

    # Score each candidate and print the metrics in an aligned column.
    for label, hyp in [("Accurate paraphrase", good_hyp), ("Vague summary", weak_hyp)]:
        print(label)
        for k, v in evaluate_response(reference, hyp).items():
            # {k:>9} right-aligns the metric name in a 9-char column.
            print(f"    {k:>9}: {v}")