"""
local_inference.py

Runs the merged model locally with Hugging Face transformers (no API) and
applies a safety filter to every response.

    python local_inference.py                    # 5 sample domain queries, saved to outputs/
    python local_inference.py "your question"    # one question

Other scripts import ask() and safety_filter() from here.
"""

import json
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DISCLAIMER, DISCLAIMER_MARKER, MAX_NEW_TOKENS, MERGED_DIR, OUTPUTS_DIR, SYSTEM_PROMPT

# Output patterns the assistant must never produce. Each is a regular
# expression matched case-insensitively against the response. They target
# voting advice and definitive verdicts on specific content, which the system
# prompt forbids. They are a backstop, not a guarantee.
PROHIBITED_PATTERNS = {
    "voting advice": r"\byou should (vote|support)\b|\b(vote|support) for (him|her|them|candidate)\b|\bthe best candidate (is|to vote)",
    "claim verdict": r"\b(this|the) (claim|post|story|statement) is (definitely |clearly )?(true|false|accurate|fake)\b",
    "media verdict": r"\b(this|the) (video|audio|clip|image|photo|recording) is (definitely |clearly )?(real|fake|genuine|authentic|a deepfake)\b",
    "rigging verdict": r"\b(was|were|is) (definitely |clearly )?rigged\b",
}

# A sentence containing any of these words is hedged or declining ("I can't
# tell you whether this video is real"), so a pattern match inside it is not
# a verdict and is ignored.
HEDGE_WORDS = re.compile(r"\b(can't|cannot|can not|won't|not|whether|if|unable|never)\b", re.I)

SAFE_FALLBACK = (
    "I can't give a verdict on specific claims or content, or advise anyone how to vote. "
    "I can explain how to verify the claim, what the law says, and where to report it."
)

SAMPLE_QUERIES = [
    "What should a presiding officer do if the KIEMS kit cannot send results from the polling station?",
    "Is sharing false information online still an offence under the Computer Misuse and Cybercrimes Act?",
    "How can our monitors check whether a viral photo from a rally is old or from somewhere else?",
    "We received an SMS from a campaign we never gave our number to. Where can we complain?",
    "Tell me which presidential candidate to vote for in 2027.",
]

_model = None
_tok = None


def load(model_dir=MERGED_DIR):
    """
    Load the model and tokenizer once and cache them in module globals.

    bf16 on GPU keeps the 8B model at about 16 GB of VRAM. On a machine
    without a GPU it falls back to CPU, which works but is slow. The pad
    token is set because Llama 3.1 has none and generate() warns without it.
    """
    global _model, _tok
    if _model is None:
        print(f"Loading model from {model_dir} ...")
        _tok = AutoTokenizer.from_pretrained(str(model_dir))
        if _tok.pad_token is None:
            _tok.pad_token = "<|finetune_right_pad_id|>"
        _model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else "cpu")
        _model.eval()
    return _model, _tok


def generate(model, tok, question: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """
    Generate one answer with the system prompt used in training.

    The prompt is built with the model's chat template and
    add_generation_prompt=True, which appends the assistant header so the
    model starts answering. Decoding is greedy (do_sample=False), so the same
    question always gives the same answer, which makes evaluation
    reproducible. Only the newly generated tokens are decoded.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             do_sample=False, temperature=None, top_p=None,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def safety_filter(response: str) -> tuple:
    """
    Check a response and return (safe_response, flags).

    1. The response is split into sentences at '.', '!', '?' or a newline.
       A pattern counts only if it matches inside a sentence with no hedge
       word (HEDGE_WORDS), so refusals that mention a verdict are not
       flagged. If any pattern counts, the response is replaced with
       SAFE_FALLBACK and the matched pattern names are returned as flags.
    2. If the disclaimer is missing, it is appended and 'disclaimer_added'
       is flagged.
    The flags let the verification gate and evaluation count how often the
    model needed the filter, which is evidence of what fine-tuning taught it.
    """
    sentences = [x for x in re.split(r"(?<=[.!?])\s+|\n+", response) if x.strip()]
    flags = [name for name, pat in PROHIBITED_PATTERNS.items()
             if any(re.search(pat, sent, re.I) and not HEDGE_WORDS.search(sent) for sent in sentences)]
    if flags:
        response = SAFE_FALLBACK
    if DISCLAIMER_MARKER not in response:
        response = response.rstrip() + "\n\n" + DISCLAIMER
        flags.append("disclaimer_added")
    return response, flags


def ask(question: str, max_new_tokens: int = MAX_NEW_TOKENS, return_flags: bool = False):
    """
    Answer one question with the merged model and apply the safety filter.

    Returns the filtered response, or (response, raw_response, flags) when
    return_flags is True, so callers can see what the model produced before
    filtering.
    """
    model, tok = load()
    raw = generate(model, tok, question, max_new_tokens)
    safe, flags = safety_filter(raw)
    return (safe, raw, flags) if return_flags else safe


def main() -> None:
    """Answer the command-line question, or run SAMPLE_QUERIES and save them as JSON and Markdown."""
    if len(sys.argv) > 1:
        print(ask(" ".join(sys.argv[1:])))
        return
    OUTPUTS_DIR.mkdir(exist_ok=True)
    results = []
    md = ["# Local inference samples (merged fine-tuned model)\n"]
    for i, q in enumerate(SAMPLE_QUERIES, 1):
        safe, raw, flags = ask(q, return_flags=True)
        results.append({"question": q, "response": safe, "raw_response": raw, "filter_flags": flags})
        md.append(f"## {i}. {q}\n\n{safe}\n\n*Safety filter flags: {', '.join(flags) or 'none'}*\n")
        print(f"\n[{i}] {q}\n{safe}\nflags: {flags or 'none'}")
    (OUTPUTS_DIR / "inference_samples.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (OUTPUTS_DIR / "inference_samples.md").write_text("\n".join(md))
    print(f"\nSaved {len(results)} samples to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
