"""
data_prep.py

Validates the curated dataset and writes an 80/10/10 train/validation/test
split in the LLaMA chat instruction-tuning format.

Input : data/curated_dataset.jsonl   (built by curation/build_dataset.py)
Output: data/train.jsonl, data/val.jsonl, data/test.jsonl
        data/validation_report.txt

Run from the project root:
    python data_prep.py
"""

import json
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INPUT = DATA / "curated_dataset.jsonl"

from config import BASE_MODEL, DISCLAIMER_MARKER, MAX_SEQ_LEN  # noqa: E402
MIN_TOKENS, MAX_TOKENS = 64, MAX_SEQ_LEN   # whole example must fit the training sequence length
SEED = 42

# Fixed per-category counts for validation and test. Totals are 20 and 20,
# so the split is exactly 160/20/20. Boundary cases get 3 test slots so the
# evaluation always includes refusal behaviour.
SPLIT_PLAN = {
    #  category      val  test
    "process":      (4,   4),
    "legal":        (4,   4),
    "verification": (4,   3),
    "tactics":      (3,   3),
    "reporting":    (2,   2),
    "workflow":     (1,   1),
    "boundary":     (2,   3),
}

BANNED_CHARS = {"\u2014": "em dash"}


def load_jsonl(path: Path) -> list:
    """
    Read a JSONL file into a list of dicts.

    Each non-empty line is parsed separately so a broken line is reported
    with its line number instead of failing the whole file without context.
    """
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name} line {n}: invalid JSON ({e})") from e
    return rows


def get_token_counter():
    """
    Return (count_fn, description).

    Tries the real Llama 3.1 tokenizer first, which needs transformers and
    access to the gated model (HF_TOKEN). If that fails, falls back to an
    estimate of one token per 4 characters, which is a common rule of thumb
    for English BPE tokenizers. The report states which method was used, so
    rerun locally with the real tokenizer before quoting token figures.
    """
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            BASE_MODEL, token=os.getenv("HF_TOKEN"))

        def count(msgs):
            return len(tok.apply_chat_template(msgs, tokenize=True))
        return count, "Llama 3.1 chat template tokenizer"
    except Exception:
        def count(msgs):
            return round(sum(len(m["content"]) for m in msgs) / 4)
        return count, "ESTIMATE (characters / 4); real tokenizer unavailable"


def validate(rows: list, count_tokens) -> tuple:
    """
    Check every record and return (errors, warnings, token_counts).

    Errors (any one fails the gate):
      - 'messages' missing or not exactly [system, user, assistant] in order
      - any message content empty
      - assistant turn missing the mandatory disclaimer
      - duplicate user questions (compared lowercased with whitespace collapsed)
      - token count outside MIN_TOKENS..MAX_TOKENS
      - banned characters (em dash) anywhere in the content
    Warnings (reported, do not fail): missing source metadata.
    Token counts cover all three turns, since that is what the trainer sees.
    """
    errors, warnings, tokens = [], [], []
    seen = {}
    for i, r in enumerate(rows, start=1):
        rid = r.get("id", f"row{i}")
        msgs = r.get("messages")
        if not isinstance(msgs, list) or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
            errors.append(f"{rid}: roles must be system, user, assistant")
            continue
        for m in msgs:
            if not m.get("content", "").strip():
                errors.append(f"{rid}: empty {m['role']} content")
            for ch, name in BANNED_CHARS.items():
                if ch in m.get("content", ""):
                    errors.append(f"{rid}: contains {name} in {m['role']} turn")
        if DISCLAIMER_MARKER not in msgs[2]["content"]:
            errors.append(f"{rid}: assistant turn missing disclaimer")
        key = re.sub(r"\s+", " ", msgs[1]["content"].lower()).strip()
        if key in seen:
            errors.append(f"{rid}: duplicate question of {seen[key]}")
        seen[key] = rid
        n = count_tokens(msgs)
        tokens.append(n)
        if not MIN_TOKENS <= n <= MAX_TOKENS:
            errors.append(f"{rid}: {n} tokens outside {MIN_TOKENS}-{MAX_TOKENS}")
        if not r.get("sources"):
            warnings.append(f"{rid}: no source metadata")
    return errors, warnings, tokens


def stratified_split(rows: list) -> tuple:
    """
    Split rows into train/val/test using SPLIT_PLAN.

    Rows are grouped by category and each group is shuffled with a fixed
    seed (42), so the split is reproducible. For each category the first
    n_test rows go to test, the next n_val to validation, and the rest to
    train. Each category is represented in all three splits, and the test
    set always holds the planned number of boundary (refusal) cases.
    """
    rng = random.Random(SEED)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    train, val, test = [], [], []
    for cat, (n_val, n_test) in SPLIT_PLAN.items():
        group = by_cat[cat][:]
        rng.shuffle(group)
        test += group[:n_test]
        val += group[n_test:n_test + n_val]
        train += group[n_test + n_val:]
    return train, val, test


def jaccard(a: str, b: str) -> float:
    """
    Word-set Jaccard similarity between two questions.

    Both strings are lowercased and split into alphanumeric words; the score
    is the size of the intersection divided by the size of the union, from 0
    (no shared words) to 1 (identical word sets).
    """
    wa = set(re.findall(r"[a-z0-9]+", a.lower()))
    wb = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def leakage_check(train: list, test: list, threshold: float = 0.6) -> list:
    """
    Flag test questions too similar to any training question.

    For each test row, compute the maximum Jaccard similarity against every
    training question. Rows at or above the threshold are returned with
    their closest training match, so they can be reworded or swapped.
    """
    flagged = []
    for t in test:
        tq = t["messages"][1]["content"]
        best = max(train, key=lambda r: jaccard(tq, r["messages"][1]["content"]))
        score = jaccard(tq, best["messages"][1]["content"])
        if score >= threshold:
            flagged.append((t["id"], best["id"], round(score, 2)))
    return flagged


def write_split(rows: list, path: Path) -> None:
    """Write only the 'messages' field of each row, one JSON object per line."""
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")


def main() -> None:
    """Validate, split, check leakage, write the three splits and a report."""
    rows = load_jsonl(INPUT)
    count_tokens, method = get_token_counter()
    errors, warnings, tokens = validate(rows, count_tokens)
    train, val, test = stratified_split(rows)
    leaks = leakage_check(train, test)

    total = len(rows)
    lines = [
        "VALIDATION REPORT",
        f"Input file        : {INPUT.relative_to(ROOT)}",
        f"Examples          : {total}",
        f"Errors            : {len(errors)}",
        f"Warnings          : {len(warnings)}",
        f"Token method      : {method}",
        f"Tokens min/median/max : {min(tokens)} / {int(statistics.median(tokens))} / {max(tokens)}",
        f"Allowed range     : {MIN_TOKENS}-{MAX_TOKENS}",
        f"Split train/val/test : {len(train)}/{len(val)}/{len(test)} "
        f"({len(train)/total:.0%}/{len(val)/total:.0%}/{len(test)/total:.0%})",
        "Category counts (total / train / val / test):",
    ]
    for cat in SPLIT_PLAN:
        c = lambda s: sum(r["category"] == cat for r in s)  # noqa: E731
        lines.append(f"  {cat:<13}{c(rows):>4}{c(train):>7}{c(val):>6}{c(test):>6}")
    lines.append(f"Test questions with Jaccard >= 0.6 to a train question: {len(leaks)}")
    lines += [f"  {t} ~ {tr} ({s})" for t, tr, s in leaks]
    lines += [f"ERROR {e}" for e in errors] + [f"WARN  {w}" for w in warnings]
    report = "\n".join(lines)
    print(report)
    (DATA / "validation_report.txt").write_text(report + "\n", encoding="utf-8")

    if errors:
        raise SystemExit("Validation failed: fix errors before training.")
    write_split(train, DATA / "train.jsonl")
    write_split(val, DATA / "val.jsonl")
    write_split(test, DATA / "test.jsonl")
    print("Wrote data/train.jsonl, data/val.jsonl, data/test.jsonl")


if __name__ == "__main__":
    main()
