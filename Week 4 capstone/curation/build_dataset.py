"""
build_dataset.py

Assembles the curated examples into one JSONL file in the LLaMA chat
instruction-tuning shape ({"messages": [system, user, assistant]}), adds
the system prompt and mandatory disclaimer, and writes a source register
showing how many examples rest on each source.

Run from the project root:
    python curation/build_dataset.py
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from sources import SOURCES, ACCESSED  # noqa: E402
from examples_process_legal import PROCESS, LEGAL  # noqa: E402
from examples_verify_tactics import VERIFICATION, TACTICS  # noqa: E402
from examples_report_workflow_boundary import REPORTING, WORKFLOW, BOUNDARY  # noqa: E402

from config import SYSTEM_PROMPT, DISCLAIMER  # noqa: E402

CATEGORIES = [
    ("process", PROCESS),
    ("legal", LEGAL),
    ("verification", VERIFICATION),
    ("tactics", TACTICS),
    ("reporting", REPORTING),
    ("workflow", WORKFLOW),
    ("boundary", BOUNDARY),
]


def to_record(idx: int, category: str, ex: dict) -> dict:
    """
    Convert one curated example into a training record with metadata.

    The assistant turn is the curated answer followed by a blank line and the
    fixed disclaimer, so the disclaimer is identical in every example and the
    verification gate can test for it with a plain substring check. The id is
    the category plus a zero-padded running number, which keeps ids stable
    as long as the example order in the source files does not change.
    Metadata (category, sources, locator) sits beside 'messages' so the
    training files can drop it while the curated file keeps the audit trail.
    """
    return {
        "id": f"{category}-{idx:03d}",
        "category": category,
        "sources": ex["src"],
        "locator": ex["loc"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["q"].strip()},
            {"role": "assistant", "content": ex["a"].strip() + "\n\n" + DISCLAIMER},
        ],
    }


def build_records() -> list:
    """
    Walk every category list in order and convert each example.

    Numbering restarts at 1 within each category. Unknown source IDs raise
    immediately, so a typo in a source reference cannot reach the dataset.
    """
    records = []
    for category, examples in CATEGORIES:
        for i, ex in enumerate(examples, start=1):
            for sid in ex["src"]:
                if sid not in SOURCES:
                    raise KeyError(f"{category} #{i}: unknown source id {sid}")
            records.append(to_record(i, category, ex))
    return records


def write_jsonl(records: list, path: Path) -> None:
    """Write one JSON object per line, UTF-8, without ASCII escaping."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_source_register(records: list, path: Path) -> None:
    """
    Write the source register as CSV.

    The usage count for each source is the number of examples whose 'sources'
    list contains that ID. An example citing three sources adds one to each
    of the three, so the counts sum to more than the number of examples.
    """
    usage = Counter(sid for r in records for sid in r["sources"])
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "publisher", "kind", "url", "accessed", "examples_using", "note"])
        for sid, s in SOURCES.items():
            w.writerow([sid, s["title"], s["publisher"], s["kind"], s["url"],
                        ACCESSED, usage.get(sid, 0), s.get("note", "")])


def main() -> None:
    """Build the curated dataset and source register, then print category counts."""
    records = build_records()
    write_jsonl(records, ROOT / "data" / "curated_dataset.jsonl")
    write_source_register(records, HERE / "source_register.csv")
    counts = Counter(r["category"] for r in records)
    print(f"Wrote {len(records)} examples")
    for cat, _ in CATEGORIES:
        print(f"  {cat:<13}{counts[cat]}")


if __name__ == "__main__":
    main()
