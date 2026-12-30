# sanitise_solution.py
# Clean the raw AfyaPlus QA records and attach a system prompt to each one.
#
# This sits between the raw export and data_prep.py. It drops unusable
# records, flags operationally urgent ones, and gives the urgent ones a
# stricter system prompt. The output is written as JSONL so the next stage
# can stream it without loading everything into memory.

import json
from pathlib import Path

# Every path below hangs off the script's own location rather than the
# terminal's working directory, so the script behaves identically whether it
# is run from the repo root, from inside this folder, or from the editor's
# run button.
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_FILE = SCRIPT_DIR / "operational_data.json"
OUTPUT_FILE = SCRIPT_DIR / "data" / "sanitised.jsonl"

SYSTEM_PROMPT = "You are the AfyaPlus operational assistant."

# Appended to the base prompt only for records flagged urgent. Kept as a
# module constant so the wording lives in one place and can be audited
# without reading through the filtering logic.
URGENCY_NOTE = (
    "\nNOTE: You are in Critical Operations mode; "
    "prioritise notifying the AfyaPlus administrative "
    "lead immediately."
)

# Lowercase on purpose. The comparison in filter_and_process lowercases the
# question before matching, so every entry here must already be lowercase or
# it can never match.
URGENCY_KEYWORDS = ["critical error", "system lockout", "urgent escalation"]

# Answers containing this marker are placeholder rows from the export and are
# not usable as training targets.
PLACEHOLDER_MARKER = "unknown"


def load_records(file_path: Path) -> list:
    """
    Read the raw QA records from disk and return them as a list of dicts.

    Expects a single JSON array at the top level, which is what json.load
    parses. If the file is JSONL instead, one object per line, json.load
    raises JSONDecodeError on line 2 with 'Extra data'; the error is caught
    here and re-raised with the file name attached, because the default
    message names neither the file nor the likely cause.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"No such file: {file_path}. Check the file sits next to this script."
        ) from None
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Could not parse {file_path.name}: {exc}. "
            "If each record is on its own line the file is JSONL, "
            "not a JSON array, and needs json.loads line by line."
        ) from exc


def filter_and_process(qa_list: list) -> list:
    """
    Drop unusable records and pair each surviving record with its prompt.

    Three passes happen per record, in this order:

    1. Filter. A record is discarded if either field is missing or empty,
       using dict.get so an absent key behaves the same as an empty string
       rather than raising KeyError. It is also discarded if the answer
       contains the placeholder marker. That check is done on the
       lowercased answer, so 'Unknown', 'unknown' and 'UNKNOWN' are all
       caught; a case-sensitive check would let two of those three through.

    2. Urgency detection. The question is lowercased once, then tested
       against every keyword with any(). any() short-circuits on the first
       match, so a question matching the first keyword costs one comparison
       rather than three. Matching is substring-based, not word-based, so
       'critical error' matches inside a longer sentence.

    3. Prompt selection. Urgent records get the base prompt plus the
       urgency note; everything else gets the base prompt unchanged. The
       concatenation builds a new string each time rather than mutating
       SYSTEM_PROMPT, which would otherwise accumulate the note across
       iterations and corrupt every record after the first urgent one.

    Returns a list of dicts, each holding the original record under 'qa'
    and the chosen prompt under 'prompt'.
    """
    clean_data = []

    for qa in qa_list:
        # 1. Filter: both fields must exist and be non-empty
        if not qa.get("question") or not qa.get("answer"):
            continue
        if PLACEHOLDER_MARKER in qa["answer"].lower():
            continue

        # 2. Detect operational urgency
        question_lower = qa["question"].lower()
        is_urgent = any(word in question_lower for word in URGENCY_KEYWORDS)

        # 3. Dynamic prompting
        current_prompt = SYSTEM_PROMPT
        if is_urgent:
            current_prompt += URGENCY_NOTE

        clean_data.append({"qa": qa, "prompt": current_prompt, "is_urgent": is_urgent})

    return clean_data


def to_training_example(item: dict) -> dict:
    """
    Convert one sanitised item into the chat shape used for fine-tuning.

    Takes the {'qa': ..., 'prompt': ...} pair produced by
    filter_and_process and emits {'messages': [system, user, assistant]},
    which is the structure validate_dataset in data_prep.py checks for and
    the structure the training API expects. Doing the conversion in a
    separate function keeps filter_and_process free of any assumption about
    which trainer consumes the output.
    """
    return {
        "messages": [
            {"role": "system", "content": item["prompt"]},
            {"role": "user", "content": item["qa"]["question"]},
            {"role": "assistant", "content": item["qa"]["answer"]},
        ]
    }


def save_jsonl(examples: list, output_path: Path) -> None:
    """
    Write examples to disk as JSONL, one JSON object per line.

    Creates the parent directory if it does not exist, so a fresh clone of
    the repo does not fail on a missing data folder. ensure_ascii is set to
    False so non-ASCII characters are written as themselves rather than as
    escape sequences, which keeps the file readable and roughly a third
    smaller on text with accented or non-Latin characters.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def main() -> None:
    """
    Run the sanitisation end to end and report what was kept and dropped.

    The dropped count is derived by subtraction rather than tracked inside
    the loop, so there is only one place where a record can be discarded
    and the two numbers cannot drift apart. The urgent count is summed over
    the boolean flag, where Python treats True as 1 and False as 0.
    """
    raw = load_records(INPUT_FILE)
    print(f"Loaded {len(raw)} raw records from {INPUT_FILE.name}")

    cleaned = filter_and_process(raw)
    dropped = len(raw) - len(cleaned)
    urgent = sum(item["is_urgent"] for item in cleaned)

    print(f"Kept    {len(cleaned)}")
    print(f"Dropped {dropped}")
    print(f"Urgent  {urgent} of {len(cleaned)} kept")

    if not cleaned:
        print("Nothing survived filtering. Check the input file before continuing.")
        return

    examples = [to_training_example(item) for item in cleaned]
    save_jsonl(examples, OUTPUT_FILE)
    print(f"Wrote {len(examples)} examples to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()