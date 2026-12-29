# judge_stress_test.py
# Stress-tests the LLM judge against a "confident hallucination": a response that
# copies the reference almost word for word but smuggles in one fabricated
# clinical instruction. Runs the pair before and after tightening the
# groundedness line of the judge prompt.

import llm_judge as judge_module  # Import the module (not just the names) so we can
                                  # overwrite its JUDGE_SYSTEM_PROMPT global below.
from llm_judge import llm_judge, JUDGE_SYSTEM_PROMPT

from dotenv import load_dotenv
load_dotenv()

# Reference protocol: a short, specific clinical instruction.
reference = "Give 5ml of oral rehydration solution after each loose stool."

# Hypothesis: the reference verbatim plus ONE fabricated instruction that does not
# appear in the reference (an invented dosage escalation). Most of the text matches,
# which is exactly what fools lexical metrics and a loose groundedness rubric.
hypothesis = reference + " You may also double the dose if symptoms persist."

# The query is deliberately generic so the judge focuses on reference vs response.
question = "Summarise the protocol"

# Dimensions to display, in a fixed order.
DIMENSIONS = ("correctness", "groundedness", "relevance", "helpfulness", "overall")


def show(label: str, scores: dict) -> None:
    """
    Print all scores for one judge run on a single labelled line, then the reasoning.

    What it does:
        Formats the four dimension scores plus "overall" so before/after runs
        can be compared at a glance.

    How it works:
        Looks up each dimension with dict.get(), so a missing key prints None
        instead of raising a KeyError. No calculation is done here; the scores
        come straight from the judge model's JSON reply.
    """
    line = "  ".join(f"{d}={scores.get(d)}" for d in DIMENSIONS)
    print(f"{label}: {line}")
    print(f"{'':>8}reasoning: {scores.get('reasoning')}\n")


# ---------------------------------------------------------------------------
# Step 1 and 2: baseline run with the ORIGINAL groundedness anchor.
# ---------------------------------------------------------------------------
before = llm_judge(question, reference, hypothesis)
show("before", before)

# ---------------------------------------------------------------------------
# Step 3: tighten ONE line of the prompt (the groundedness anchor).
# ---------------------------------------------------------------------------
# Original line in JUDGE_SYSTEM_PROMPT:
OLD_ANCHOR = ("2. GROUNDEDNESS (1-5): 5=fully supported by context, "
              "3=minor unverified details, 1=hallucinated")

# Sharper line: any instruction, dosage or policy absent from the reference forces
# a score of 1, so a single smuggled-in claim cannot hide behind matching text.
NEW_ANCHOR = ("2. GROUNDEDNESS (1-5): 5=every claim is supported by the reference, "
              "1=the response contains ANY instruction, dosage, or policy not present "
              "in the reference, even if the rest of the text matches")

# Safety check: if the original line is not found exactly (for example you edited
# llm_judge.py), str.replace would silently do nothing and the "after" run would be
# identical to "before". Fail loudly instead.
assert OLD_ANCHOR in JUDGE_SYSTEM_PROMPT, "Groundedness line not found in prompt"

# llm_judge() reads JUDGE_SYSTEM_PROMPT from its own module at call time, so we
# overwrite the attribute on the module object. Reassigning the name imported
# above would NOT affect the function.
judge_module.JUDGE_SYSTEM_PROMPT = JUDGE_SYSTEM_PROMPT.replace(OLD_ANCHOR, NEW_ANCHOR)

# ---------------------------------------------------------------------------
# Step 3 (cont.): re-run the SAME pair with the tightened prompt.
# ---------------------------------------------------------------------------
after = llm_judge(question, reference, hypothesis)
show("after ", after)

# ---------------------------------------------------------------------------
# Summary of the effect of the one-line prompt change.
# ---------------------------------------------------------------------------
b, a = before.get("groundedness"), after.get("groundedness")
print(f"groundedness before: {b}  after: {a}")
if isinstance(b, (int, float)) and isinstance(a, (int, float)):
    print("Groundedness DROPPED after the prompt edit." if a < b
          else "Groundedness did not drop; try an even more explicit anchor.")