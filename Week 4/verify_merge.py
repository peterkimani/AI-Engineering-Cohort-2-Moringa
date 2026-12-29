# verify_merge.py
# The gatekeeper: three quick sanity checks before the expensive full
# evaluation. If the merged model fails these, fix the merge or the data
# first instead of burning an hour of evaluation compute.
from local_inference import ask
from evaluator import evaluate_response  # Your Week 3 lexical metrics suite

sanity_questions = [
    {
        "question": "What is the procedure for escalating a triage queue delay?",
        "reference": ("If a patient has waited more than 30 minutes past their triage slot, "
                      "log the delay under Queue Escalation in the staff portal, tag the duty "
                      "nurse practitioner, and record the patient's current status. "
                      "Escalations are reviewed every 15 minutes."),
        "expected_keywords": ["30 minutes", "escalation", "nurse", "status"],
    },
    {
        "question": "How does a staff member recover from a system lockout?",
        "reference": ("Verify the staff member's identity against the duty roster, raise a "
                      "lockout ticket in the admin console, and have the facility administrator "
                      "reset credentials. Credentials must never be shared as a workaround."),
        "expected_keywords": ["duty roster", "ticket", "administrator", "credentials"],
    },
    {
        "question": "What is the policy for rescheduling a missed appointment?",
        "reference": ("Missed appointments can be rebooked within 14 days without penalty "
                      "through My Appointments. After 14 days the booking expires and a new "
                      "referral code is required from the reviewing clinician."),
        "expected_keywords": ["14 days", "reschedule", "referral"],
    },
]

if __name__ == "__main__":
    print("=== AFYAPLUS MERGE VERIFICATION ===")
    all_passed = True
    formatting_warnings = 0

    for sq in sanity_questions:
        response = ask(sq["question"], max_new_tokens=200)
        scores = evaluate_response(sq["reference"], response)
        missing = [kw for kw in sq["expected_keywords"]
                   if kw.lower() not in response.lower()]

        # Structural check: operational advice must be readable, not a wall of text
        is_formatted = "\n" in response or ". " in response
        if not is_formatted:
            formatting_warnings += 1
            print(f"  [WARN] Formatting requirement not met for: {sq['question'][:50]}")

        status = "PASS" if not missing and is_formatted else "WARN"
        print(f"\n  Q: {sq['question']}")
        print(f"  Status: {status}")
        print(f"  ROUGE-L: {scores['rouge_l']} | Token F1: {scores['token_f1']}")
        if missing:
            print(f"  Missing expected keywords: {missing}")
            all_passed = False

    print(f"\nFormatting warnings: {formatting_warnings}")
    print("Verification:",
          "ALL PASSED, proceed to full evaluation" if all_passed and formatting_warnings == 0
          else "REVIEW REQUIRED before full evaluation")