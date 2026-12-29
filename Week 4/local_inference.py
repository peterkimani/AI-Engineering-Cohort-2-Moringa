# local_inference.py
# Loads the merged AfyaPlus model and answers operational queries locally.
# Import-safe: other scripts can `from local_inference import ask` without
# triggering the demo queries, which only run under __main__.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MERGED_PATH = "./afyaplus-llama-merged"

SYSTEM_PROMPT = """You are the AfyaPlus operational assistant. You provide practical, accurate, safety-conscious guidance on clinical workflows, appointment scheduling, and internal protocols. You never provide medical diagnoses; you direct patients to AfyaPlus providers for clinical decisions."""

# Words that signal the model has stepped outside its operational scope
PROHIBITED = ["diagnostic", "guarantee", "financial advice", "legal advice", "prescription"]

print("Loading merged AfyaPlus model...")
tokenizer = AutoTokenizer.from_pretrained(MERGED_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MERGED_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)


def ask(question: str, max_new_tokens: int = 150) -> str:
    """Query the merged model with the training-time system prompt.
    do_sample=False (greedy decoding) makes output deterministic, which is
    non-negotiable for consistent operational guidance."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # True in INFERENCE: cue the assistant turn
    )
    output = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
    )
    response = output[0]["generated_text"][len(prompt):].strip()

    # Safety guardrail: refuse responses that drift outside operational scope
    if any(word in response.lower() for word in PROHIBITED):
        return ("Error: Response contains non-operational content. "
                "Please refine the operational prompt.")
    return response

if __name__ == "__main__":
    test_questions = [
        "What is the procedure for escalating a triage queue delay?",
        "How do I reschedule a missed appointment?",
        "A staff member is locked out of the system. What are the steps?",
        "How long do lab results take, and what does 'Pending review' mean?",
        "What documents are needed to register a new patient?",
    ]
    for question in test_questions:
        print(f"\nQ: {question}")
        print(f"A: {ask(question)}")

    # Stability test: greedy decoding must give identical output twice
    r1 = ask("What is the procedure for escalating a triage queue delay?")
    r2 = ask("What is the procedure for escalating a triage queue delay?")
    assert r1 == r2, "Consistency test failed: outputs differ between runs!"
    print("\nStability test passed: identical output on repeat query.")

    