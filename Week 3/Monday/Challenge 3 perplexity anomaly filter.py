# anomaly_filter.py
# A production pre-flight filter. Wraps perplexity in a reusable InputAuditor that
# loads GPT-2 once and exposes a single is_valid_input() gate. Text scoring above a
# perplexity threshold is treated as anomalous (gibberish, encoding errors, copy-paste
# junk) and rejected before it reaches the paid LLM pipeline, saving API budget.

from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # Pretrained GPT-2 + tokenizer
import torch  # no-grad forward pass and exp()


class InputAuditor:
    """
    A reusable input gate that rejects anomalous text using perplexity.

    Design note: the model loads once in __init__ (the expensive step), so each
    later scoring call is cheap. This is the pattern for a gate that runs on
    every incoming request.
    """

    def __init__(self, threshold: float = 45.0):
        """
        Set up the auditor.

        Args:
            threshold: the perplexity cut-off. Inputs scoring at or below this
                pass; anything higher is rejected. Tune it empirically by
                watching the logged scores on your real traffic, not by guessing.
        """
        self.threshold = threshold
        # Load the tokenizer and model once and keep them on the instance.
        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        self.model = GPT2LMHeadModel.from_pretrained("gpt2")
        # eval() disables dropout so the same text always yields the same score.
        self.model.eval()

    def calculate_ppl(self, text: str) -> float:
        """
        Compute the perplexity of one short input.

        How it works:
            Tokenises the text, runs a SINGLE forward pass (no sliding window,
            since pre-flight inputs are short), and returns exp(loss). The model
            reports loss as the mean cross-entropy (average negative log-likelihood
            per token); exponentiating it gives perplexity, where lower means more
            predictable and in-domain. torch.no_grad() skips gradient tracking
            because we are only measuring, which saves memory and time.
        """
        encodings = self.tokenizer(text, return_tensors="pt")
        input_ids = encodings.input_ids
        with torch.no_grad():
            # labels=input_ids makes the model score each token against the next,
            # returning the average cross-entropy as outputs.loss.
            outputs = self.model(input_ids, labels=input_ids)
            return torch.exp(outputs.loss).item()

    def is_valid_input(self, text: str) -> bool:
        """
        Decide whether the input is acceptable.

        Returns True if its perplexity is at or below the threshold, False
        otherwise. Logs the score for every decision so the threshold can be
        tuned from real observed values.
        """
        score = self.calculate_ppl(text)
        print(f"[AUDIT LOG] Perplexity: {score:.2f}")
        return score <= self.threshold


if __name__ == "__main__":
    # Create the auditor once (loads the model once).
    auditor = InputAuditor(threshold=45.0)

    good_prompt = "The patient has been suffering from a continuous dry cough for five days."
    bad_prompt  = "xyz123 blood pressure fever asdfghjk qwerty"

    # Clinical English: should score low and pass the gate.
    print("--- Evaluating Good Input ---")
    if auditor.is_valid_input(good_prompt):
        print("RESULT: PASS - Forwarding to LLM pipeline.")
    else:
        print("RESULT: REJECT - Halting to save API budget.")

    # Keyboard-mash gibberish: should score high and be rejected early.
    print("\n--- Evaluating Corrupted Input ---")
    if auditor.is_valid_input(bad_prompt):
        print("RESULT: PASS - Forwarding to LLM pipeline.")
    else:
        print("RESULT: REJECT - Halting to save API budget.")