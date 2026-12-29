# perplexity_lab.py
# Computes perplexity: a reference-free measure of how "surprised" a language
# model is by a piece of text. Low perplexity means the text is predictable and
# in-domain for the model; high perplexity flags gibberish or out-of-distribution
# input. Used here as an input anomaly filter for AfyaPlus.

from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # Pretrained GPT-2 + its fast tokenizer
import torch  # Tensor math and the no-grad / exp operations below


def compute_perplexity(text: str, model_name: str = "gpt2") -> float:
    """
    Compute the perplexity of a string under a GPT-2 language model.

    What it does:
        Feeds the text through GPT-2 and returns its perplexity, a single number
        summarising how predictable the model found the text.

    How the calculation works:
        The model outputs a cross-entropy loss, which is the average negative
        log-likelihood (NLL) per token: lower when the model assigned high
        probability to the actual next tokens. Perplexity is exp(mean NLL). It
        can be read as the model's effective "branching factor" at each token,
        so perplexity 1 is perfect prediction and large values mean the text is
        surprising. For text longer than the model's context window, the function
        uses a sliding window and averages the per-chunk losses before exponentiating.

    Args:
        text:       The string to score.
        model_name: Hugging Face model id to load (default "gpt2", the smallest).

    Returns:
        The perplexity as a float.
    """
    # 1. Load tokenizer and model architecture (downloaded and cached on first use).
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    # 2. Switch to eval mode so layers like dropout are disabled, making the
    #    forward pass deterministic (the loss for a given text is reproducible).
    model.eval()

    # 3. Convert text to integer token IDs as a PyTorch tensor (shape [1, seq_len]).
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids

    # 4. Sliding window parameters.
    #    max_length is GPT-2's context limit (1024 tokens); text longer than this
    #    must be processed in overlapping chunks. stride is how far the window
    #    advances each step. nlls collects the per-chunk losses. prev_end tracks
    #    the last already-scored position so tokens are not counted twice.
    max_length = model.config.n_positions
    stride = 512
    nlls = []
    prev_end = 0

    # 5. Loop through the text one stride at a time.
    for begin_loc in range(0, input_ids.size(1), stride):
        # Window spans [begin_loc, end_loc); capped at the end of the sequence.
        end_loc = min(begin_loc + max_length, input_ids.size(1))
        # trg_len = how many NEW tokens in this window actually get scored
        # (everything after the overlap with the previous window).
        trg_len = end_loc - prev_end
        ids_win = input_ids[:, begin_loc:end_loc]

        # Labels drive the loss. Copy the window, then mask the overlap tokens
        # with -100 so PyTorch's cross-entropy ignores them: only the new tokens
        # contribute, which prevents double-counting across overlapping windows.
        target_ids = ids_win.clone()
        target_ids[:, :-trg_len] = -100

        # torch.no_grad() skips gradient tracking: faster and lower memory, since
        # we only need the forward-pass loss, not backprop.
        with torch.no_grad():
            # Passing labels makes the model return the mean cross-entropy loss
            # for the scored tokens in this window.
            outputs = model(ids_win, labels=target_ids)
            nlls.append(outputs.loss)

        prev_end = end_loc
        # Stop once the window has reached the end of the sequence.
        if end_loc == input_ids.size(1):
            break

    # 6. Average the per-window losses, then exponentiate to get perplexity.
    #    torch.stack turns the list of scalar losses into a tensor; .mean() is the
    #    average NLL; torch.exp converts it to perplexity; .item() returns a plain float.
    return torch.exp(torch.stack(nlls).mean()).item()


if __name__ == "__main__":
    # Runnable demo - no API key needed. The first run downloads the small gpt2 model.

    # Natural clinical sentence the model should find easy to predict (low perplexity).
    in_distribution  = "The patient has a persistent dry cough and a low-grade fever lasting two weeks."
    # Random tokens the model cannot predict (high perplexity): the anomaly case.
    out_distribution = "xkcd zphqr blorf 2931 asdfgh qwerty zzx clinic table mauve"

    ppl_good = compute_perplexity(in_distribution)
    ppl_bad  = compute_perplexity(out_distribution)
    # :.2f prints each perplexity to two decimal places.
    print(f"In-distribution clinical text : perplexity = {ppl_good:.2f}")
    print(f"Out-of-distribution gibberish : perplexity = {ppl_bad:.2f}")
    print("Lower perplexity = the model finds the text predictable and in-domain.")