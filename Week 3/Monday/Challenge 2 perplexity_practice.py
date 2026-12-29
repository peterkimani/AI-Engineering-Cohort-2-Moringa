# perplexity_practice.py
# Quick practice: run two short strings through compute_perplexity to feel how
# the score reacts to in-domain vs out-of-domain text. Perplexity is only a
# within-model comparison, so both lines must be scored by the same model.

from perplexity_lab import compute_perplexity  # Reuse the function built in the lab

# Two inputs from different domains, scored by the same (health-leaning) GPT-2.
samples = {
    "familiar clinical":     "Take one tablet twice daily after meals for five days.",
    "out-of-domain finance": "Quarterly EBITDA margins compressed amid FX headwinds.",
}

# Score each and print on an aligned line. {label:22} pads the label to 22 chars
# so the numbers line up; {:.1f} shows one decimal place.
for label, text in samples.items():
    print(f"{label:22} perplexity = {compute_perplexity(text):.1f}")

# The finance line should score higher: it is less predictable for this model.
# A perplexity that climbs over time in production is an early drift signal.