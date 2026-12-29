import pandas as pd
import numpy as np
import random

# Fix the seeds for Python's `random` and NumPy's RNG so every run produces
# identical "random" data. Both are seeded because the code uses both:
# `random` picks questions and token counts, NumPy draws the normal values.
random.seed(42); np.random.seed(42)

# ---------------------------------------------------------------------------
# REFERENCE DATASET
# Simulates the baseline: the queries and model performance seen during
# pre-deployment evaluation, when the questions were simple and routine.
# ---------------------------------------------------------------------------
reference_questions = [
    "What documents do I need for a standard clinical lab screening?",
    "How long does it take to process outpatient laboratory results?",
    "Can I book an inpatient clinical appointment online?",
]

reference_data = []
for i in range(200):  # build 200 synthetic interaction records
    # Pick one of the three simple questions at random (with replacement)
    q = random.choice(reference_questions)
    reference_data.append({
        "question": q,
        # Input feature: question length measured as a word count
        "input_length": len(q.split()),
        # Quality metric: ROUGE-L score drawn from a normal distribution
        # (mean 0.42, std 0.05), rounded to 4 decimals
        "rouge_l":    round(np.random.normal(0.42, 0.05), 4),
        # Performance metric: response latency in ms (mean 800, std 100),
        # rounded to a whole number
        "latency_ms": round(np.random.normal(800, 100), 0),
        # Cost metric: tokens used, uniform integer between 150 and 300
        "token_count": random.randint(150, 300),
    })

# ---------------------------------------------------------------------------
# PRODUCTION DATASET
# Simulates the same system three months after launch. Real users now ask
# harder, more complex clinical questions, so inputs and outputs have drifted.
# ---------------------------------------------------------------------------
# Keep the original 3 questions and add 3 new, longer and more complex ones
# (triage, policy changes, chronic care planning)
production_questions = reference_questions + [
    "My infant has a sudden rash and high fever - what are my triage options?",
    "Has the new MoH policy changed our clinical referral rules?",
    "I need to restructure an emergency chronic care plan.",
]

production_data = []
for i in range(200):  # again 200 records, so the two datasets are the same size
    q = random.choice(production_questions)
    production_data.append({
        "question": q,
        # Word count shifts because the new questions are longer
        "input_length": len(q.split()),
        # Quality has degraded: lower mean (0.33 vs 0.42) and more spread
        # (0.08 vs 0.05), meaning less consistent answers
        "rouge_l":    round(np.random.normal(0.33, 0.08), 4),
        # Slower and more variable: mean 1100 ms (up from 800), std 200
        "latency_ms": round(np.random.normal(1100, 200), 0),
        # Longer responses: 200 to 450 tokens (up from 150 to 300)
        "token_count": random.randint(200, 450),
    })

# Convert the lists of dictionaries into DataFrames (one row per record)
reference_df = pd.DataFrame(reference_data)
production_df = pd.DataFrame(production_data)

# Save both to CSV (index=False leaves out the pandas row numbers) so they can
# be loaded later by a drift-detection or monitoring step
reference_df.to_csv("reference_data.csv", index=False)
production_df.to_csv("production_data.csv", index=False)