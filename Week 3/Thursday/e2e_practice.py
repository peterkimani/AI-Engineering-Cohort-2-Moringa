from lab7_integrated_pipeline import run_monitored_inference

cases = [
    ("Summarise the intake note.",     "Two-week cough; refer to respiratory clinic."),
    ("List the medications mentioned.", "Paracetamol 500mg; amoxicillin 250mg."),
]
for q, ref in cases:
    r = run_monitored_inference(q, ref)
    print(f"{r['rid'][:8]}  judge={r['judge_overall']}  cost=${r['cost_usd']:.5f}")
# One request id ties cost and quality together, so you can later ask
# "were the priciest requests also the lowest quality?", the point of the pipeline.