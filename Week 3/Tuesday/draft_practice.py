import pandas as pd
from drift_monitor import run_drift_check, send_alert

reference = pd.DataFrame({"input_length": [40,44,41,43,42], "rouge_l": [0.44,0.45,0.43,0.46,0.44]})
current   = pd.DataFrame({"input_length": [85,90,88,92,87], "rouge_l": [0.44,0.43,0.45,0.42,0.44]})
report = run_drift_check(reference, current)
print(report)
if report.get("needs_action"):
    send_alert(report)            # a quality column drifted -> escalate
else:
    print("Benign covariate drift, inputs moved, quality held. Keep monitoring.")