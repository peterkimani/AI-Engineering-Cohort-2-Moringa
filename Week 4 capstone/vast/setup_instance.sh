#!/usr/bin/env bash
# Run once on a fresh Vast instance, from the repo folder:
#   bash vast/setup_instance.sh
# Installs the pinned stack and checks GPU, disk, versions and Llama access
# before you spend money on training.
set -euo pipefail

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

echo "== Disk (need about 80 GB free) =="
df -h /workspace 2>/dev/null || df -h .

echo "== Installing requirements =="
pip install --no-cache-dir -r requirements.txt
pip check || echo "pip check reported issues: read them before continuing"

echo "== Versions =="
python - <<'PY'
import numpy, scipy, torch, transformers, trl, peft, bitsandbytes
print("numpy", numpy.__version__, "| scipy", scipy.__version__, "| torch", torch.__version__)
print("transformers", transformers.__version__, "| trl", trl.__version__, "| peft", peft.__version__,
      "| bitsandbytes", bitsandbytes.__version__)
assert numpy.__version__.startswith("1."), "NumPy 2 installed: run pip install 'numpy<2'"
print("CUDA available:", torch.cuda.is_available())
PY

echo "== Environment =="
[ -f .env ] && echo ".env found" || echo "No .env: copy .env.example to .env and fill in HF_TOKEN and OPENAI_API_KEY"

echo "== Llama 3.1 access =="
python - <<'PY'
from config import BASE_MODEL, HF_TOKEN
from huggingface_hub import hf_hub_download
hf_hub_download(BASE_MODEL, "config.json", token=HF_TOKEN)
print("Access OK for", BASE_MODEL)
PY

echo "Setup complete. Next: tmux new -s train, then bash vast/run_pipeline.sh"
