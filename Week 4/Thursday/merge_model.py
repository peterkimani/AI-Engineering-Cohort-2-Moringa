# merge_model.py
# Runs locally. Folds the trained LoRA adapter into the base model,
# producing one standard deployable model with no PEFT overhead.
# Requires ~25GB free disk (the base model download alone is ~16GB).
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

BASE_MODEL   = "meta-llama/Meta-Llama-3.1-8B-Instruct"
ADAPTER_PATH = "./afyaplus-llama-adapter"
MERGED_PATH  = "./afyaplus-llama-merged"

# STEP 1: Load the base model in fp16, NOT 4-bit.
# Merging into quantised weights bakes rounding error into the result;
# a one-time fp16 merge keeps full fidelity. CPU is fine: no GPU needed.
print("Loading base model for merging (downloads ~16GB on first run)...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="cpu",
)

# STEP 2: Layer the LoRA adapter on top of the base model
print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

# STEP 3: Merge and unload.
# For every adapted layer: W_merged = W_original + B x A x (alpha / r).
# The adapter matrices are then discarded entirely.
print("Merging adapter weights into base model...")
model = model.merge_and_unload()

# STEP 4: Save the merged model plus its tokeniser
print(f"Saving merged model to {MERGED_PATH}...")
model.save_pretrained(MERGED_PATH)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.save_pretrained(MERGED_PATH)

print("Merge complete.")
print(f"Merged model saved to: {MERGED_PATH}")
print("You can delete the adapter folder now if disk space is tight.")