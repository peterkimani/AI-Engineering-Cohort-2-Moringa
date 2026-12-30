"""
merge_model.py

Folds the trained LoRA adapter into the base model, producing one standard
model folder with no PEFT dependency at inference time.

    python merge_model.py

Run it on the Vast instance (base weights are already cached there) or on a
machine with at least 20 GB of free RAM and about 35 GB of free disk.
"""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import ADAPTER_DIR, BASE_MODEL, HF_TOKEN, MERGED_DIR


def load_base():
    """
    Load the base model in bf16, not 4-bit.

    Merging into quantised weights would bake rounding error into the result.
    A one-time 16-bit merge keeps full precision. On a GPU the model goes to
    the GPU; otherwise it loads on CPU, which is slower but works.
    """
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    return AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map=device_map, token=HF_TOKEN)


def merge(base):
    """
    Apply the adapter and merge it into the base weights.

    For every adapted layer the merged weight is
        W_merged = W_base + (alpha / r) x B x A
    where A and B are the low-rank adapter matrices. merge_and_unload()
    performs this sum and removes the adapter modules, leaving a plain
    transformers model.
    """
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    return model.merge_and_unload()


def main() -> None:
    """Merge, save the model in safetensors shards with the tokenizer, and print the size."""
    if not (ADAPTER_DIR / "adapter_config.json").exists():
        raise SystemExit(f"No adapter at {ADAPTER_DIR}. Run fine_tune.py first or set ADAPTER_DIR.")
    print(f"Loading base model {BASE_MODEL} ...")
    base = load_base()
    print(f"Merging adapter from {ADAPTER_DIR} ...")
    merged = merge(base)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(MERGED_DIR), safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(str(ADAPTER_DIR)).save_pretrained(str(MERGED_DIR))
    size_gb = sum(f.stat().st_size for f in MERGED_DIR.glob("*.safetensors")) / 1e9
    print(f"Merged model saved to {MERGED_DIR} ({size_gb:.1f} GB). Next: python verify_merge.py")


if __name__ == "__main__":
    main()
