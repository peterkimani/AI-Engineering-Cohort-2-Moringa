"""
fine_tune.py

QLoRA fine-tuning of Llama 3.1 8B Instruct on the Kenyan election
information-integrity dataset. Run on a rented GPU (Vast.ai), inside tmux:

    python fine_tune.py            # full run
    python fine_tune.py --smoke    # 5 steps, to test the pipeline before paying for a full run

Outputs (in ADAPTER_DIR):
    adapter_model.safetensors, adapter_config.json   the LoRA adapter
    trainer_state.json                               full loss history (save_state)
    run_metadata.json                                GPU, runtime and hyperparameters
    checkpoint-N/                                     intermediate checkpoints

HYPERPARAMETERS AND WHY
-----------------------
Quantisation
  4-bit NF4, double quantisation, bf16 compute
      NF4 is designed for normally distributed weights and keeps quality close to
      16-bit. Double quantisation also compresses the quantisation constants,
      saving about 0.4 GB. bf16 compute needs an Ampere or newer GPU (RTX 30/40,
      A-series, H100).
LoRA
  r = 16, alpha = 32 (scale alpha/r = 2)
      Rank 16 is enough capacity to learn the answer style, citation habit and
      refusal behaviour from 160 examples, without the memorisation risk of
      r = 64. alpha = 2r is the common default and keeps update size stable.
  dropout = 0.05
      Light regularisation; the dataset is small, so some dropout guards
      against overfitting without slowing learning.
  target modules = all attention and MLP projections
      Adapting q, k, v, o, gate, up and down projections spreads the changes
      across the network. This tends to beat attention-only LoRA for
      instruction tuning at little extra memory cost.
Training
  epochs = 3
      With 160 examples, 1 epoch is usually too little to learn the refusal and
      disclaimer pattern, and more than 3 risks memorising answers. The
      validation loss curve decides whether 3 was right (see
      monitor_training_loss.py).
  per-device batch = 4, gradient accumulation = 4 (effective batch 16)
      Batch 4 at 512 tokens fits a 24 GB card with gradient checkpointing.
      Accumulating to 16 gives smoother gradients. 160 / 16 = 10 steps per
      epoch, 30 steps in total.
  learning rate = 2e-4, cosine schedule, warmup ratio 0.1
      2e-4 is the standard QLoRA rate. Warmup over the first 3 steps avoids
      large early updates, and the cosine decay settles the adapter near the
      end.
  optimizer = paged_adamw_8bit
      8-bit optimiser states cut memory; paging avoids out-of-memory spikes.
  max sequence length = 512
      The longest example is about 330 tokens (data_prep.py), so 512 truncates
      nothing.
  eval and save every 5 steps; keep the best checkpoint by eval_loss
      Six validation points across 30 steps are enough to draw the curve and
      catch overfitting. load_best_model_at_end means the saved adapter comes
      from the lowest validation loss, not just the last step.
  loss on assistant tokens only (DataCollatorForCompletionOnlyLM)
      The system prompt and question are identical inputs, not something to
      learn to generate. Masking them focuses training on the answers.
  seed = 42
      Reproducible runs.
"""

import argparse
import json
import platform
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

from config import ADAPTER_DIR, BASE_MODEL, DATA_DIR, HF_TOKEN, MAX_SEQ_LEN

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NUM_EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUM = 4
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.1
EVAL_SAVE_STEPS = 5
SEED = 42

# Llama 3 chat header that starts every assistant turn. Tokens up to and
# including it are masked out of the loss. It is passed to the collator as
# token IDs, not text: the three tokens are special tokens, so their IDs are
# the same wherever they appear, whereas a text template can tokenize
# differently in context and make the collator miss it. If the smoke-test log
# shows "Could not find response key", the masking is not working.
RESPONSE_HEADER = "<|start_header_id|>assistant<|end_header_id|>"


def check_gpu() -> str:
    """
    Stop early with a clear message if the GPU cannot run this script.

    bf16 needs compute capability 8.0 or higher (Ampere). Older cards such as
    the V100 (7.0) or T4 (7.5) would fail later with a less obvious error.
    Returns the GPU name for the run metadata.
    """
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Run this on the Vast instance.")
    major, minor = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    if major < 8:
        raise SystemExit(f"{name} (compute {major}.{minor}) has no bf16 support. Rent an RTX 30/40, A-series or newer.")
    return name


def load_tokenizer():
    """
    Load the Llama 3.1 tokenizer and set a dedicated padding token.

    Llama 3.1 has no pad token. Using the end-of-sequence token for padding
    would mask the real end-of-sequence token out of the loss, and the model
    would never learn to stop. The tokenizer already contains an unused
    '<|finetune_right_pad_id|>' token for this purpose, so that is used.
    Right padding is the standard for causal LM training.
    """
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, token=HF_TOKEN)
    tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"
    return tok


def load_splits(tok):
    """
    Load train and validation JSONL files and render each example as text.

    Each 'messages' list is rendered with the model's own chat template, so
    training sees exactly the format used at inference. The rendered string
    goes in a 'text' column, which SFTTrainer reads.
    """
    ds = load_dataset("json", data_files={
        "train": str(DATA_DIR / "train.jsonl"),
        "validation": str(DATA_DIR / "val.jsonl"),
    })

    def render(example):
        return {"text": tok.apply_chat_template(example["messages"], tokenize=False)}

    return ds.map(render, remove_columns=ds["train"].column_names)


def load_model():
    """
    Load the base model in 4-bit NF4 and prepare it for k-bit training.

    prepare_model_for_kbit_training casts layer norms to fp32 for stability
    and enables input gradients, which gradient checkpointing needs.
    use_cache is switched off because the cache is incompatible with
    gradient checkpointing during training.
    """
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto",
        torch_dtype=torch.bfloat16, token=HF_TOKEN,
    )
    model.config.use_cache = False
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)


def build_trainer(model, tok, splits, smoke: bool) -> SFTTrainer:
    """
    Assemble the SFTTrainer with the hyperparameters documented above.

    In smoke mode max_steps=5 overrides the epoch count, and evaluation and
    saving happen every 2 steps, so the whole loop (train, eval, save) is
    exercised in a couple of minutes.
    """
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM",
    )
    steps = 2 if smoke else EVAL_SAVE_STEPS
    args = SFTConfig(
        output_dir=str(ADAPTER_DIR),
        num_train_epochs=NUM_EPOCHS,
        max_steps=5 if smoke else -1,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=True,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        optim="paged_adamw_8bit",
        bf16=True,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=steps,
        save_strategy="steps",
        save_steps=steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=SEED,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        packing=False,
    )
    template_ids = tok.encode(RESPONSE_HEADER, add_special_tokens=False)
    collator = DataCollatorForCompletionOnlyLM(response_template=template_ids, tokenizer=tok)
    return SFTTrainer(
        model=model, args=args, tokenizer=tok, peft_config=lora,
        train_dataset=splits["train"], eval_dataset=splits["validation"],
        data_collator=collator,
    )


def save_metadata(trainer, gpu: str, seconds: float, smoke: bool) -> None:
    """
    Write run_metadata.json next to the adapter.

    Records the GPU, wall-clock training time in seconds and hours, package
    versions and every hyperparameter, so the training report and the
    compute-cost line in the memo can quote real figures. Hours are
    seconds / 3600, rounded to 3 decimals.
    """
    import peft
    import transformers
    import trl
    meta = {
        "base_model": BASE_MODEL, "gpu": gpu, "smoke_test": smoke,
        "train_seconds": round(seconds, 1), "train_hours": round(seconds / 3600, 3),
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__,
        "hyperparameters": {
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
            "target_modules": TARGET_MODULES, "epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM, "effective_batch": BATCH_SIZE * GRAD_ACCUM,
            "learning_rate": LEARNING_RATE, "scheduler": "cosine", "warmup_ratio": WARMUP_RATIO,
            "optimizer": "paged_adamw_8bit", "max_seq_len": MAX_SEQ_LEN, "seed": SEED,
        },
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
    }
    (ADAPTER_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    """Parse arguments, train, then save the adapter, trainer state and metadata."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="run 5 steps to test the pipeline")
    smoke = parser.parse_args().smoke

    torch.manual_seed(SEED)
    gpu = check_gpu()
    print(f"GPU: {gpu} | base model: {BASE_MODEL} | smoke test: {smoke}")
    tok = load_tokenizer()
    splits = load_splits(tok)
    print(f"Train {len(splits['train'])} | validation {len(splits['validation'])}")
    model = load_model()
    trainer = build_trainer(model, tok, splits, smoke)
    trainer.model.print_trainable_parameters()

    start = time.time()
    trainer.train()
    seconds = time.time() - start

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ADAPTER_DIR))      # best adapter (load_best_model_at_end)
    tok.save_pretrained(str(ADAPTER_DIR))
    trainer.save_state()                      # writes ADAPTER_DIR/trainer_state.json
    save_metadata(trainer, gpu, seconds, smoke)
    print(f"Done in {seconds / 60:.1f} min. Adapter saved to {ADAPTER_DIR}")
    print("Next on this instance: monitor_training_loss.py, merge_model.py, verify_merge.py, "
          "evaluate_models.py. Download the results, then DESTROY the instance.")


if __name__ == "__main__":
    main()
