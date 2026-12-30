# Training report

## Run details

| Item | Value |
|---|---|
| Base model | meta-llama/Meta-Llama-3.1-8B-Instruct |
| GPU | NVIDIA GeForce RTX 4090 (48 GB variant), Vast.ai |
| Software | Python 3.12.16, torch 2.14.1+cu132, transformers 4.44.2, trl 0.9.6, peft 0.12.0 |
| Training / validation examples | 160 / 20 |
| Example length (Llama 3.1 tokenizer) | 218 to 280 tokens, median 246 (`data/validation_report.txt`) |
| Trainable parameters | 41,943,040 of 8,072,204,288 (0.52%) |
| Total optimisation steps | 30 (10 per epoch, 3 epochs) |
| Training time | 88.8 seconds (1.5 minutes, 0.025 hours) |
| Compute cost (training only) | USD 0.02 (from `loss_diagnosis.md`, using the instance's hourly rate) |
| Best checkpoint / best validation loss | checkpoint-30 / 1.3770 |
| Final training loss (step 30) / mean training loss | 1.2102 / 1.5532 |

**Smoke test first.** A 5-step smoke test ran before the full run (`outputs/smoke_test.log`). It downloaded the model, trained, evaluated (validation loss 2.343 to 1.929) and saved an adapter. The log contains no "Could not find response key" warning, so loss masking on the assistant turns was working.

## Hyperparameters and justification

| Hyperparameter | Value | Why |
|---|---|---|
| Quantisation | 4-bit NF4, double quantisation, bf16 compute | Fits the 8B model on one GPU with quality close to 16-bit. The RTX 4090 (Ada) supports bf16 |
| LoRA rank r | 16 | Enough capacity to learn style, citations and refusals from 160 examples, with less memorisation risk than r = 64. Trains only 0.52% of the parameters |
| LoRA alpha | 32 | alpha = 2r keeps the update scale (alpha / r = 2) at the common default |
| LoRA dropout | 0.05 | Light regularisation for a small dataset |
| Target modules | q, k, v, o, gate, up, down projections | Adapting attention and MLP layers usually beats attention-only LoRA for instruction tuning |
| Epochs | 3 | One epoch is usually too little to learn the refusal and disclaimer pattern; more risks memorising answers (see the loss analysis below) |
| Batch size x gradient accumulation | 4 x 4 = 16 effective | Fits comfortably with gradient checkpointing; smoother gradients; 160 / 16 = 10 steps per epoch |
| Learning rate | 2e-4, cosine, 10% warmup | Standard QLoRA rate. Warmup covered the first 3 steps (the rate reached 2e-4 at step 3), then decayed to 0 by step 30 |
| Optimiser | paged_adamw_8bit | Lower memory; paging avoids out-of-memory spikes |
| Max sequence length | 512 | The longest example is 280 tokens, so nothing is truncated |
| Eval/save interval | every 5 steps, keep best by eval_loss | Six validation points to draw the curve; `load_best_model_at_end` keeps the best checkpoint |
| Loss masking | assistant tokens only | System prompt and question are inputs, not targets |
| Seed | 42 | Reproducibility |

## Loss curve analysis

![Loss curve](loss_curve.png)

Full output: `loss_diagnosis.md`. Evidence: `trainer_state.json`, `run_metadata.json`.

| Step | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|
| Training loss | 2.075 | 1.747 | 1.357 | 1.344 | 1.165 | 1.210 |
| Validation loss | 1.791 | 1.507 | 1.429 | 1.379 | 1.382 | 1.377 |

**Diagnosis: HEALTHY, with an early sign of memorisation in the third epoch**

1. **Both curves fell sharply in the first epoch.** Training loss dropped from 2.83 at step 1 to about 1.75 by step 10, and validation loss fell from 1.79 at step 5 to 1.51 at step 10. This is the model learning the answer format: house style, citations, the refusal pattern and the fixed disclaimer.
2. **Validation loss fell 23.1% overall** (1.791 to 1.377), and it ended at its minimum. It never rose, so the run does not meet the overfitting rule (validation loss ending 5% or more above its minimum). It fell well over the 15% underfitting threshold. By the Tuesday patterns, this is a healthy run.
3. **Validation loss flattened after step 20,** moving only between 1.379, 1.382 and 1.377, a change under 0.3%. Training loss kept falling in epoch 3: it averaged about 1.16 over steps 21 to 30, against about 1.34 over steps 16 to 20, and reached a low of 1.08 at step 29. So the gap between the curves widened from about 0.04 at step 20 to 0.17 at step 30. The third epoch improved fit on the training examples without improving held-out performance: the model was starting to memorise.
4. **The spike at step 10** (training loss 1.75, gradient norm 3.65) is a single noisy batch at the end of epoch 1. It recovered immediately (0.76 at step 11) and is not a sign of instability.
5. **The best checkpoint (step 30) is effectively tied with step 20.** The difference in validation loss is 0.0024.

**What I would change next time:**
- Train for 2 epochs, or add early stopping with a patience of one evaluation. That would give the same validation loss with less memorisation risk and a third less compute.
- Improve factual recall with more verified examples per fact (several phrasings of each article or section) rather than more epochs. The validation loss floor of about 1.38 matches the evaluation finding: the model predicts the format well but not the exact details, such as section numbers.
- Pass `use_reentrant=False` for gradient checkpointing to silence the PyTorch warning in the log. It did not affect this run.