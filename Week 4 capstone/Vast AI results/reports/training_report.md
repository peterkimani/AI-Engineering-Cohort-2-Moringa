# Training report

## Run details

Fill these in from `reports/run_metadata.json` after training.

| Item | Value |
|---|---|
| Base model | meta-llama/Meta-Llama-3.1-8B-Instruct |
| GPU | [from run_metadata.json] |
| Training examples / validation examples | 160 / 20 |
| Total optimisation steps | 30 (10 per epoch) |
| Training time | [train_hours] h |
| Compute cost (training only) | USD [from loss_diagnosis.md] |
| Best checkpoint / best validation loss | [best_checkpoint] / [best_eval_loss] |

## Hyperparameters and justification

| Hyperparameter | Value | Why |
|---|---|---|
| Quantisation | 4-bit NF4, double quantisation, bf16 compute | Fits the 8B model on one 24 GB GPU with quality close to 16-bit |
| LoRA rank r | 16 | Enough capacity to learn style, citations and refusals from 160 examples, with less memorisation risk than r = 64 |
| LoRA alpha | 32 | alpha = 2r keeps the update scale (alpha / r = 2) at the common default |
| LoRA dropout | 0.05 | Light regularisation for a small dataset |
| Target modules | q, k, v, o, gate, up, down projections | Adapting attention and MLP layers usually beats attention-only LoRA for instruction tuning |
| Epochs | 3 | One epoch is usually too little to learn the refusal and disclaimer pattern; more risks memorising answers |
| Batch size x gradient accumulation | 4 x 4 = 16 effective | Fits 24 GB at 512 tokens with gradient checkpointing; smoother gradients |
| Learning rate | 2e-4, cosine, 10% warmup | Standard QLoRA rate; warmup avoids large early updates |
| Optimiser | paged_adamw_8bit | Lower memory; paging avoids out-of-memory spikes |
| Max sequence length | 512 | Longest example is about 330 tokens, so nothing is truncated |
| Eval/save interval | every 5 steps, keep best by eval_loss | Six validation points to draw the curve; the saved adapter is the best one |
| Loss masking | assistant tokens only | System prompt and question are inputs, not targets |
| Seed | 42 | Reproducibility |

## Loss curve analysis

![Loss curve](loss_curve.png)

Full output: `loss_diagnosis.md`. Evidence: `trainer_state.json`.

**Diagnosis: [HEALTHY / OVERFIT / UNDERFIT]**

Write 3 to 5 sentences using the Tuesday patterns:

- **Healthy:** both curves fall and the validation loss flattens close to the training loss.
- **Overfit:** training loss keeps falling while validation loss reaches a minimum and then rises. The gap widens. The fix is fewer epochs, more dropout or more data. `load_best_model_at_end` already kept the best checkpoint.
- **Underfit:** both losses stay high or barely fall. The fix is more epochs, a higher learning rate or a higher rank.

[Your diagnosis: what the curves did, the numbers at the start, at the minimum and at the end, the gap between the curves, and what you would change next time.]
