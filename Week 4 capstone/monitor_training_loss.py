"""
monitor_training_loss.py

Reads trainer_state.json from the training run, plots training and
validation loss, diagnoses the run (healthy, overfit or underfit), and
works out the compute cost.

    python monitor_training_loss.py
    VAST_HOURLY_RATE=0.45 python monitor_training_loss.py   # include cost in USD per hour

Outputs:
    reports/loss_curve.png
    reports/loss_diagnosis.md
    reports/trainer_state.json    (copy, so it is committed with the repo)
    reports/run_metadata.json     (copy, if present)
"""

import json
import os
import shutil
import sys
from pathlib import Path

from config import ADAPTER_DIR, REPORTS_DIR

OVERFIT_RISE = 0.05      # validation loss ends 5% or more above its minimum
UNDERFIT_DROP = 0.15     # validation loss fell by less than 15% overall
GAP_WARNING = 0.30       # final validation minus final training loss


def find_trainer_state(adapter_dir: Path) -> Path:
    """
    Locate trainer_state.json for a finished run.

    fine_tune.py calls trainer.save_state(), which writes it at the top of the
    adapter folder, so that is checked first. Otherwise the checkpoint-N
    folder with the highest N is used. Folders are sorted by the integer
    after 'checkpoint-', because alphabetical order would put checkpoint-10
    before checkpoint-5.
    """
    top = adapter_dir / "trainer_state.json"
    if top.exists():
        return top
    ckpts = sorted(adapter_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    for ck in reversed(ckpts):
        if (ck / "trainer_state.json").exists():
            return ck / "trainer_state.json"
    sys.exit(f"No trainer_state.json found in {adapter_dir.resolve()}")


def split_history(log_history: list) -> tuple:
    """
    Separate the log history into training and validation points.

    Training rows have a 'loss' key; validation rows have 'eval_loss'. The
    final summary row has 'train_loss' and 'train_runtime' but no 'loss', so
    it belongs in neither series and is returned separately.
    """
    train = [(r["step"], r["loss"]) for r in log_history if "loss" in r]
    val = [(r["step"], r["eval_loss"]) for r in log_history if "eval_loss" in r]
    summary = next((r for r in reversed(log_history) if "train_runtime" in r), {})
    return train, val, summary


def diagnose(train: list, val: list) -> dict:
    """
    Classify the run from the two loss series.

    - rise  = (final val - min val) / min val. If it is OVERFIT_RISE or more
      and the minimum came before the last evaluation, validation loss turned
      back up while training continued: OVERFIT.
    - drop  = (first val - final val) / first val. If it is below
      UNDERFIT_DROP, the model barely improved on held-out data: UNDERFIT.
    - gap   = final val - final train. A large gap is reported as a warning
      even when the run is otherwise healthy.
    Otherwise both curves fell and validation loss stayed near its minimum: HEALTHY.
    """
    if not val:
        return {"verdict": "NO VALIDATION DATA", "detail": "No eval_loss rows; validation was not monitored."}
    v_first, v_last = val[0][1], val[-1][1]
    best_step, v_min = min(val, key=lambda x: x[1])
    t_last = train[-1][1] if train else float("nan")
    rise = (v_last - v_min) / v_min
    drop = (v_first - v_last) / v_first
    gap = v_last - t_last
    if rise >= OVERFIT_RISE and best_step < val[-1][0]:
        verdict = "OVERFIT"
        detail = (f"Validation loss reached its minimum {v_min:.4f} at step {best_step}, then rose "
                  f"{rise:.1%} to {v_last:.4f} while training loss kept falling. "
                  f"load_best_model_at_end kept the step-{best_step} checkpoint.")
    elif drop < UNDERFIT_DROP:
        verdict = "UNDERFIT"
        detail = (f"Validation loss fell only {drop:.1%} ({v_first:.4f} to {v_last:.4f}). "
                  "Consider more epochs or a higher learning rate.")
    else:
        verdict = "HEALTHY"
        detail = (f"Validation loss fell {drop:.1%} ({v_first:.4f} to {v_last:.4f}) and ended "
                  f"within {rise:.1%} of its minimum.")
    return {"verdict": verdict, "detail": detail, "best_step": best_step, "best_val": v_min,
            "final_train": t_last, "final_val": v_last, "gap": gap, "gap_warning": gap > GAP_WARNING}


def plot(train: list, val: list, best_step, path: Path) -> None:
    """
    Plot both loss series against step and mark the best checkpoint.

    The training series is drawn as a thin line because it is logged every
    step and is noisy; validation points are drawn with markers because
    there are only a few of them.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if train:
        ax.plot(*zip(*train), lw=1.2, color="#4C78A8", label="Training loss")
    if val:
        ax.plot(*zip(*val), marker="o", lw=2, color="#E45756", label="Validation loss")
    if best_step is not None:
        ax.axvline(best_step, ls="--", lw=1, color="#888888", label=f"Best checkpoint (step {best_step})")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("QLoRA fine-tuning: training vs validation loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def compute_cost(summary: dict) -> tuple:
    """
    Return (hours, cost_usd or None).

    hours = train_runtime seconds / 3600 from the trainer summary row.
    cost  = hours x VAST_HOURLY_RATE, if that environment variable is set.
    This covers training time only. The memo should quote the actual Vast
    bill, which also includes setup, merge, evaluation and storage.
    """
    hours = summary.get("train_runtime", 0) / 3600
    rate = os.getenv("VAST_HOURLY_RATE")
    return hours, (hours * float(rate) if rate else None)


def main() -> None:
    """Find the state file, diagnose, plot, write the report and copy the evidence files."""
    state_path = find_trainer_state(ADAPTER_DIR)
    print(f"Reading {state_path}")
    state = json.loads(state_path.read_text())
    train, val, summary = split_history(state["log_history"])
    d = diagnose(train, val)
    REPORTS_DIR.mkdir(exist_ok=True)
    plot(train, val, d.get("best_step"), REPORTS_DIR / "loss_curve.png")
    shutil.copy(state_path, REPORTS_DIR / "trainer_state.json")
    meta = ADAPTER_DIR / "run_metadata.json"
    if meta.exists():
        shutil.copy(meta, REPORTS_DIR / "run_metadata.json")

    hours, cost = compute_cost(summary)
    rows = "\n".join(f"| {s} | {v:.4f} |" for s, v in val)
    report = f"""# Loss curve diagnosis

![Loss curve](loss_curve.png)

**Verdict: {d['verdict']}**

{d['detail']}

| Measure | Value |
|---|---|
| Final training loss | {d.get('final_train', float('nan')):.4f} |
| Final validation loss | {d.get('final_val', float('nan')):.4f} |
| Best validation loss | {d.get('best_val', float('nan')):.4f} (step {d.get('best_step')}) |
| Validation minus training gap | {d.get('gap', float('nan')):.4f}{' (large: watch for memorisation)' if d.get('gap_warning') else ''} |
| Total steps | {state.get('global_step')} |
| Training time | {hours * 60:.1f} min |
| Training compute cost | {f'USD {cost:.2f}' if cost is not None else 'set VAST_HOURLY_RATE to calculate'} |

## Validation loss by step

| Step | Validation loss |
|---|---|
{rows}

## Rules used

- Overfit: validation loss ends {OVERFIT_RISE:.0%} or more above its minimum, and the minimum came before the last evaluation.
- Underfit: validation loss fell less than {UNDERFIT_DROP:.0%} from the first to the last evaluation.
- Healthy: neither of the above.
"""
    (REPORTS_DIR / "loss_diagnosis.md").write_text(report)
    print(f"Verdict: {d['verdict']}\n{d['detail']}")
    print(f"Wrote {REPORTS_DIR / 'loss_curve.png'} and {REPORTS_DIR / 'loss_diagnosis.md'}")


if __name__ == "__main__":
    main()
