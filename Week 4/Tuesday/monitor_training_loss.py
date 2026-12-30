# monitor_training_loss.py
# Runs locally after training. Parses trainer_state.json, compares the
# training and validation loss curves, and issues a go/no-go diagnosis.
#
# Paths are plain relative paths. Run this from the folder that holds the
# unzipped adapter:
#     cd "Week 4"
#     python monitor_training_loss.py

import glob
import json
import os

import pandas as pd

ADAPTER_DIR = "afyaplus-llama-adapter"
CLINICAL_THRESHOLD = 0.3  # Max acceptable overfitting gap for clinical use


# --------------------------- LOAD TRAINING HISTORY -----------------------
def find_trainer_state(adapter_dir: str = ADAPTER_DIR) -> str:
    """
    Locate trainer_state.json for a finished training run.

    Checks the top level of the adapter folder first, which is where it
    lands if the training script calls trainer.save_state(). Otherwise it
    looks inside the checkpoint-N subfolders that the Trainer writes every
    save_steps, and picks the one with the highest N.

    Checkpoints are sorted by the integer after 'checkpoint-' rather than
    alphabetically, because alphabetical order puts checkpoint-100 before
    checkpoint-20. The latest checkpoint is used because each one stores the
    full log history up to its own step, so the newest holds the longest
    record.
    """
    top_level = os.path.join(adapter_dir, "trainer_state.json")
    if os.path.exists(top_level):
        return top_level

    checkpoints = glob.glob(os.path.join(adapter_dir, "checkpoint-*", "trainer_state.json"))
    if not checkpoints:
        raise SystemExit(
            f"No trainer_state.json found in {os.path.abspath(adapter_dir)}\n"
            f"Searched from: {os.getcwd()}\n"
            "Run this from the folder that holds the unzipped adapter, and "
            "check the zip included the checkpoint-* folders."
        )

    def step_number(path: str) -> int:
        folder = os.path.basename(os.path.dirname(path))
        return int(folder.split("-")[-1])

    return max(checkpoints, key=step_number)


def load_history(state_path: str) -> list:
    """
    Read trainer_state.json and return its log_history list.

    log_history is the Trainer's running record: one dict per logging event,
    in the order they happened. Training events carry 'loss', evaluation
    events carry 'eval_loss', and the final summary event carries
    'train_loss' (the average over the whole run), which is why the split
    below keys on 'loss' specifically rather than any loss-like field.
    """
    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    return state["log_history"]


def split_history(history: list) -> tuple:
    """
    Separate the log history into a training table and a validation table.

    A row counts as a training row if it has 'loss' and no 'eval_loss'; a
    row counts as an evaluation row if it has 'eval_loss'. The end-of-run
    summary row has 'train_loss' but not 'loss', so it falls into neither
    and does not distort the curves.

    Returns two DataFrames: train_df with step, train_loss and epoch, and
    eval_df with step, eval_loss and epoch. Exits with a clear message if
    either is empty, because the diagnosis below needs both curves.
    """
    train_steps = [h for h in history if "loss" in h and "eval_loss" not in h]
    eval_steps = [h for h in history if "eval_loss" in h]

    if not train_steps or not eval_steps:
        raise SystemExit(
            "No training or evaluation rows found in trainer_state.json. "
            "Check that eval_strategy was set to 'steps' in TrainingArguments."
        )

    train_df = pd.DataFrame(train_steps)[["step", "loss", "epoch"]].rename(
        columns={"loss": "train_loss"}
    )
    eval_df = pd.DataFrame(eval_steps)[["step", "eval_loss", "epoch"]]
    return train_df, eval_df


# ---------------------------- INTERPRET THE CURVE ------------------------
def summarise(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    """
    Reduce the two curves to the handful of numbers the diagnosis needs.

    - final_train and final_eval are the last logged values of each curve.
    - first_eval is the first validation loss, the baseline the run is
      judged against.
    - best_eval is the lowest validation loss seen, and best_step is the
      step it occurred at, found with idxmin, which returns the row label
      of the minimum and is then used to look up that row's step.
    - gap is final_eval minus final_train. A positive gap means the model
      does better on data it trained on than on held-out data; the larger
      it is, the more the model has memorised rather than generalised.
    """
    best_row = eval_df["eval_loss"].idxmin()
    final_train = float(train_df["train_loss"].iloc[-1])
    final_eval = float(eval_df["eval_loss"].iloc[-1])

    return {
        "final_train": final_train,
        "final_eval": final_eval,
        "first_eval": float(eval_df["eval_loss"].iloc[0]),
        "best_eval": float(eval_df["eval_loss"].min()),
        "best_step": int(eval_df.loc[best_row, "step"]),
        "gap": final_eval - final_train,
    }


# ------------------------------ DIAGNOSE THE RUN -------------------------
def diagnose(stats: dict, threshold: float = CLINICAL_THRESHOLD) -> None:
    """
    Print a go/no-go verdict from the summary numbers.

    The checks run in order of severity and stop at the first that fires:

    1. Overfit: the final validation loss is higher than the first one,
       meaning held-out performance got worse over the run as a whole.
       The fix is to use the checkpoint from the step with the lowest
       validation loss.
    2. Clinical caution: validation did not get worse overall, but the gap
       between training and validation loss exceeds the threshold, so the
       model may be over-tuned to the training examples.
    3. Healthy: neither condition holds.
    """
    if stats["final_eval"] > stats["first_eval"]:
        print("\nDIAGNOSIS: Validation loss increased overall. The model has overfit.")
        print(f"ACTION: Load the checkpoint at step {stats['best_step']} and stop training there.")
    elif stats["gap"] > threshold:
        print(f"\n[CLINICAL CAUTION] Overfitting gap {stats['gap']:.4f} exceeds the "
              f"safety threshold of {threshold}.")
        print("ACTION: The model may be too tuned to training specifics. "
              "Plot the curves and review before deploying; consider higher "
              "lora_dropout or fewer epochs.")
    else:
        print("\nDIAGNOSIS: Training looks healthy. Loss curves fell together "
              "and stayed within the clinical safety limit.")
        print("ACTION: Proceed to Thursday for merge and evaluation.")


def main() -> None:
    """
    Run the full check: find the history, print both curves, print the
    summary numbers, then print the diagnosis.
    """
    state_path = find_trainer_state()
    print(f"Reading training history from: {state_path}\n")

    history = load_history(state_path)
    train_df, eval_df = split_history(history)

    print("=== TRAINING LOSS PROGRESSION ===")
    print(train_df.to_string(index=False))
    print("\n=== VALIDATION LOSS PROGRESSION ===")
    print(eval_df.to_string(index=False))

    stats = summarise(train_df, eval_df)

    print("\n=== TRAINING SUMMARY ===")
    print(f"Final training loss:   {stats['final_train']:.4f}")
    print(f"Final validation loss: {stats['final_eval']:.4f}")
    print(f"Best validation loss:  {stats['best_eval']:.4f}  (at step {stats['best_step']})")
    print(f"Overfitting gap:       {stats['gap']:.4f}")

    diagnose(stats)


if __name__ == "__main__":
    main()