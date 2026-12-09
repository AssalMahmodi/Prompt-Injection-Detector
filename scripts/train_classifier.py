"""
Fine-tunes microsoft/MiniLM-L12-H384-uncased as the Layer 1b sequence classifier
of the guardrail. The paper (Sect. "Implementation and training details")
describes a comparable recipe: AdamW, learning rate 2e-5, early stopping.

Choices made here
-----------------
- max_length 256: many malicious prompts are long, and truncating them
  aggressively would discard signal.
- Class-weighted cross-entropy by default (--no_class_weights to disable): the
  data is imbalanced (injection is the minority class) and the weights keep
  the model from simply predicting "benign".
- Linear warm-up (--warmup_ratio) followed by linear decay. The warm-up length
  is converted to an explicit number of steps, and the script refuses to run if
  the installed `transformers` would silently ignore a critical argument.
- The best epoch is selected by a validation metric (--best_metric, default:
  average precision) and early stopping uses the same metric.
- Besides the Trainer's evaluation, a metrics.json is written with validation
  AP / ROC-AUC, the F1-optimal threshold chosen on VALIDATION, and the test F1
  at that threshold.

GPU / CUDA
----------
`torch.cuda.is_available()` being False usually means the installed `torch`
wheel has no CUDA support (not a hardware problem). Install a CUDA-enabled
build that matches your driver, for example:

    pip install torch --index-url https://download.pytorch.org/whl/cu130

and verify with: python -c "import torch; print(torch.cuda.is_available())"

The script prints device diagnostics on every run. Pass --device cuda to force
GPU usage and fail loudly instead of silently training on CPU.

CHECKPOINTS, PAUSE AND RESUME
-----------------------------
Checkpoints are written at the end of every epoch; --save_total_limit
(default 3) keeps the best one plus the most recent ones. Ctrl+C simply
interrupts the process (there is no graceful-stop handler), so work since the
last end-of-epoch checkpoint is lost. To continue from the latest checkpoint
in the SAME --output_dir, repeat the command with --resume (optimizer state,
LR schedule and step count are restored, not just the weights).

Each run writes its model, its test split (layer1_test_split.csv) and
metrics.json under --output_dir, so using a new --output_dir keeps runs separate.

USAGE
-----
python scripts/train_classifier.py \
    --train_file data/ahsanayub_train.csv \
    --val_file data/ahsanayub_val.csv \
    --test_file data/ahsanayub_test.csv \
    --output_dir models/injection_classifier \
    --device cuda

A single CSV with columns text,label can be passed with --data instead; the
script then makes a plain stratified 80/10/10 split (which does not protect
against near-duplicate leakage).

Requires: pip install transformers datasets scikit-learn torch pandas
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_recall_fscore_support, accuracy_score,
                             average_precision_score, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Hyperparameters that must NEVER be silently dropped. An earlier version of
# this script printed "skipping them (harmless)" for every unsupported
# TrainingArguments key, and that hid a real bug: on a newer transformers
# release `warmup_ratio` was dropped, so training ran with NO warmup while the
# command line (and the log header) suggested otherwise.
CRITICAL_TRAINING_ARGS = {
    "learning_rate", "num_train_epochs", "per_device_train_batch_size",
    "weight_decay", "warmup_steps", "save_strategy",
    "load_best_model_at_end", "metric_for_best_model",
}


def filter_training_args(desired, accepted, critical=CRITICAL_TRAINING_ARGS):
    """Keep only keys the installed transformers accepts; raise if a critical
    hyperparameter would be dropped, or if neither eval-strategy name exists."""
    kept = {k: v for k, v in desired.items() if k in accepted}
    dropped = set(desired) - set(kept)
    lost_critical = dropped & critical
    if lost_critical:
        raise RuntimeError(
            f"The installed transformers does not accept critical TrainingArguments "
            f"{sorted(lost_critical)}; refusing to train with them silently ignored.")
    if not ({"eval_strategy", "evaluation_strategy"} & set(kept)):
        raise RuntimeError("Neither eval_strategy nor evaluation_strategy is accepted.")
    return kept, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None,
                         help="CSV with columns: text,label. The script will split "
                              "this itself (80/10/10, stratified on label). Mutually "
                              "exclusive with --train_file/--val_file/--test_file.")
    parser.add_argument("--train_file", default=None,
                         help="Pre-split train CSV (columns: text,label). Use this "
                              "(with --val_file and --test_file) when the split was "
                              "already done upstream with group-awareness, e.g. by "
                              "data_prep_ahsanayub.py or data_prep_combined.py -- "
                              "doing a fresh random split here would undo that "
                              "near-duplicate-safe grouping.")
    parser.add_argument("--val_file", default=None, help="Pre-split validation CSV.")
    parser.add_argument("--test_file", default=None, help="Pre-split test CSV.")
    parser.add_argument("--base_model", default="microsoft/MiniLM-L12-H384-uncased")
    parser.add_argument("--output_dir", default="models/injection_classifier")
    parser.add_argument("--epochs", type=int, default=10,
                         help="Raised from the paper's 3 to 10 by default -- with "
                              "early stopping (see --early_stopping_patience) this "
                              "just means 'train until it stops improving, up to 10', "
                              "not 'always run all 10'.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5,
                         help="2e-5 is the paper's value, tuned for large datasets "
                              "with many steps per epoch. For smaller runs (e.g. "
                              "~10k rows) try 3e-5 to 5e-5 instead -- see the "
                              "module docstring for the reasoning.")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                         help="Fraction of total training steps spent linearly "
                              "ramping the learning rate up from 0 to --lr, before "
                              "the normal linear decay schedule takes over. "
                              "Without this (the previous default), AdamW's moment "
                              "estimates are unreliable in the first few steps, "
                              "right when the randomly-initialized classifier head "
                              "produces the largest, noisiest gradients -- this is "
                              "the most likely cause of the loss oscillation seen "
                              "in early training logs for this project. 0.1 = 10%% "
                              "of steps are warmup, a standard default.")
    parser.add_argument("--early_stopping_patience", type=int, default=5,
                         help="Raised from 2 to 5: with --epochs raised to 10, a "
                              "patience of 2 was stopping training too early "
                              "relative to the noisier, slower-converging loss "
                              "curve seen on this larger/more diverse dataset.")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                         help="AdamW weight decay. Raise to 0.05-0.1 if validation "
                              "loss rises while training loss keeps falling.")
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                         help="Label smoothing for the cross-entropy loss (0 = off). "
                              "0.05-0.1 discourages over-confident memorization, "
                              "which helps when training labels are noisy.")
    parser.add_argument("--dropout", type=float, default=None,
                         help="If set, overrides hidden_dropout_prob and "
                              "attention_probs_dropout_prob of the base model "
                              "(MiniLM default is 0.1). Try 0.2-0.3 against overfitting.")
    parser.add_argument("--best_metric", default="ap",
                         choices=["ap", "roc_auc", "f1", "loss"],
                         help="Metric used to pick the best epoch (and for early "
                              "stopping). 'ap' (average precision / PR-AUC) and "
                              "'roc_auc' are threshold-free. 'f1' is computed at "
                              "argmax (threshold 0.5) and is unstable: it can pick a "
                              "degenerate epoch that predicts almost every example "
                              "as injection.")
    parser.add_argument("--max_train_rows", type=int, default=0,
                         help="0 = use every training row. Otherwise randomly keep this "
                              "many (seeded). Useful for quick, cheap trial runs.")
    parser.add_argument("--max_val_rows", type=int, default=0,
                         help="Same, for the validation set (0 = all). Evaluation also "
                              "costs time on large validation sets.")
    parser.add_argument("--seed", type=int, default=42,
                         help="Training seed (init of the classifier head, data order, "
                              "dropout). Fix it when comparing configurations; vary it "
                              "to measure run-to-run noise.")
    parser.add_argument("--eval_threshold", type=float, default=0.5,
                         help="Probability threshold used for the precision/recall/F1/"
                              "accuracy printed during training and in the final test "
                              "evaluation (default 0.5 = the old argmax behaviour). It "
                              "does NOT change the trained model, and with the default "
                              "--best_metric ap it does not change which epoch is kept. "
                              "The threshold used at inference is a separate setting: "
                              "PROMPTGUARD_CLF_THRESHOLD / config.py.")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--use_class_weights", action="store_true", default=True)
    parser.add_argument("--no_class_weights", dest="use_class_weights", action="store_false")
    parser.add_argument("--resume", action="store_true",
                         help="Resume from the latest checkpoint-* found in "
                              "--output_dir (picked by highest step number), "
                              "continuing optimizer/scheduler/step state exactly, "
                              "not just reloading the model weights.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                         help="'auto' uses CUDA if available, else CPU. 'cuda' forces GPU and "
                              "errors out loudly if none is found (use this to catch a broken "
                              "CUDA install instead of silently falling back to CPU).")
    parser.add_argument("--save_total_limit", type=int, default=3,
                         help="Checkpoint retention. HF Trainer keeps the N most recent "
                              "checkpoints by this limit, and additionally always preserves the "
                              "best checkpoint (load_best_model_at_end=True) even if it falls "
                              "outside that window. With the default of 3 and only 3 epochs here, "
                              "this effectively means: the best checkpoint + the last 2.")
    args = parser.parse_args()

    pre_split_mode = bool(args.train_file or args.val_file or args.test_file)
    if pre_split_mode and args.data:
        raise ValueError("Pass either --data OR --train_file/--val_file/--test_file, not both.")
    if pre_split_mode and not (args.train_file and args.val_file and args.test_file):
        raise ValueError("When using pre-split files, --train_file, --val_file and "
                          "--test_file must ALL be provided.")
    if not pre_split_mode and not args.data:
        raise ValueError("Must provide either --data or all of "
                          "--train_file/--val_file/--test_file.")

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        EarlyStoppingCallback,
        set_seed,
    )
    set_seed(args.seed)

    # --- GPU / CUDA diagnostics (printed unconditionally, so a silent CPU
    # fallback is never invisible) ---
    print("=== Device diagnostics ===")
    print(f"torch version:        {torch.__version__}")
    print(f"torch built with CUDA: {torch.version.cuda}")  # None if this is a CPU-only wheel
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device:            {torch.cuda.get_device_name(0)}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Requested --device cuda, but torch.cuda.is_available() is False. "
            "This almost always means the installed `torch` build has no CUDA support "
            "(torch.version.cuda printed above is None) rather than a hardware/driver problem. "
            "Reinstall torch from the CUDA-specific index matching your driver's CUDA major "
            "version, e.g. for a CUDA 13.x driver (NVIDIA drivers are backward compatible "
            "within the same major version, so either of these works):\n"
            "    pip uninstall torch\n"
            "    pip install torch --index-url https://download.pytorch.org/whl/cu130\n"
            "or:\n"
            "    pip install torch --index-url https://download.pytorch.org/whl/cu132\n"
            "Verify afterwards with: python -c \"import torch; print(torch.cuda.is_available())\""
        )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}\n")

    if pre_split_mode:
        print(f"Loading PRE-SPLIT files (group-aware split assumed already done upstream):")
        print(f"  train: {args.train_file}")
        print(f"  val:   {args.val_file}")
        print(f"  test:  {args.test_file}")
        train_df = pd.read_csv(args.train_file).dropna(subset=["text", "label"])
        val_df = pd.read_csv(args.val_file).dropna(subset=["text", "label"])
        test_df = pd.read_csv(args.test_file).dropna(subset=["text", "label"])
        for d in (train_df, val_df, test_df):
            d["label"] = d["label"].astype(int)
    else:
        df = pd.read_csv(args.data).dropna(subset=["text", "label"])
        df["label"] = df["label"].astype(int)
        print("No pre-split files given -- doing a plain random 80/10/10 split here. "
              "NOTE: if this data contains near-duplicate template families (check "
              "with a dedup tool first), this plain split can leak them across "
              "train/val/test -- prefer --train_file/--val_file/--test_file from a "
              "group-aware data_prep script when that risk applies.")
        train_df, temp_df = train_test_split(
            df, test_size=0.2, stratify=df["label"], random_state=42
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
        )

    if args.max_train_rows and len(train_df) > args.max_train_rows:
        train_df = train_df.sample(args.max_train_rows, random_state=args.seed).reset_index(drop=True)
        print(f"[subsample] train reduced to {len(train_df)} rows")
    if args.max_val_rows and len(val_df) > args.max_val_rows:
        val_df = val_df.sample(args.max_val_rows, random_state=args.seed).reset_index(drop=True)
        print(f"[subsample] val reduced to {len(val_df)} rows")

    print(f"Train/Val/Test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    print(f"Train label balance:\n{train_df['label'].value_counts()}")

    class_weights_tensor = None
    if args.use_class_weights:
        cw = compute_class_weight(
            class_weight="balanced", classes=np.array([0, 1]), y=train_df["label"].values
        )
        class_weights_tensor = torch.tensor(cw, dtype=torch.float)
        print(f"Using class weights (0=benign, 1=injection): {cw}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    class InjectionDataset(Dataset):
        def __init__(self, frame):
            self.texts = frame["text"].tolist()
            self.labels = frame["label"].tolist()

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                padding="max_length",
                max_length=args.max_length,
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in enc.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    train_ds = InjectionDataset(train_df)
    val_ds = InjectionDataset(val_df)
    test_ds = InjectionDataset(test_df)

    model_kwargs = {"num_labels": 2}
    if args.dropout is not None:
        model_kwargs["hidden_dropout_prob"] = args.dropout
        model_kwargs["attention_probs_dropout_prob"] = args.dropout
        print(f"Overriding dropout -> {args.dropout}")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, **model_kwargs
    )
    model.to(device)  # explicit placement; Trainer also re-confirms this via its own device resolution

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        # P(injection) = softmax(logits)[:, 1]
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        p1 = probs[:, 1]
        # Decision rule used for the REPORTED precision/recall/f1/accuracy.
        # --eval_threshold 0.5 reproduces the old argmax behaviour exactly.
        # This changes the logged numbers only, never the trained weights.
        preds = (p1 >= args.eval_threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", zero_division=0
        )
        acc = accuracy_score(labels, preds)
        try:
            ap = average_precision_score(labels, p1)
            auc = roc_auc_score(labels, p1)
        except ValueError:  # only one class present in this eval split
            ap, auc = 0.0, 0.0
        return {"accuracy": acc, "precision": precision, "recall": recall,
                "f1": f1, "ap": ap, "roc_auc": auc}

    class WeightedTrainer(Trainer):
        """Overrides the loss to apply class weights (imbalanced 83/17 split)."""

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            weight = class_weights_tensor.to(logits.device) if class_weights_tensor is not None else None
            loss_fct = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
            loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    # Build the desired training arguments as a plain dict first, then filter
    # to only the keys the installed `transformers` version actually accepts.
    # This avoids hard-crashing on every minor rename/removal across versions
    # (e.g. logging_dir, eval_strategy vs evaluation_strategy, etc.) -- any
    # unsupported key is silently dropped with a printed notice instead of
    # crashing the whole run.
    import inspect

    steps_per_epoch = -(-len(train_df) // args.batch_size)  # ceil division
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(total_steps * args.warmup_ratio))

    desired_training_args = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "weight_decay": args.weight_decay,
        "warmup_steps": warmup_steps,  # explicit int: warmup_ratio was removed in newer transformers
        "eval_strategy": "epoch",
        "evaluation_strategy": "epoch",  # older transformers name; one of the two will be accepted
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": {"ap": "ap", "roc_auc": "roc_auc", "f1": "f1", "loss": "loss"}[args.best_metric],
        "logging_dir": os.path.join(args.output_dir, "logs"),
        "logging_steps": 10,
        "report_to": [],
        # --- checkpoint retention policy: best + last 2 ---
        # HF Trainer deletes checkpoints beyond this count, ordered by recency,
        # EXCEPT it always keeps the current best checkpoint when
        # load_best_model_at_end=True, even if that checkpoint is older than
        # the retention window. With save_total_limit=3 and the best checkpoint
        # typically among the most recent few in a short 3-epoch run, this
        # yields exactly: best checkpoint + the 2 most recent others.
        "save_total_limit": args.save_total_limit,
        # --- GPU utilization: bf16 is the preferred mixed-precision mode on
        # Ampere/Hopper GPUs (e.g. H100) -- faster and more numerically stable
        # than fp16 there. Only enabled when actually training on CUDA.
        "bf16": device.type == "cuda",
        # --- force CPU only when the user explicitly asked for --device cpu;
        # both keys are passed since the accepted name changed across
        # transformers versions (older: no_cuda, newer: use_cpu) -- the
        # inspect-based filter below keeps whichever one this version accepts.
        "no_cuda": device.type == "cpu",
        "use_cpu": device.type == "cpu",
    }

    accepted_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    filtered_training_args, dropped = filter_training_args(desired_training_args, accepted_params)
    if dropped:
        print(f"[train_classifier] Note: this transformers version does not accept "
              f"{sorted(dropped)} on TrainingArguments -- skipping them (none are critical).")
    print(f"[train_classifier] Effective schedule: lr={args.lr}, warmup_steps={warmup_steps} "
          f"of {total_steps} planned steps, weight_decay={args.weight_decay}, "
          f"label_smoothing={args.label_smoothing}, best_metric={args.best_metric}")

    training_args = TrainingArguments(**filtered_training_args)

    TrainerClass = WeightedTrainer if args.use_class_weights else Trainer

    trainer = TrainerClass(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )

    # --- resume support: find the latest checkpoint-N in output_dir (by step
    # number, not filesystem mtime, to be robust) and hand it to Trainer,
    # which restores optimizer state, LR scheduler state, and step count --
    # not just the model weights, so training genuinely continues rather than
    # restarting with a fresh optimizer. ---
    resume_from = None
    if args.resume:
        if os.path.isdir(args.output_dir):
            ckpts = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
            if ckpts:
                def _step_num(d):
                    try:
                        return int(d.split("-")[-1])
                    except ValueError:
                        return -1
                latest = max(ckpts, key=_step_num)
                resume_from = os.path.join(args.output_dir, latest)
                print(f"[resume] Continuing from {resume_from}")
            else:
                print(f"[resume] --resume passed but no checkpoint-* found in "
                      f"{args.output_dir} -- starting fresh.")
        else:
            print(f"[resume] --resume passed but {args.output_dir} doesn't exist "
                  f"yet -- starting fresh.")

    trainer.train(resume_from_checkpoint=resume_from)

    print("=== Test set evaluation (Layer 1b, MiniLM only) ===")
    metrics = trainer.evaluate(test_ds)
    print(metrics)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")

    # --- metrics.json: everything a grid search needs, with the decision
    # threshold chosen on VALIDATION and then applied unchanged to TEST ---
    import json
    from sklearn.metrics import precision_recall_curve

    def _p1(ds):
        out = trainer.predict(ds)
        logits = out.predictions[0] if isinstance(out.predictions, tuple) else out.predictions
        z = logits - logits.max(axis=1, keepdims=True)
        pr = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return pr[:, 1], out.label_ids

    def _prf(y, sc, thr):
        pred = sc >= thr
        tp = int((pred & (y == 1)).sum())
        pre = tp / max(int(pred.sum()), 1)
        rec = tp / max(int((y == 1).sum()), 1)
        return pre, rec, 2 * pre * rec / max(pre + rec, 1e-12)

    sv, yv = _p1(val_ds)
    st, yt = _p1(test_ds)
    pv, rv, tv = precision_recall_curve(yv, sv)
    f1v = 2 * pv[:-1] * rv[:-1] / np.maximum(pv[:-1] + rv[:-1], 1e-12)
    bi = int(np.argmax(f1v))
    thr_val = float(tv[bi])
    tp_, tr_, tf_ = _prf(yt, st, thr_val)
    _, _, tf05 = _prf(yt, st, 0.5)
    result = {
        "val_ap": float(average_precision_score(yv, sv)),
        "val_roc_auc": float(roc_auc_score(yv, sv)),
        "val_best_f1": float(f1v[bi]),
        "val_threshold": thr_val,
        "test_ap": float(average_precision_score(yt, st)),
        "test_roc_auc": float(roc_auc_score(yt, st)),
        "test_precision_at_val_thr": tp_,
        "test_recall_at_val_thr": tr_,
        "test_f1_at_val_thr": tf_,
        "test_f1_at_0.5": tf05,
        "best_model_checkpoint": str(trainer.state.best_model_checkpoint),
        "best_metric_value": trainer.state.best_metric,
        "epochs_run": trainer.state.epoch,
        "train_rows": int(len(train_df)),
        "args": {k: v for k, v in vars(args).items()},
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"[metrics] val_ap={result['val_ap']:.4f} val_best_f1={result['val_best_f1']:.4f} "
          f"(thr {thr_val:.3f}) -> test_f1_at_val_thr={tf_:.4f}")

    # Show which checkpoint directories survived the retention policy (for
    # a quick sanity check that save_total_limit behaved as documented).
    if os.path.isdir(args.output_dir):
        checkpoints = sorted(
            d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")
        )
        print(f"Checkpoints retained in {args.output_dir}: {checkpoints}")

    # persist the exact split so evaluate_layer1.py can reproduce the same
    # test set for the Regex-only / BERT-only / Hybrid comparison table.
    # Saved INSIDE output_dir (not a shared hardcoded parent path) so that
    # two different runs with two different --output_dir values never
    # overwrite each other's test split.
    test_split_path = os.path.join(args.output_dir, "layer1_test_split.csv")
    test_df.to_csv(test_split_path, index=False)
    print(f"Test split saved to: {test_split_path}")


if __name__ == "__main__":
    main()
