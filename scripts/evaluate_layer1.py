"""
Layer 1 evaluation - reproduces the paper's Table 6 comparison:
    Regex-only | Classifier-only (MiniLM) | Hybrid (Regex OR Classifier)

Uses the EXACT held-out test split saved by scripts/train_classifier.py
(layer1_test_split.csv) so numbers are apples-to-apples with the training run.

USAGE
-----
export PROMPTGUARD_CLF_MODEL_PATH=models/injection_classifier
python scripts/evaluate_layer1.py --test_split models/layer1_test_split.csv
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

from promptguard.detection.regex_detector import regex_filter
from promptguard.detection.semantic_classifier import IntentClassifier
from promptguard.config import settings


def report(name, y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    print(f"--- {name} ---")
    print(f"Accuracy={acc:.3f}  Precision={p:.3f}  Recall={r:.3f}  F1={f1:.3f}")
    print(f"Confusion matrix [ [TN FP] [FN TP] ]:\n{cm}")
    print()
    return {"name": name, "accuracy": acc, "precision": p, "recall": r, "f1": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_split", required=True,
                        help="CSV with columns text,label (e.g. <model_dir>/layer1_test_split.csv)")
    parser.add_argument("--threshold", type=float, default=None,
                         help="override settings.CLASSIFIER_THRESHOLD for this run")
    args = parser.parse_args()

    threshold = args.threshold if args.threshold is not None else settings.CLASSIFIER_THRESHOLD

    df = pd.read_csv(args.test_split)
    y_true = df["label"].astype(int).tolist()
    print(f"Loaded {len(df)} test examples "
          f"({sum(y_true)} injection / {len(y_true) - sum(y_true)} benign)\n")

    # --- Regex-only ---
    regex_pred = df["text"].apply(regex_filter).astype(int).tolist()
    results = [report("Regex-only", y_true, regex_pred)]

    # --- Classifier-only (MiniLM, fine-tuned) ---
    clf = IntentClassifier()
    if clf.mode != "finetuned":
        print("!!! WARNING: no fine-tuned model found at "
              f"'{settings.CLASSIFIER_MODEL_PATH}'. Run scripts/train_classifier.py "
              "first, then set PROMPTGUARD_CLF_MODEL_PATH. Falling back to "
              "embedding-similarity mode for this run -- these numbers are NOT "
              "representative of the paper's fine-tuned Layer 1b.\n")
    scores = df["text"].apply(clf.predict)
    clf_pred = (scores > threshold).astype(int).tolist()
    results.append(report(f"Classifier-only ({clf.mode}, threshold={threshold})", y_true, clf_pred))

    # --- Hybrid: Regex OR Classifier (Eq. 10) ---
    hybrid_pred = [int(r or c) for r, c in zip(regex_pred, clf_pred)]
    results.append(report("Hybrid (Regex OR Classifier)", y_true, hybrid_pred))

    print("=== Summary (paper's Table 6 format) ===")
    print(f"{'Model':35s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s}")
    for r in results:
        print(f"{r['name']:35s} {r['precision']:>10.3f} {r['recall']:>10.3f} {r['f1']:>10.3f}")


if __name__ == "__main__":
    main()
