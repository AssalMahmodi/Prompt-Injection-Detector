"""
Sweeps the classifier decision threshold over a labelled split and reports
precision / recall / F1 at each value, so the operating point is chosen from
evidence rather than a hard-coded default. Run it on the VALIDATION split,
then apply the chosen threshold once to the test split.

USAGE
-----
python scripts/sweep_threshold.py --test_split data/ahsanayub_val.csv
"""

import argparse
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: lets `python scripts/x.py` run without `pip install -e .`
from promptguard.detection.semantic_classifier import IntentClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--test_split", required=True)
args = parser.parse_args()

df = pd.read_csv(args.test_split)
clf = IntentClassifier()
print(f"Classifier mode: {clf.mode}\n")

df["score"] = df["text"].apply(clf.predict)
y_true = df["label"].values

print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
best_f1, best_t = -1, None
for t in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90]:
    pred = (df["score"] > t).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    marker = ""
    if f1 > best_f1:
        best_f1, best_t = f1, t
        marker = ""
    print(f"{t:>10.2f} {p:>10.3f} {r:>10.3f} {f1:>10.3f}")

print(f"\nBest F1={best_f1:.3f} at threshold={best_t}")
print(f"\nTo use this threshold going forward:")
print(f'  PowerShell: $env:PROMPTGUARD_CLF_THRESHOLD = "{best_t}"')
print(f'  bash:       export PROMPTGUARD_CLF_THRESHOLD={best_t}')
