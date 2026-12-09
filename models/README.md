# models/

Trained models are **not** committed. `scripts/train_classifier.py --output_dir models/<name>` writes the
weights, tokenizer, `layer1_test_split.csv` and `metrics.json` here. Point the guardrail at a model with
`export PROMPTGUARD_CLF_MODEL_PATH=models/<name>`.
