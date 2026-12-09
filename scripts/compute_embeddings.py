"""
Computes a 384-dim sentence embedding for every row of a CSV that has a
`text` column but no `embedding` column -- use this when the companion
embeddings dataset join (download_ahsanayub.py --with_embeddings) wasn't
available or didn't work, or for any raw CSV
that needs embeddings for dedup_utils.cluster_near_duplicates.

Uses sentence-transformers/all-MiniLM-L6-v2, the encoder behind the companion
embeddings dataset, so embeddings stay comparable whichever script made them.

CRASH-SAFE AT SCALE
--------------------
On large datasets this can take a while even on GPU. Progress is checkpointed to
disk every --checkpoint_every batches, so an interrupted run can be resumed
with --resume instead of starting over from row 0.

USAGE
-----
python scripts/compute_embeddings.py \
    --input data/ahsanayub_raw.csv \
    --output data/ahsanayub_raw_with_embeddings.csv \
    --device cuda

# if interrupted, just re-run with --resume to continue from the checkpoint:
python scripts/compute_embeddings.py \
    --input data/ahsanayub_raw.csv \
    --output data/ahsanayub_raw_with_embeddings.csv \
    --device cuda --resume
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--text_column", default="text")
    parser.add_argument("--model_name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--checkpoint_every", type=int, default=100,
                         help="save a .npy checkpoint every N batches")
    parser.add_argument("--resume", action="store_true",
                         help="continue from an existing checkpoint instead of "
                              "starting over (checkpoint path is <output>.ckpt.npy "
                              "+ <output>.ckpt.json)")
    args = parser.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    print("=== Device diagnostics ===")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but no GPU is available.")
    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    print(f"Using device: {device}")

    df = pd.read_csv(args.input)
    if args.text_column not in df.columns:
        raise ValueError(f"Column '{args.text_column}' not found. Columns: {list(df.columns)}")
    texts = df[args.text_column].fillna("").astype(str).tolist()
    n = len(texts)
    print(f"Loaded {n} rows from {args.input}")

    ckpt_npy = args.output + ".ckpt.npy"
    ckpt_json = args.output + ".ckpt.json"

    start_row = 0
    embeddings = np.zeros((n, 384), dtype=np.float32)
    if args.resume and os.path.exists(ckpt_npy) and os.path.exists(ckpt_json):
        with open(ckpt_json) as f:
            meta = json.load(f)
        start_row = meta["rows_done"]
        saved = np.load(ckpt_npy)
        embeddings[:start_row] = saved[:start_row]
        print(f"Resuming from checkpoint: {start_row}/{n} rows already done.")
    elif args.resume:
        print("--resume passed but no checkpoint found; starting from row 0.")

    print(f"Loading encoder {args.model_name} ...")
    model = SentenceTransformer(args.model_name, device=device)

    batch_size = args.batch_size
    n_batches_done_since_ckpt = 0
    for start in range(start_row, n, batch_size):
        end = min(start + batch_size, n)
        batch_vecs = model.encode(
            texts[start:end], convert_to_numpy=True, show_progress_bar=False,
            batch_size=batch_size,
        )
        embeddings[start:end] = batch_vecs
        n_batches_done_since_ckpt += 1

        if n_batches_done_since_ckpt >= args.checkpoint_every:
            np.save(ckpt_npy, embeddings)
            with open(ckpt_json, "w") as f:
                json.dump({"rows_done": end}, f)
            n_batches_done_since_ckpt = 0
            print(f"[checkpoint] {end}/{n} rows done, saved to {ckpt_npy}")
        elif (start // batch_size) % 20 == 0:
            print(f"{end}/{n} rows encoded...")

    print(f"Done encoding all {n} rows.")

    # attach as a column of python lists (so it round-trips through CSV the
    # same way as the dataset's companion embedding column, and
    # is readable by ast.literal_eval in data_prep_ahsanayub.py)
    df["embedding"] = [emb.tolist() for emb in embeddings]
    df.to_csv(args.output, index=False)
    print(f"Saved final CSV with embeddings to: {args.output}")

    # clean up checkpoint files now that the final output exists
    for f in (ckpt_npy, ckpt_json):
        if os.path.exists(f):
            os.remove(f)
    print("Checkpoint files cleaned up.")


if __name__ == "__main__":
    main()
