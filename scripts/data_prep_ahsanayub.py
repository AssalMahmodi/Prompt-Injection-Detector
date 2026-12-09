"""
Data preparation for ahsanayub/malicious-prompts. The dataset's `label`
column is used as published.

PIPELINE
--------
1. Load the raw CSV (from download_ahsanayub.py; the dataset's own train+test
   are merged into one pool -- its original split is not reused).
2. Normalize text (the same promptguard.preprocessing.normalize used at inference).
3. Exact-duplicate removal.
4. Near-duplicate CLUSTERING via cosine similarity of sentence embeddings
   (GPU-accelerated via promptguard.dedup_utils.cluster_near_duplicates). The
   dataset is heavily template-generated, so near-copies would otherwise
   leak across splits.
5. GroupShuffleSplit over the clusters (80/10/10 of the GROUPS; the fractions
   apply to groups, not rows, so row shares can deviate when group sizes are
   very uneven). No near-duplicate family crosses a split boundary.

WHY THE ORIGINAL train/test SPLIT ISN'T REUSED
------------------------------------------------
The dataset ships its own train / test split, but there is no guarantee it was
built with template-family grouping in mind. Re-splitting a single merged pool
with group-awareness is the only way to be sure.

USAGE
-----
python scripts/data_prep_ahsanayub.py \
    --input data/ahsanayub_raw.csv \
    --outdir data/ \
    --sim_threshold 0.92 \
    --device cuda
"""

import argparse
import ast
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root: lets `python scripts/x.py` run without `pip install -e .`
from promptguard.preprocessing import normalize
from promptguard.dedup_utils import cluster_near_duplicates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/ahsanayub_raw.csv")
    parser.add_argument("--outdir", default="data")
    parser.add_argument("--sim_threshold", type=float, default=0.92)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--block_size", type=int, default=4096)
    parser.add_argument("--max_rows", type=int, default=0,
                         help="0 = use all rows; otherwise randomly subsample "
                              "this many rows BEFORE dedup/clustering, useful "
                              "for a fast first test run before committing to "
                              "the full pipeline")
    parser.add_argument("--skip_clustering", action="store_true",
                         help="Skip the embedding-based near-duplicate clustering "
                              "and group-aware split entirely. Falls back to exact-"
                              "duplicate removal only, plus a PLAIN stratified "
                              "train/val/test split (sklearn train_test_split, same "
                              "as the original --data mode in train_classifier.py). "
                              "Does NOT require an 'embedding' column. "
                              "WARNING: with this flag, near-duplicate template "
                              "families (common in this dataset) CAN leak across "
                              "train/val/test, which can inflate reported metrics -- "
                              "use this only for a quick first run, not for numbers "
                              "you intend to report.")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Loading {args.input} ...")
    df = pd.read_csv(args.input)
    required = {"text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    if not args.skip_clustering and "embedding" not in df.columns:
        raise ValueError(
            "No 'embedding' column found, and --skip_clustering was not passed. "
            "Either run compute_embeddings.py first (or download_ahsanayub.py "
            "--with_embeddings), or pass --skip_clustering to proceed without "
            "near-duplicate clustering (see its --help for the tradeoff)."
        )

    if args.max_rows > 0 and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=42).reset_index(drop=True)
        print(f"Subsampled to {len(df)} rows for a fast test run.")

    n_raw = len(df)
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].apply(normalize)

    # --- exact-duplicate removal (always done, cheap, no embedding needed) ---
    df = df[df["text"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    print(f"Rows: {n_raw} raw -> {len(df)} after exact-dedup "
          f"({n_raw - len(df)} exact duplicates removed)")
    print(f"Label balance after exact-dedup:\n{df['label'].value_counts()}")

    if args.skip_clustering:
        print("\n--skip_clustering passed: skipping embedding-based near-duplicate "
              "clustering entirely. Using a PLAIN stratified split instead.")
        print("WARNING: near-duplicate template families can leak across "
              "train/val/test under this mode -- treat resulting metrics as "
              "provisional, not final.")
        from sklearn.model_selection import train_test_split
        train_df, temp_df = train_test_split(
            df, test_size=0.2, stratify=df["label"], random_state=42
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
        )
        df["split"] = "train"
        df.loc[val_df.index, "split"] = "val"
        df.loc[test_df.index, "split"] = "test"
        df["group_id"] = -1  # not computed in this mode; placeholder for schema consistency

    else:
        df["embedding"] = df["embedding"].apply(
            lambda e: ast.literal_eval(e) if isinstance(e, str) else e
        )

        # --- near-duplicate clustering (GPU-accelerated at this scale) ---
        embeddings = np.vstack(df["embedding"].values)
        print(f"\nClustering near-duplicates at cosine similarity > {args.sim_threshold} "
              f"(this is the slow step at full scale -- grab a coffee) ...")
        df["group_id"] = cluster_near_duplicates(
            embeddings, threshold=args.sim_threshold,
            block_size=args.block_size, device=args.device,
        )
        n_groups = df["group_id"].nunique()
        print(f"-> {len(df)} rows collapsed into {n_groups} leakage-safe groups "
              f"(avg {len(df)/n_groups:.2f} rows/group, "
              f"largest group size: {df['group_id'].value_counts().max()})")

        # --- group-aware 80/10/10 split ---
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, temp_idx = next(gss1.split(df, groups=df["group_id"]))
        temp_df = df.iloc[temp_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
        val_idx_rel, test_idx_rel = next(gss2.split(temp_df, groups=temp_df["group_id"]))
        val_idx = temp_df.iloc[val_idx_rel].index
        test_idx = temp_df.iloc[test_idx_rel].index

        df["split"] = "train"
        df.loc[val_idx, "split"] = "val"
        df.loc[test_idx, "split"] = "test"

        leaked_groups = df.groupby("group_id")["split"].nunique()
        assert (leaked_groups == 1).all(), "BUG: a group_id leaked across splits!"
        print("\nVerified: zero group_id leakage across train/val/test splits.")

    print("\nSplit sizes:")
    print(df["split"].value_counts())
    print("\nLabel balance per split:")
    print(df.groupby("split")["label"].value_counts())
    if "source" in df.columns:
        print("\nTop sources per split (head):")
        print(df.groupby("split")["source"].value_counts().groupby(level=0).head(5))

    # --- save outputs ---
    keep_full_cols = ["text", "label", "group_id", "split"]
    for extra in ["id", "source"]:
        if extra in df.columns:
            keep_full_cols.insert(-2, extra)
    full_path = os.path.join(args.outdir, "ahsanayub_full.csv")
    df[keep_full_cols].to_csv(full_path, index=False)
    print(f"\nFull (with provenance) saved to: {full_path}")

    for split_name in ["train", "val", "test"]:
        split_df = df[df["split"] == split_name][["text", "label"]]
        out_path = os.path.join(args.outdir, f"ahsanayub_{split_name}.csv")
        split_df.to_csv(out_path, index=False)
        print(f"{split_name}: {len(split_df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
