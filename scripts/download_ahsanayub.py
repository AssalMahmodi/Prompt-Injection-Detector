"""
Downloads ahsanayub/malicious-prompts and (optionally) joins it with its
companion embeddings dataset ahsanayub/malicious-prompts-minilm-embeddings
by `id`, giving a ready-to-use 384-dim vector per row without re-encoding
the whole dataset. If the join is unavailable, use scripts/compute_embeddings.py.

USAGE
-----
python scripts/download_ahsanayub.py --outdir data/ --with_embeddings
"""

import argparse
import os

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="data")
    parser.add_argument("--with_embeddings", action="store_true",
                         help="also download and join the companion MiniLM "
                              "embeddings dataset by id (recommended -- avoids "
                              "re-encoding the whole dataset)")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Downloading ahsanayub/malicious-prompts ...")
    ds = load_dataset("ahsanayub/malicious-prompts")
    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    train_df["split_original"] = "train"
    test_df["split_original"] = "test"
    df = train_df._append(test_df, ignore_index=True) if hasattr(train_df, "_append") \
        else train_df.append(test_df, ignore_index=True)  # pandas version compat

    print(f"Loaded {len(df)} rows. Columns: {list(df.columns)}")
    print(df["label"].value_counts())

    if args.with_embeddings:
        print("Downloading ahsanayub/malicious-prompts-minilm-embeddings ...")
        emb_ds = load_dataset("ahsanayub/malicious-prompts-minilm-embeddings")
        emb_df = emb_ds["train"].to_pandas() if "train" in emb_ds else emb_ds[list(emb_ds.keys())[0]].to_pandas()
        print(f"Embeddings dataset columns: {list(emb_df.columns)}, rows: {len(emb_df)}")

        if "id" in emb_df.columns and "id" in df.columns:
            before = len(df)
            df = df.merge(emb_df[["id"] + [c for c in emb_df.columns if c != "id"]],
                           on="id", how="left")
            missing_emb = df["embedding"].isna().sum() if "embedding" in df.columns else None
            print(f"Joined by id: {before} -> {len(df)} rows "
                  f"({missing_emb} missing an embedding, if any)")
        else:
            print("WARNING: could not find a common 'id' column to join on -- "
                  "inspect both dataframes' columns manually before proceeding. "
                  "Saving without embeddings for now.")

    out_path = os.path.join(args.outdir, "ahsanayub_raw.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
