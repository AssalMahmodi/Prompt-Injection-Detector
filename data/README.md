# data/

Raw and processed datasets are **not** committed (see `.gitignore`). Produce them with:

```bash
python scripts/download_ahsanayub.py --outdir data/
python scripts/compute_embeddings.py --input data/ahsanayub_raw.csv \
    --output data/ahsanayub_raw_with_embeddings.csv --device cuda
python scripts/data_prep_ahsanayub.py --input data/ahsanayub_raw_with_embeddings.csv --outdir data/
```

Expected files afterwards: `ahsanayub_train.csv`, `ahsanayub_val.csv`, `ahsanayub_test.csv` (columns `text,label`)
and `ahsanayub_full.csv` (adds `group_id`, `split`, `source`).
