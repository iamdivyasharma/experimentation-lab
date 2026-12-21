"""Download the Criteo uplift dataset from Hugging Face and save it as one Parquet file.

    pip install datasets
    python scripts/download_criteo.py            # -> data/criteo-uplift.parquet (~14M rows)
"""

from pathlib import Path

from datasets import load_dataset

out = Path("data/criteo-uplift.parquet")
out.parent.mkdir(exist_ok=True)
ds = load_dataset("criteo/criteo-uplift", split="train")
print(ds)
ds.to_parquet(str(out))
print(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")
