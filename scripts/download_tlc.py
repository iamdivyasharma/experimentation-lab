"""Download NYC TLC yellow-taxi monthly Parquet files and the zone lookup into data/tlc/.

    python scripts/download_tlc.py --start 2023-01 --end 2026-10
Files come from the official TLC trip-record page (nyc.gov/site/tlc/about/tlc-trip-record-data.page),
which links to the URLs below. Months not yet published are skipped. About 50-60 MB per month.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://d37ci6vzurychx.cloudfront.net"


def valid(dest: Path) -> bool:
    """A complete Parquet file ends with the 'PAR1' magic bytes; a cut-off download does not."""
    if dest.suffix != ".parquet":
        return dest.stat().st_size > 0
    try:
        import pyarrow.parquet as pq

        pq.ParquetFile(dest)
        return True
    except Exception:
        return False


def fetch(url: str, dest: Path) -> bool:
    if dest.exists() and valid(dest):
        return True
    dest.unlink(missing_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)
        if not valid(dest):
            raise ValueError("incomplete file")
        print(f"ok   {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)")
        return True
    except Exception as e:
        dest.unlink(missing_ok=True)
        print(f"skip {dest.name}: {e}")
        return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2023-01")
    p.add_argument("--end", default="2026-10")
    p.add_argument("--out", type=Path, default=Path("data/tlc"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fetch(f"{BASE}/misc/taxi_zone_lookup.csv", a.out / "taxi_zone_lookup.csv")
    for m in pd.period_range(a.start, a.end, freq="M"):
        fetch(f"{BASE}/trip-data/yellow_tripdata_{m}.parquet", a.out / f"yellow_tripdata_{m}.parquet")


if __name__ == "__main__":
    main()
