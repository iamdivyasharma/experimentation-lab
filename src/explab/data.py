"""Data access with DuckDB: SQL straight over the raw files, no database server, nothing copied.

Criteo uplift (Hugging Face: criteo/criteo-uplift): ~14M users from a real randomised incrementality
test, 85% treated. Columns f0..f11 (anonymised pre-treatment features), treatment, visit,
conversion, exposure.

NYC TLC yellow taxi trips (nyc.gov, monthly Parquet files): pickup time, pickup zone and, from
January 2025, the congestion-relief-zone fee (`cbd_congestion_fee`).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL = Path(__file__).resolve().parents[2] / "sql"


def _criteo_source(path: str | Path) -> str:
    p = str(path)
    return f"read_parquet('{p}')" if p.endswith(".parquet") or "*" in p else f"read_csv_auto('{p}')"


def criteo_arm_counts(path: str | Path) -> pd.DataFrame:
    """Per-arm users, visits and conversions over the full file (aggregated in SQL)."""
    q = (SQL / "criteo_arm_counts.sql").read_text().replace("{source}", _criteo_source(path))
    return duckdb.sql(q).df()


def criteo_sample(path: str | Path, n: int = 2_000_000, seed: int = 0) -> pd.DataFrame:
    """A reproducible random sample of users for modelling (the full file is not needed in memory)."""
    q = f"SELECT * FROM {_criteo_source(path)} USING SAMPLE reservoir({int(n)} ROWS) REPEATABLE ({int(seed)})"
    return duckdb.sql(q).df()


def tlc_daily(trips_glob: str, zones_csv: str | Path) -> pd.DataFrame:
    """Daily yellow-taxi pickups by group (crz / manhattan_other / outer), via sql/tlc_daily.sql.

    The congestion relief zone (CRZ) is identified from the data itself: pickup zones where most
    2025 trips carry the CBD congestion fee. No hand-typed zone list to get wrong.
    """
    q = (SQL / "tlc_daily.sql").read_text().replace("{trips}", trips_glob).replace("{zones}", str(zones_csv))
    df = duckdb.sql(q).df()
    df["day"] = pd.to_datetime(df["day"])
    return df


def tlc_crz_zones(trips_glob: str, zones_csv: str | Path) -> pd.DataFrame:
    q = (SQL / "tlc_crz_zones.sql").read_text().replace("{trips}", trips_glob).replace("{zones}", str(zones_csv))
    return duckdb.sql(q).df()
