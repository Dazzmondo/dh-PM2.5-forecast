"""
Shared data code for Milestone 4. Not a pipeline step: it is only imported (by m4_control_run.py and the retraining pipeline).

INPUT:  processed_data/features/pm25_features_with_splits.parquet   (M3 files: 2018-2025 feature rows)
        processed_data/m4/features_2026.parquet                      (m4_prepare_2026.py: 2026 feature rows)
OUTPUT: nothing is written; the functions return DataFrames and small dictionaries.

Why this file exists: the saved `split` column was made for Milestone 3, where 2024 was the development set and rows spanning
2023-2024 were excluded. Milestone 4 retrains on 2018-2024, so the periods are worked out here from the timestamps instead, and
the loader proves on every use that, for the M3 periods, it selects exactly the rows (same keys, same order) that M3 did.

Row roles (each selector returns only its own rows):
  training_rows(df, last_target_year)  non-held-out stations; origin block from the station's first year (never before 2018);
                                       the TARGET block starts before 1 Jan of last_target_year + 1.
                                       2023 reproduces M3's train split (control run); 2024 is the retraining set.
  dev_rows_2024(df)                    origin and target in 2024 (M3's development split; used by the control run only)
  comparison_rows_2025(df)             origin and target in 2025: (test rows, held-out rows). Read only after the promotion decision.
  rows_2026()                          the 2026 promotion-check rows (development stations, never trained on)

Requires: pip install pandas pyarrow
"""
import pandas as pd
import pyarrow.parquet as pq

from config import PROCESSED_DIR
from create_splits import HELD_OUT_STATIONS, STUDY_START_YEAR
from m3_data import FEATURES_PATH, rows_hash
from stations import load_station_reference

M4_DIR = PROCESSED_DIR / "m4"
FEATURES_2026_PATH = M4_DIR / "features_2026.parquet"
FEATURE_SET = "A"   # the model inputs: pm25_current, lags 1-3, rolling mean/std, cyclical hour and month (built by m3_data.build_features)


def year_start(year: int) -> pd.Timestamp:
    """1 January of a year, 00:00 UTC."""
    return pd.Timestamp(f"{year}-01-01", tz="UTC")


def read_m3_features() -> pd.DataFrame:
    """All feature rows of Milestone 3 (2018-2025, every station), in file order. Use the selectors below, not the `split` column."""
    if not FEATURES_PATH.exists():
        raise SystemExit(f"{FEATURES_PATH} not found. Run the pipeline up to create_splits.py first.")
    return pq.read_table(FEATURES_PATH).to_pandas()


def _first_year(df: pd.DataFrame) -> pd.Series:
    """Each row's station's first training year: its availability_start year, never before 2018 (as in create_splits.py)."""
    stations = load_station_reference().set_index("station_id")["availability_start"].dt.year
    return df["station_id"].map(stations).clip(lower=STUDY_START_YEAR)


def training_rows(df: pd.DataFrame, last_target_year: int) -> pd.DataFrame:
    """Training rows: non-held-out stations, origin from the station's first year, target block starting before last_target_year + 1."""
    keep = (~df["station_id"].isin(HELD_OUT_STATIONS)
            & (df["block_start_utc"].dt.year >= _first_year(df))
            & (df["target_block_start_utc"] < year_start(last_target_year + 1)))
    rows = df[keep].reset_index(drop=True)
    if rows["target_block_start_utc"].max() >= year_start(last_target_year + 1):   # cannot happen; guards later edits
        raise SystemExit("TRAINING BOUNDARY FAILED: a training target lies after the training period.")
    return rows


def dev_rows_2024(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose origin and target blocks are both in 2024, non-held-out stations (the M3 development split)."""
    keep = (~df["station_id"].isin(HELD_OUT_STATIONS) & (df["block_start_utc"].dt.year == 2024)
            & (df["target_block_start_utc"].dt.year == 2024))
    return df[keep].reset_index(drop=True)


def comparison_rows_2025(df: pd.DataFrame) -> tuple:
    """(test rows, held-out rows): origin and target both in 2025. For the 2025 comparison, after the promotion decision only."""
    in_2025 = (df["block_start_utc"].dt.year == 2025) & (df["target_block_start_utc"].dt.year == 2025)
    held = df["station_id"].isin(HELD_OUT_STATIONS)
    return df[in_2025 & ~held].reset_index(drop=True), df[in_2025 & held].reset_index(drop=True)


WINDOW_COLUMNS = [f"pm25_lag_{k}" for k in range(7, 0, -1)] + ["pm25_current"]   # the 8 blocks t-7 ... t, oldest first


def rows_2026() -> pd.DataFrame:
    """The 2026 promotion-check rows written by m4_prepare_2026.py (development stations only), with pm25_lag_4 ... 7."""
    if not FEATURES_2026_PATH.exists():
        raise SystemExit(f"{FEATURES_2026_PATH} not found. Run m4_prepare_2026.py first.")
    rows = pd.read_parquet(FEATURES_2026_PATH)
    if not set(WINDOW_COLUMNS) <= set(rows.columns):
        raise SystemExit("The 2026 rows lack the window columns: run m4_prepare_2026.py again.")
    if rows["station_id"].isin(HELD_OUT_STATIONS).any():
        raise SystemExit("A held-out station is in the 2026 rows.")
    if rows["block_start_utc"].min() < year_start(2026):
        raise SystemExit("The 2026 rows contain an origin block before 2026.")
    return rows


def same_rows_as_m3(rows: pd.DataFrame, m3_split_rows: pd.DataFrame, name: str) -> dict:
    """Stop unless `rows` has exactly the same (station, block) keys, in the same order, as an M3 split; return the fingerprint."""
    keys = lambda d: (d["station_id"] + "|" + d["block_start_utc"].dt.strftime("%Y-%m-%dT%H:%M")).tolist()
    if keys(rows) != keys(m3_split_rows):
        raise SystemExit(f"ROW CHECK FAILED: the M4 selection for {name} differs from M3's {name} split.")
    return {"rows": len(rows), "rows_hash": rows_hash(rows)}
