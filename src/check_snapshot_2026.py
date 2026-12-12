"""
Check how complete the pinned 2026 snapshot is, station by station, and where its gaps are. Reads only; changes nothing.

USAGE:  python src/check_snapshot_2026.py
INPUT:  raw_data_m4/snapshot_2026-12-11/   the saved 2026 downloads; checked against their manifest.jsonl first
OUTPUT: reports/m4/snapshot_2026_quality.csv   one row per development station: coverage of the study window, longest gap,
                                               value statistics and, for the EEA stations, the Verification flags of the file
        reports/m4/snapshot_2026_gaps.csv      every run of 24 or more hours without a value, with the other stations that
                                               have no value at the same time (a shared gap points to the source, not the station)

Why: the 2026 data is the promotion-check set, it is provisional (EPA and UK-AIR unvalidated, EEA up-to-date feed unverified),
and the run record only holds validity counts. These tables record how much of it there is and how it is flagged.

Method: the files are read with the same parsers as m4_prepare_2026.py (hour starts in UTC, invalid EEA rows set to NaN), but
BEFORE the above-500 rule, so a value that the audit later sets to NaN still counts here. The study window is 2026-01-01 00:00
to 2026-11-30 23:00 UTC (8,016 hours): a gap is an hour of that window with no value. The EEA Verification flags are counted
over all rows of the file (1 = verified, 2 = preliminary verified, 3 = not verified).

Requires: pip install pandas pyarrow numpy rdata
"""
import pandas as pd

import m4_prepare_2026 as prep
from config import REPORTS_DIR
from stations import load_station_reference

OUT_DIR = REPORTS_DIR / "m4"
QUALITY_PATH = OUT_DIR / "snapshot_2026_quality.csv"
GAPS_PATH = OUT_DIR / "snapshot_2026_gaps.csv"
LONG_GAP_HOURS = 24                 # a gap of at least this many hours is listed in the gaps table
SHARED_GAP_MISSING_SHARE = 0.9      # another station "has the same gap" if it lacks a value in at least this share of its hours
WINDOW = pd.date_range(prep.START, prep.END, freq="h", inclusive="left")   # the 8,016 hours of the study window


def gap_runs(missing: pd.DatetimeIndex) -> list:
    """Group sorted hours into runs of consecutive hours. Returns (first hour, last hour, number of hours) for each run."""
    if len(missing) == 0:
        return []
    hours = pd.Series(missing)
    run_id = (hours.diff() != pd.Timedelta(hours=1)).cumsum()   # a new run starts wherever the step is not exactly one hour
    return [(run.iloc[0], run.iloc[-1], len(run)) for _, run in hours.groupby(run_id)]


def summarise(values: pd.Series) -> dict:
    """Coverage and value statistics of one station. `values` is its hourly series (index: UTC hour starts; NaN = no value)."""
    in_window = values.reindex(WINDOW)
    have = in_window.dropna()
    runs = gap_runs(WINDOW[in_window.isna().to_numpy()])
    long_runs = [r for r in runs if r[2] >= LONG_GAP_HOURS]
    return {"first_value_utc": have.index.min(), "last_value_utc": have.index.max(),
            "window_hours": len(WINDOW), "hours_with_value": len(have), "share_with_value": round(len(have) / len(WINDOW), 3),
            "longest_gap_hours": max((r[2] for r in runs), default=0), "gaps_of_24h_or_more": len(long_runs),
            "hours_in_those_gaps": sum(r[2] for r in long_runs),
            "negative_values": int((have < 0).sum()), "values_above_100": int((have > 100).sum()),
            "maximum": have.max(), "median": have.median(),
            "rows_after_30_nov_not_used": int((values.index >= prep.END).sum())}


def eea_flags(stations: pd.DataFrame) -> dict:
    """Verification flag counts and Validity -1 row counts of each EEA file, keyed by station_id."""
    eea = stations[stations["source"] == "eea"]
    flags = {}
    for path in sorted((prep.SNAPSHOT_DIR / "eea").rglob("*.parquet")):
        raw = pd.read_parquet(path, columns=["Samplingpoint", "Verification", "Validity"])
        point = str(raw["Samplingpoint"].iloc[0])
        matches = eea[[code in point for code in eea["source_download_id"]]]
        if len(matches) != 1:
            raise SystemExit(f"STOPPED: {path.name} ({point}) does not match exactly one EEA station.")
        counts = raw["Verification"].value_counts().sort_index()
        flags[matches["station_id"].iloc[0]] = {
            "eea_verification_rows": "; ".join(f"{int(k)}={int(v)}" for k, v in counts.items()),
            "eea_validity_minus1_rows": int((raw["Validity"] == -1).sum())}
    return flags


def main():
    """Check the snapshot against its manifest, then write the quality and gaps tables."""
    prep.check_snapshot()
    stations = load_station_reference()
    hourly, _ = prep.parse_snapshot(stations)
    flags = eea_flags(stations)

    quality, series = [], {}
    for station_id, group in hourly.groupby("station_id"):
        values = group.set_index("timestamp_utc")["pm25"]
        series[station_id] = values.reindex(WINDOW).notna()   # True where the station has a value, for the shared-gap check
        row = {"station_id": station_id, "source": group["source"].iloc[0], "city": group["city"].iloc[0]}
        row.update(summarise(values))
        row.update(flags.get(station_id, {"eea_verification_rows": "", "eea_validity_minus1_rows": pd.NA}))
        quality.append(row)
    quality = pd.DataFrame(quality)

    gaps = []
    for station_id, has_value in series.items():
        for first, last, hours in gap_runs(WINDOW[~has_value.to_numpy()]):
            if hours < LONG_GAP_HOURS:
                continue
            others = [other for other, other_has in series.items() if other != station_id
                      and 1 - other_has[first:last].mean() >= SHARED_GAP_MISSING_SHARE]
            gaps.append({"station_id": station_id, "gap_start_utc": first, "gap_end_utc": last, "hours": hours,
                         "other_stations_also_missing": len(others), "which": " ".join(others)})
    gaps = pd.DataFrame(gaps, columns=["station_id", "gap_start_utc", "gap_end_utc", "hours",
                                       "other_stations_also_missing", "which"])
    gaps = gaps.sort_values(["gap_start_utc", "station_id"]).reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    quality.to_csv(QUALITY_PATH, index=False)
    gaps.to_csv(GAPS_PATH, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nCoverage of the study window (2026-01-01 to 2026-11-30, before the above-500 rule):")
    print(quality[["station_id", "city", "first_value_utc", "last_value_utc", "share_with_value", "longest_gap_hours",
                   "gaps_of_24h_or_more", "negative_values", "maximum", "eea_verification_rows"]].to_string(index=False))
    print(f"\nRuns of {LONG_GAP_HOURS} or more hours without a value: {len(gaps)}")
    print(gaps.to_string(index=False))
    print(f"\nSaved {QUALITY_PATH} and {GAPS_PATH}")
    print("LIMITATION: coverage counts hours with a value, not hours with a correct value; the data is provisional and a "
          "later download of the same sources can differ.")


if __name__ == "__main__":
    main()
