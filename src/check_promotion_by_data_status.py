"""
Check whether the 2026 promotion result (v4 against v3) holds across the different kinds of 2026 data. Reads only; changes nothing.

USAGE:  python src/check_promotion_by_data_status.py
INPUT:  reports/m4/promotion_check_by_station.csv   rows and MAE of v3 (champion), v4 (candidate) and persistence per station
                                                    (written by m4_pipeline.py when the promotion check was run)
        reports/m4/snapshot_2026_quality.csv        each station's source and, for EEA stations, its Verification flag
                                                    (written by check_snapshot_2026.py)
        reports/m4/promotion_check.json             the recorded pooled difference, to check this table against
OUTPUT: reports/m4/promotion_check_by_data_status.csv   one row per data status and one row for all 12 stations

Why: the 2026 data is provisional and its flags differ by station (EEA: 1 verified, 2 preliminary, 3 not verified; EPA values are
unvalidated; UK-AIR files carry no flag). The promotion decision was made on all 12 stations together. This table, made afterwards,
shows whether v4's improvement is present in each kind of data or comes from one of them. It does not change the decision and it makes no
significance test: the groups hold 1 to 6 stations and the differences are a few hundredths of a ug/m3, so it is a description, not a second gate.

Method: a group's MAE is the average of its stations' MAEs weighted by their number of rows, which equals the MAE over all the group's
rows (the MAE is a mean of absolute errors). Only 2026 rows are used: no 2025 test row and no held-out station is read.

Requires: pip install pandas
"""
import json

import pandas as pd

from config import REPORTS_DIR

M4_REPORTS = REPORTS_DIR / "m4"
BY_STATION_PATH = M4_REPORTS / "promotion_check_by_station.csv"
QUALITY_PATH = M4_REPORTS / "snapshot_2026_quality.csv"
CHECK_PATH = M4_REPORTS / "promotion_check.json"
OUTPUT_PATH = M4_REPORTS / "promotion_check_by_data_status.csv"
VERIFICATION_WORDS = {1: "EEA verified (1)", 2: "EEA preliminary (2)", 3: "EEA not verified (3)"}   # the EEA Verification codes


def data_status(source: str, eea_verification_rows: str) -> str:
    """The data status of a station: its EEA Verification flag, or its source for EPA and UK-AIR (which carry no such flag)."""
    if source == "eea":
        flags = sorted({int(part.split("=")[0]) for part in str(eea_verification_rows).split(";")})
        if len(flags) != 1 or flags[0] not in VERIFICATION_WORDS:
            raise SystemExit(f"STOPPED: an EEA station has mixed or unknown Verification flags: {eea_verification_rows!r}.")
        return VERIFICATION_WORDS[flags[0]]
    return {"epa": "EPA unvalidated", "uk_air": "UK-AIR, no flag"}[source]


def pool(group: pd.DataFrame) -> pd.Series:
    """Pooled MAE of v3, v4 and persistence over a group of stations (station MAEs weighted by their rows) and the difference."""
    rows = group["rows"].sum()

    def weighted(column):
        return (group[column] * group["rows"]).sum() / rows
    v3, v4 = weighted("mae_champion"), weighted("mae_candidate")
    return pd.Series({"stations": len(group), "rows": int(rows), "mae_v3": v3, "mae_v4": v4,
                      "mae_persistence": weighted("mae_persistence"), "v4_minus_v3": v4 - v3, "v4_vs_v3_pct": 100 * (v4 / v3 - 1),
                      "stations_v4_better": int((group["mae_candidate"] < group["mae_champion"]).sum())})


def main():
    """Pool the per-station promotion results by data status and write the table."""
    quality = pd.read_csv(QUALITY_PATH)[["station_id", "source", "eea_verification_rows"]]
    stations = pd.read_csv(BY_STATION_PATH).merge(quality, on="station_id")
    if len(stations) != 12:
        raise SystemExit(f"STOPPED: expected the 12 development stations, found {len(stations)}.")
    stations["data_status"] = [data_status(s, v) for s, v in zip(stations["source"], stations["eea_verification_rows"])]
    table = stations.groupby("data_status").apply(pool, include_groups=False)
    table.loc["all 12 stations"] = pool(stations)
    table = table.rename_axis("data_status").reset_index()
    table[["stations", "rows", "stations_v4_better"]] = table[["stations", "rows", "stations_v4_better"]].astype(int)   # the apply made them floats
    table.to_csv(OUTPUT_PATH, index=False)

    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(table.round(4).to_string(index=False))
    recorded = json.loads(CHECK_PATH.read_text(encoding="utf-8"))["interval"]["diff_mae"]
    pooled = float(table.loc[table["data_status"] == "all 12 stations", "v4_minus_v3"].iloc[0])
    print(f"\nPooled v4 - v3 over all 12 stations: {pooled:.6f}; recorded in promotion_check.json: {recorded:.6f} "
          f"({'same' if abs(pooled - recorded) < 1e-9 else 'DIFFERENT - the inputs do not belong together'}).")
    print(f"Saved {OUTPUT_PATH}")
    print("LIMITATION: groups of 1 to 6 stations, no interval per group; the differences are small and descriptive. The decision to "
          "promote was made on all 12 stations before this table.")


if __name__ == "__main__":
    main()
