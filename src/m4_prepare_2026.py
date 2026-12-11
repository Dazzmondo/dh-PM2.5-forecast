"""
Process the pinned 2026 snapshot into feature rows for the Milestone 4 promotion check.

USAGE:  python src/m4_prepare_2026.py                    process the snapshot
        python src/m4_prepare_2026.py --write-manifest   write manifest.jsonl for a snapshot folder that has none (e.g. a fresh download)
INPUT:  raw_data_m4/snapshot_2026-12-11/        the saved 2026 downloads and their manifest.jsonl (checked first)
        processed_data/canonical_hourly.parquet and three_hour_aggregated.parquet   (M3 files: history)
OUTPUT: processed_data/m4/features_2026.parquet            2026 feature rows of the 12 development stations (the 22 M3 feature columns,
                                                           plus pm25_lag_4 ... pm25_lag_7: the rest of the 8-block window the service needs)
        processed_data/m4/high_value_audit_2026.csv        every value above 500 ug/m3 with the decision
        processed_data/m4/validation_report_2026.csv       per station: rows kept, valid hours, first/last hour, EEA validity counts
        processed_data/m4/run_record_2026.json             hashes, row counts, settings, git commit

It reuses the functions of the Milestone 3 modules (parsers, duplicate rule, high-value rule, 3-hour blocks, features); their main()
functions need all 17 stations and are not used. What differs from M3, and why:
  - Only rows from 2026-01-01 to 2026-11-30 are taken from the snapshot (the EEA files also hold late-2025 hours, which are NOT used;
    2025 values stay exactly as in the M3 files).
  - The high-value rule runs on the M3 history plus the 2026 hours TOGETHER, then only the 2026 rows are kept: on 2026 alone it has no
    pre-2025 station medians and would silently set every value above 500 to missing.
  - The 3-hour blocks of December 2025 come from M3's block table, so the first January rows have their full 8-block window.
  - No split is assigned: all of these rows are promotion-check rows and are never trained on. Held-out stations are not in the snapshot.
The data is provisional (EPA and UK-AIR unvalidated, EEA up-to-date unverified); it is recorded as such in the run record.

Requires: pip install pandas pyarrow numpy rdata
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

import aggregate_to_3hour as agg
import canonicalize_raw_data as canon
import feature_extraction as fe
from config import PIPELINE_VERSION, REPO_ROOT, git_commit
from create_splits import HELD_OUT_STATIONS
from m4_data import FEATURES_2026_PATH, M4_DIR, year_start
from stations import load_station_reference

SNAPSHOT_DIR = REPO_ROOT / "raw_data_m4" / "snapshot_2026-12-11"
START = year_start(2026)
END = pd.Timestamp("2026-12-01", tz="UTC")   # the snapshot is used up to 30 Nov 2026 (rows before this instant)
HISTORY_BLOCKS_FROM = pd.Timestamp("2025-12-01", tz="UTC")   # earlier blocks are not needed for the 8-block windows
AUDIT_PATH = M4_DIR / "high_value_audit_2026.csv"
REPORT_PATH = M4_DIR / "validation_report_2026.csv"
RECORD_PATH = M4_DIR / "run_record_2026.json"


def sha256_of(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_files() -> set:
    """The data files of the snapshot folder (relative paths): everything except manifest.jsonl and the _provenance folder."""
    return {p.relative_to(SNAPSHOT_DIR).as_posix() for p in SNAPSHOT_DIR.rglob("*")
            if p.is_file() and p.name != "manifest.jsonl" and "_provenance" not in p.relative_to(SNAPSHOT_DIR).parts}


def write_manifest() -> None:
    """Write manifest.jsonl (file, SHA-256, size, last-modified time) for the snapshot folder. Never overwrites an existing manifest."""
    path = SNAPSHOT_DIR / "manifest.jsonl"
    if path.exists():
        raise SystemExit(f"{path} already exists and is not overwritten (it pins the saved snapshot). Move it away first if you mean to replace it.")
    lines = []
    for name in sorted(snapshot_files()):
        f = SNAPSHOT_DIR / name
        lines.append(json.dumps({"file": name, "sha256": sha256_of(f), "size_bytes": f.stat().st_size,
                                 "modified_utc": pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S+00:00")}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path} for {len(lines)} files.")


def check_snapshot() -> tuple:
    """Stop if a file listed in manifest.jsonl is missing or has changed (size or SHA-256). A file that is on disk but not in the
    manifest only gives a warning. Returns (SHA-256 of the manifest, the list of extra files)."""
    manifest_path = SNAPSHOT_DIR / "manifest.jsonl"
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found: the pinned 2026 snapshot is missing.")
    entries = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    listed = {e["file"]: e for e in entries if "file" in e}
    on_disk = snapshot_files()
    extra = sorted(on_disk - set(listed))
    problems = [f"not on disk: {f}" for f in sorted(set(listed) - on_disk)]
    for name in sorted(set(listed) & on_disk):
        path = SNAPSHOT_DIR / name
        if path.stat().st_size != listed[name]["size_bytes"] or sha256_of(path) != listed[name]["sha256"]:
            problems.append(f"changed since it was saved: {name}")
    if problems:
        raise SystemExit("SNAPSHOT CHECK FAILED:\n  - " + "\n  - ".join(problems))
    print(f"Snapshot check passed: {len(listed)} files match manifest.jsonl.")
    if extra:   # only a warning: these files are not pinned by the manifest (the parser reads them like the others)
        print(f"WARNING: {len(extra)} file(s) in the snapshot folder are not listed in manifest.jsonl: {extra}")
    return sha256_of(manifest_path), extra


def parse_snapshot(stations: pd.DataFrame) -> tuple:
    """Parse every snapshot file with the M3 parsers. Returns (hourly rows of the development stations, EEA validity counts per file)."""
    frames, failures, validity = [], [], {}
    for source in ("epa", "uk_air"):
        src_stations = stations[stations.source == source].set_index("station_id")
        folder = SNAPSHOT_DIR / source
        for f in sorted(folder.rglob("*.csv" if source == "epa" else "*.RData")):
            sid = canon.station_for_folder(f, folder, src_stations["raw_folder"])
            if sid is None:
                failures.append(f"{f}: not inside any raw_folder of the {source} stations")
                continue
            try:
                parsed = (canon.parse_epa_file(f) if source == "epa"
                          else canon.parse_ukair_rdata_file(f, src_stations.loc[sid, "source_name_check"]))
            except ValueError as e:
                failures.append(str(e))
                continue
            parsed["station_id"] = sid
            frames.append(parsed)
    all_eea = stations[stations.source == "eea"]
    key_to_station = dict(zip(all_eea["source_download_id"], all_eea["station_id"]))
    for f in sorted((SNAPSHOT_DIR / "eea").rglob("*.parquet")):
        try:
            parsed = canon.parse_eea_file(f, key_to_station)
        except ValueError as e:
            failures.append(str(e))
            continue
        if parsed is None:
            failures.append(f"{f}: not hourly data")
            continue
        raw = pd.read_parquet(f)
        col = {c.lower(): c for c in raw.columns}
        validity[f.name] = (raw[col["validity"]].value_counts(dropna=False).sort_index().to_dict()
                            if "validity" in col else {})
        frames.append(parsed)
    if failures:
        raise SystemExit("STOPPED - these snapshot files could not be used:\n  - " + "\n  - ".join(failures))
    hourly = canon.resolve_duplicates(pd.concat(frames, ignore_index=True))
    meta = stations[["station_id", "source", "city", "country", "timezone", "latitude", "longitude"]]
    hourly = hourly.merge(meta, on="station_id", how="left")[
        ["station_id", "source", "city", "country", "timezone", "latitude", "longitude", "timestamp_utc", "pm25"]]
    return hourly.sort_values(["station_id", "timestamp_utc"]).reset_index(drop=True), validity


def main():
    """Check the snapshot, build the 2026 feature rows, and write the outputs listed in the module docstring."""
    manifest_sha, extra_files = check_snapshot()
    stations = load_station_reference()
    dev_stations = sorted(set(stations["station_id"]) - HELD_OUT_STATIONS)
    hourly, validity = parse_snapshot(stations)

    # every development station must be in the snapshot, and nothing else
    if sorted(hourly["station_id"].unique()) != dev_stations:
        raise SystemExit(f"STOPPED: the snapshot's stations {sorted(hourly['station_id'].unique())} are not the 12 development stations.")
    if (hourly["timestamp_utc"].dt.minute != 0).any():
        raise SystemExit("STOPPED: a snapshot timestamp is not on the hour.")
    before_2026 = int((hourly["timestamp_utc"] < START).sum())
    after_end = int((hourly["timestamp_utc"] >= END).sum())
    new = hourly[(hourly["timestamp_utc"] >= START) & (hourly["timestamp_utc"] < END)]
    print(f"Snapshot hourly rows: {len(hourly)}; used {len(new)} (2026-01-01 to 2026-11-30); "
          f"{before_2026} late-2025 rows not used, {after_end} rows after 30 Nov not used.")

    # the high-value rule needs the M3 history for its station medians: run on history + 2026, keep the 2026 rows
    history = pd.read_parquet(canon.OUTPUT_PATH)
    history = history[history["timestamp_utc"] < START]
    canon.AUDIT_PATH = AUDIT_PATH    # keep the M3 audit file untouched
    cleaned = canon.handle_high_values(pd.concat([history, new], ignore_index=True))
    new = cleaned[cleaned["timestamp_utc"] >= START].reset_index(drop=True)

    # 3-hour blocks: 2026 blocks from the cleaned hours, December 2025 blocks from the M3 block table
    parts = []
    for station_id, group in new.groupby("station_id"):
        blocks = agg.aggregate_station(group)
        blocks["station_id"] = station_id
        for col in agg.STATIC_COLUMNS:
            blocks[col] = group[col].iloc[0]
        parts.append(blocks)
    blocks_2026 = pd.concat(parts, ignore_index=True)
    m3_blocks = pd.read_parquet(agg.OUTPUT_PATH)
    m3_blocks = m3_blocks[(m3_blocks["block_start_utc"] >= HISTORY_BLOCKS_FROM) & (m3_blocks["block_start_utc"] < START)
                          & m3_blocks["station_id"].isin(dev_stations)]
    grid = fe.ensure_full_grid(pd.concat([m3_blocks, blocks_2026], ignore_index=True))
    feats = fe.add_lag_rolling_and_target(fe.add_temporal_features(grid))
    window_columns = [f"pm25_lag_{k}" for k in range(4, fe.ROLLING_WINDOW_BLOCKS)]   # t-4 ... t-7, for the service's 8-block request
    for k in range(4, fe.ROLLING_WINDOW_BLOCKS):
        feats[f"pm25_lag_{k}"] = feats.groupby("station_id")["pm25_3h_mean"].shift(k)
    required = ["pm25_current", "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_rolling_mean", "pm25_rolling_std", "target_pm25"]
    feats = feats.dropna(subset=required)
    # promotion-check rows: origin block in 2026, target block starting before 1 Dec 2026
    feats = feats[(feats["block_start_utc"] >= START) & (feats["target_block_start_utc"] < END)].reset_index(drop=True)

    m3_columns = list(pd.read_parquet(fe.OUTPUT_PATH).columns)
    if set(feats.columns) != set(m3_columns + window_columns):
        raise SystemExit(f"The feature columns differ from M3's: {sorted(set(feats.columns) ^ set(m3_columns + window_columns))}")
    if feats[window_columns].isna().any().any():   # a row with a valid 8-block rolling mean has all eight blocks
        raise SystemExit("STOPPED: a feature row has a missing block inside its 8-block window.")
    feats = feats[m3_columns + window_columns]

    # validation report: what the snapshot gave per station
    valid = new.groupby("station_id")["pm25"].agg(hourly_rows="size", valid_hours="count")
    report = valid.join(new.groupby("station_id")["timestamp_utc"].agg(first_hour="min", last_hour="max"))
    report["valid_share_of_2026_hours_to_last"] = (report["valid_hours"] / (
        (report["last_hour"] - START) / pd.Timedelta(hours=1) + 1)).round(3)
    report["feature_rows"] = feats.groupby("station_id").size().reindex(report.index, fill_value=0)
    # valid 3-hour blocks over the whole period (the measure used by the trigger and the promotion check)
    expected_blocks = int((END - START) / pd.Timedelta(hours=3))
    in_period = blocks_2026[(blocks_2026["block_start_utc"] >= START) & (blocks_2026["block_start_utc"] < END)]
    report["valid_blocks"] = in_period.groupby("station_id")["pm25_3h_mean"].count().reindex(report.index, fill_value=0)
    report["expected_blocks"] = expected_blocks
    report["valid_block_share"] = (report["valid_blocks"] / expected_blocks).round(3)

    M4_DIR.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(FEATURES_2026_PATH, index=False)
    report.reset_index().to_csv(REPORT_PATH, index=False)
    record = {"data_status": "provisional (EPA and UK-AIR unvalidated; EEA up-to-date, unverified)",
              "snapshot": "raw_data_m4/snapshot_2026-12-11", "snapshot_manifest_sha256": manifest_sha, "files_not_in_manifest": extra_files,
              "features_2026_sha256": sha256_of(FEATURES_2026_PATH), "feature_rows": len(feats),
              "rows_by_station": feats.groupby("station_id").size().to_dict(),
              "hourly_rows_used": len(new), "late_2025_rows_not_used": before_2026, "rows_after_30_nov_not_used": after_end,
              "eea_validity_counts_by_file": {k: {str(c): int(n) for c, n in v.items()} for k, v in validity.items()},
              "window": "origin block 2026-01-01 .. target block start before 2026-12-01",
              "pipeline_version": PIPELINE_VERSION, "git_commit": git_commit()}
    RECORD_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("\n" + report.to_string())
    print(f"\n2026 feature rows: {len(feats)} for {feats['station_id'].nunique()} stations. Saved {FEATURES_2026_PATH}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-manifest"]:
        write_manifest()
    else:
        main()
