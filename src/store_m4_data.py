"""
Store the 2026 promotion-check data in GCS and record exactly what was stored (the Milestone 4 data record).

USAGE:  python src/store_m4_data.py [--dry-run]
INPUT:  processed_data/m4/features_2026.parquet, validation_report_2026.csv, high_value_audit_2026.csv, run_record_2026.json
            written by m4_prepare_2026.py
        reports/m4/snapshot_2026_quality.csv and snapshot_2026_gaps.csv   written by check_snapshot_2026.py: how complete and how
            verified the 2026 data is, stored with it so the record's hashes cover that evidence too
        raw_data_m4/snapshot_2026-12-11/   the 2026 downloads and their manifest.jsonl
            their copy is already in the bucket under m4/snapshot_2026-12-11/ and is NOT uploaded again
WRITES  m4/processed/2026/<each of the six files above>
        manifests/raw_files_2026.jsonl     one line per snapshot file, with the fields of manifests/raw_files.jsonl; the upload
                                           time of each line is the creation time of the object that is really in the bucket
        manifests/dataset_versions.jsonl   one line appended, with the fields of the Milestone 3 records plus dataset_kind,
                                           data_status and snapshot

Why a script of its own: store_preprocessed_data.py stores the M3 stages from the M3 files, and running it again would write over
the M3 objects. The 2026 rows are a separate, provisional dataset with their own raw files, so they get their own folder
(m4/processed/2026/), their own raw manifest and one dataset record, in the same conventions as the M3 stores. Like
upload_raw_data.py, store_preprocessed_data.py and store_models.py, this script does one job and records it.

Rules:
  - Nothing is overwritten: the script stops, writing nothing, if anything already exists under m4/processed/2026/ or if
    manifests/raw_files_2026.jsonl exists. The dataset record is appended only if the manifest has not changed meanwhile.
  - Before it writes, the script downloads every snapshot object from the bucket and checks its SHA-256 against the local file
    and the snapshot's manifest.jsonl; a missing or different object stops the run. The manifests are written last.
  - manifests/dataset_versions.jsonl is shared with the M3 records, so "latest" in store_models.py now means this record: store a
    model with an explicit --dataset-run-id.
  - Warnings (not stops): a local file that no longer matches run_record_2026.json (features hash, row count, snapshot manifest hash).
  - --dry-run checks the local files and prints the plan; it does not contact GCS.

Needs GCP_PROJECT_ID and GCS_BUCKET_NAME set as environment variables and Google Cloud application-default credentials (no
credentials are stored in the code).

Requires: pip install google-cloud-storage pandas pyarrow
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from google.cloud import storage

import m4_prepare_2026 as prep
from aggregate_to_3hour import MIN_VALID_HOURS
from canonicalize_raw_data import HIGH_VALUE_THRESHOLD, STUDY_START_UTC
from check_snapshot_2026 import GAPS_PATH, QUALITY_PATH
from config import PIPELINE_VERSION, REFERENCE_PATH, REPO_ROOT, check_gcp_settings, git_commit
from feature_extraction import ROLLING_WINDOW_BLOCKS, TARGET_HORIZON_BLOCKS
from m4_data import FEATURES_2026_PATH
from store_preprocessed_data import (BUCKET_NAME, DATASET_VERSIONS_MANIFEST, FEATURE_VERSION, PREPROCESSING_VERSION, PROJECT_ID,
                                     sha256_of_file, upload_file)
from validate_data_quality import COMPLETENESS_THRESHOLD

PROCESSED_PREFIX = "m4/processed/2026/"                     # where the six processed files go
SNAPSHOT_PREFIX = f"m4/{prep.SNAPSHOT_DIR.name}/"           # where the raw snapshot already is
RAW_MANIFEST_2026 = "manifests/raw_files_2026.jsonl"        # the raw manifest of the snapshot (raw_files.jsonl stays untouched)
OUTPUT_FILES = (FEATURES_2026_PATH, prep.REPORT_PATH, prep.AUDIT_PATH, prep.RECORD_PATH, QUALITY_PATH, GAPS_PATH)   # stored under PROCESSED_PREFIX


def row_count(path: Path):
    """Rows of a stored table (Parquet or CSV); None for the JSON record."""
    if path.suffix == ".parquet":
        return len(pd.read_parquet(path, columns=["station_id"]))
    if path.suffix == ".csv":
        return len(pd.read_csv(path))
    return None


def consistency_warnings(record: dict, features_sha: str, features_rows: int, manifest_sha: str) -> list:
    """Messages for every local file that no longer matches the run record written by m4_prepare_2026.py."""
    problems = []
    if record.get("features_2026_sha256") != features_sha:
        problems.append("features_2026.parquet differs from the hash in run_record_2026.json")
    if record.get("feature_rows") != features_rows:
        problems.append(f"features_2026.parquet has {features_rows} rows, run_record_2026.json says {record.get('feature_rows')}")
    if record.get("snapshot_manifest_sha256") != manifest_sha:
        problems.append("the snapshot's manifest.jsonl differs from the hash in run_record_2026.json")
    return problems


def raw_record(relative: str, local_path: Path, checksum: str, upload_time: str, bucket_name: str, commit: str) -> dict:
    """One line of manifests/raw_files_2026.jsonl: the fields of raw_files.jsonl, for a snapshot file that is already in the bucket.

    local_path is relative to the repository (the M3 manifest holds the absolute path of the machine it ran on).
    """
    return {
        "local_path": (prep.SNAPSHOT_DIR / relative).relative_to(REPO_ROOT).as_posix(),
        "gcs_path": f"gs://{bucket_name}/{SNAPSHOT_PREFIX}{relative}",
        "checksum_sha256": checksum,
        "size_bytes": local_path.stat().st_size,
        "file_modified_utc": datetime.fromtimestamp(local_path.stat().st_mtime, timezone.utc).isoformat(),
        "upload_timestamp_utc": upload_time,
        "pipeline_version": PIPELINE_VERSION,
        "git_commit": commit,
        "source": relative.split("/")[0],   # first folder = the data source: epa, uk_air or eea
    }


def dataset_entry(now: datetime, commit: str, raw_version, record: dict, features_rows: int, outputs: list) -> dict:
    """The line appended to manifests/dataset_versions.jsonl: the fields of the M3 records plus dataset_kind, data_status, snapshot."""
    return {
        "dataset_run_id": now.strftime("%Y%m%dT%H%M%SZ"),
        "dataset_kind": "m4_promotion_check_2026",
        "data_status": record["data_status"],
        "snapshot": record["snapshot"],
        "pipeline_version": PIPELINE_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "feature_version": FEATURE_VERSION,
        "git_commit": commit,
        "raw_data_version": raw_version,   # SHA-256 of manifests/raw_files_2026.jsonl, as raw_files.jsonl is for the M3 records
        "station_reference_sha256": sha256_of_file(REFERENCE_PATH),
        "row_counts": {"promotion_check_2026": features_rows},
        "config": {
            "rolling_window_blocks": ROLLING_WINDOW_BLOCKS,
            "target_horizon_blocks": TARGET_HORIZON_BLOCKS,
            "aggregation_min_valid_hours": MIN_VALID_HOURS,
            "study_start_utc": STUDY_START_UTC.isoformat(),
            "high_value_threshold": HIGH_VALUE_THRESHOLD,
            "completeness_threshold": COMPLETENESS_THRESHOLD,
            "window": record["window"],
            "snapshot_manifest_sha256": record["snapshot_manifest_sha256"],
        },
        "outputs": outputs,
        "created_timestamp_utc": now.isoformat(),
    }


def local_plan() -> tuple:
    """Check the local inputs (stops if one is missing or a snapshot file changed). Returns (run record, snapshot files, warnings)."""
    missing = [p for p in OUTPUT_FILES if not p.exists()]
    if missing:
        raise SystemExit(f"{[p.name for p in missing]} not found. Run m4_prepare_2026.py and check_snapshot_2026.py first.")
    manifest_sha, _ = prep.check_snapshot()          # stops if a snapshot file is missing or changed since it was saved
    record = json.loads(prep.RECORD_PATH.read_text(encoding="utf-8"))
    warnings = consistency_warnings(record, sha256_of_file(FEATURES_2026_PATH), row_count(FEATURES_2026_PATH), manifest_sha)
    return record, sorted(prep.snapshot_files()), warnings


def check_snapshot_objects(bucket, files: list) -> dict:
    """Download each snapshot object and compare its SHA-256 with the local file. Returns {file: (checksum, object creation time)}."""
    found, problems = {}, []
    for relative in files:
        local_sha = sha256_of_file(prep.SNAPSHOT_DIR / relative)
        blob = bucket.get_blob(SNAPSHOT_PREFIX + relative)
        if blob is None:
            problems.append(f"not in the bucket: {SNAPSHOT_PREFIX}{relative}")
        elif hashlib.sha256(blob.download_as_bytes()).hexdigest() != local_sha:
            problems.append(f"the bucket copy differs from the local file: {SNAPSHOT_PREFIX}{relative}")
        else:
            found[relative] = (local_sha, blob.time_created.astimezone(timezone.utc).isoformat())
    if problems:
        raise SystemExit("STOPPED: the snapshot in the bucket is not the local snapshot:\n  - " + "\n  - ".join(problems))
    return found


def store(bucket, record: dict, files: list) -> None:
    """Check the bucket, upload the six processed files, then write the raw manifest and append the dataset record."""
    if any(True for _ in bucket.list_blobs(prefix=PROCESSED_PREFIX, max_results=1)):
        raise SystemExit(f"STOPPED: gs://{bucket.name}/{PROCESSED_PREFIX} already holds files. Nothing is overwritten.")
    if bucket.blob(RAW_MANIFEST_2026).exists():
        raise SystemExit(f"STOPPED: gs://{bucket.name}/{RAW_MANIFEST_2026} already exists. Nothing is overwritten.")
    dataset_manifest = bucket.get_blob(DATASET_VERSIONS_MANIFEST)
    if dataset_manifest is None:
        raise SystemExit(f"{DATASET_VERSIONS_MANIFEST} not found in the bucket. Run store_preprocessed_data.py first.")
    snapshot = check_snapshot_objects(bucket, files)   # every check is done before the first write

    commit = git_commit()
    outputs = [upload_file(bucket, path, PROCESSED_PREFIX + path.name, rows=row_count(path)) for path in OUTPUT_FILES]
    lines = [json.dumps(raw_record(name, prep.SNAPSHOT_DIR / name, snapshot[name][0], snapshot[name][1], bucket.name, commit))
             for name in files]
    raw_manifest_text = "\n".join(lines) + "\n"
    bucket.blob(RAW_MANIFEST_2026).upload_from_string(raw_manifest_text, if_generation_match=0)   # 0 = only if it does not exist
    print(f"Wrote {RAW_MANIFEST_2026} ({len(lines)} lines)")

    now = datetime.now(timezone.utc)
    entry = dataset_entry(now, commit, hashlib.sha256(raw_manifest_text.encode("utf-8")).hexdigest(), record,
                          row_count(FEATURES_2026_PATH), outputs)
    dataset_manifest.upload_from_string(dataset_manifest.download_as_text() + json.dumps(entry) + "\n",
                                        if_generation_match=dataset_manifest.generation)   # only if nobody changed it meanwhile
    print(f"Manifest entry {entry['dataset_run_id']} appended to {DATASET_VERSIONS_MANIFEST}")


def main():
    """Check the local files, then print the plan (--dry-run) or store the 2026 data in the bucket."""
    parser = argparse.ArgumentParser(description="Store the 2026 promotion-check data in GCS.")
    parser.add_argument("--dry-run", action="store_true", help="check the local files and print the plan; do not contact GCS")
    args = parser.parse_args()
    record, files, warnings = local_plan()
    for message in warnings:
        print(f"WARNING: {message}")
    print(f"2026 data: {row_count(FEATURES_2026_PATH)} feature rows, {len(files)} snapshot files, commit {git_commit()}")
    if args.dry_run:
        for path in OUTPUT_FILES:
            print(f"  would upload {path.name} -> {PROCESSED_PREFIX}{path.name}  ({path.stat().st_size:,} bytes, "
                  f"{row_count(path)} rows, sha256 {sha256_of_file(path)[:12]}...)")
        print(f"  would download and hash the {len(files)} snapshot objects under {SNAPSHOT_PREFIX}, then write {RAW_MANIFEST_2026} "
              f"({len(files)} lines) and append one line to {DATASET_VERSIONS_MANIFEST}.")
        print("  the dataset record would carry:")
        preview = dataset_entry(datetime.now(timezone.utc), git_commit(), "<sha256 of the new raw manifest>", record,
                                row_count(FEATURES_2026_PATH), ["<the six uploaded files with gcs_path, sha256, size_bytes, rows>"])
        print(json.dumps({k: v for k, v in preview.items() if k != "outputs"}, indent=2))
        print("Dry run: nothing was contacted or written.")
        return
    check_gcp_settings(PROJECT_ID, BUCKET_NAME)
    store(storage.Client(project=PROJECT_ID).bucket(BUCKET_NAME), record, files)


if __name__ == "__main__":
    main()
