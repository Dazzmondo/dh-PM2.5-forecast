# Milestone 4: checks on the two bucket stores

`store_m4_data.py` and `store_models.py` were run on 2026-12-12 (UTC). The checks below were made afterwards by reading the bucket. `<BUCKET>` stands for the bucket name.

## What was written

| Item | Value |
|---|---|
| 2026 dataset run ID | `20261212T223004Z` (`dataset_kind` `m4_promotion_check_2026`) |
| Commit recorded for the 2026 data | `30a05fd2f310fffd1655bac693cede9ebba574b4` |
| Feature rows | 29,527 |
| `raw_data_version` | `6704b10903239d96d770d3e3fa142c2a5b4dd59c10e049acce2cd1a945a31dff` |
| Model record | `xgboost/v4`, experiment `m4_retraining`, MLflow run `8f326aff47f2486f8bf05a36e73061aa` |
| Commit recorded for v4 (the training commit, from its metadata) | `5b1e658f58219c6c5d39ba04820ec7571848d5f0` |
| Dataset run recorded for v4 | `20261019T213934Z` |

## Manifests

| Manifest | Lines before | Lines after | Earlier lines byte-identical to the previous generation |
|---|---|---|---|
| `manifests/dataset_versions.jsonl` | 2 (4,876 bytes) | 3 (7,122 bytes) | yes |
| `manifests/model_versions.jsonl` | 1 (2,316 bytes) | 2 (4,303 bytes) | yes |
| `manifests/raw_files_2026.jsonl` | did not exist | 18 | new file |

The SHA-256 of `manifests/raw_files_2026.jsonl` equals the `raw_data_version` of the 2026 dataset record.

## Stored objects, downloaded and hashed

| Object | Bytes | SHA-256 |
|---|---|---|
| `m4/processed/2026/features_2026.parquet` | 1,356,982 | `29610ec23c6c8266e5e7fb65cf69cca65052684ce0c2630f1fde373bf12a1c71` |
| `m4/processed/2026/validation_report_2026.csv` | 1,325 | `fe0907beef2e032a80103362a1eae9b1aa42fa70fc9582a62caef9b06fb72078` |
| `m4/processed/2026/high_value_audit_2026.csv` | 190 | `8e2f9dcf018fafff848afcd9c945bd9b5c3fbfa04f1fb55f0e9000f1cb86ad6a` |
| `m4/processed/2026/run_record_2026.json` | 1,404 | `288f9407cd7245e580f9cf0bfb0c74efa11c87dbbd6065bf3a8bb604cf066780` |
| `m4/processed/2026/snapshot_2026_quality.csv` | 1,733 | `937b4e2e4395a440d6d7750564e3b8f60a3270c9135e9cb2754a8073793b3458` |
| `m4/processed/2026/snapshot_2026_gaps.csv` | 2,172 | `1e3488083036c7ffc0ad3d0f0b82e1b697f3f4dd17232f13a689737a2f4dda30` |
| `models/xgboost/v4/config.yaml` | 558 | `5b14d04ac331846b9cb6ea43c67d235c1a79a3f69095a570a259b51457687aeb` |
| `models/xgboost/v4/metadata.json` | 381 | `874cb26ac9080a38cca2db0180199691641563971750f177bd2aba5ce7b6990a` |
| `models/xgboost/v4/metrics.json` | 74 | `27f8862fe4799a51dbd26e21405979b9ba2bee0429aa60bc8f89b733bec03868` |
| `models/xgboost/v4/model.json` | 22,679,302 | `8893efd11f33fd608f0fe199f37136438ef94d83ca531e484af391c741c13cd3` |

The hashes of the six data files equal those in the dataset record and in the runbook. The hashes of the four model files equal the local files in `models/xgboost/v4/` and those in the model record.

The four objects under `models/xgboost/v3/` still carry their creation time of 2026-11-24.

## Not covered by these checks

- The 18 snapshot data files were not hashed again afterwards. `store_m4_data.py` downloaded each one and compared it with the local file before uploading anything.
- The `raw/`, `processed/`, `metadata/` and `frozen/` areas were not read again. Neither script writes to them.

## Final backup after the load test (2026-12-13, UTC)

Copied from the laptop with `gcloud storage cp --no-clobber`, then compared file by file (size and CRC32C) with the local copies. No holds.

| Copy | Destination | Files | Bytes | Result |
|---|---|---|---|---|
| MLflow store `mlruns/m4/` | `mlflow-backup/m4-final/mlruns/` | 9 | 45,961,491 | all match |
| Raw Locust results of the 50 runs | `m4/loadtest_2026-12-13/raw/` | 200 | 636,145 | all match |
| Service image used on the VM (`docker save`, gzip) | `m4/loadtest_2026-12-13/pm25-service-image.tar.gz` | 1 | 127,328,090 | matches |

The second MLflow copy was needed because the database changed after the first backup (`mlflow-backup/m4/`, 2026-12-11), during the rollback drill. The first
backup was left as it is.

## MLflow store after the v4 error analysis (2026-12-13, UTC)

The analysis run changed the database, so the store was copied once more to `mlflow-backup/m4-release3/mlruns/` with `--no-clobber`: 26 files,
46,316,623 bytes, all matching the local files in size and CRC32C. The two earlier copies (`mlflow-backup/m4/`, `mlflow-backup/m4-final/`) were left as they are.
