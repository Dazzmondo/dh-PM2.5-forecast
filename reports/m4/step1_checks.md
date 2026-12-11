# Build step 1 checks (held-out labelling fix, tests, container compatibility)

Run on 2026-12-11 from the repository root.

## 1. Held-out fix in `src/create_splits.py`
The unseen-city rules now come before the 2026 rule in `assign_splits`, so a held-out station's 2026 rows are
`excluded` and cannot become `future_update` (retraining data). The leakage check also covers `future_update`.

M3 data unchanged: `create_splits.py` was rerun and its output compared with the file before the change.
`create_splits.py` writes one file, `processed_data/features/pm25_features_with_splits.parquet`.

| File | SHA-256 before | SHA-256 after |
|---|---|---|
| `pm25_features_with_splits.parquet` (rewritten) | b2cd1f6ecfdb5d313688538dc415c3768aa987e0002f2b559b4d05895695ffc4 | b2cd1f6ecfdb5d313688538dc415c3768aa987e0002f2b559b4d05895695ffc4 |
| `pm25_features.parquet` (not rerun) | df5dda6c67883762a84f55848ec73f5318f1976980821ab972fc2d1df92d0d4a | unchanged |
| `three_hour_aggregated.parquet` (not rerun) | f3d9209ded925b93c10c60ae9ea740cd031e3ea56c868abd465e607d8e9d45a3 | unchanged |
| `canonical_hourly.parquet` (not rerun) | 8b9a0831c3053bbda3d0c53950bed47178b77b73843a44bd61df84c89b8949ae | unchanged |

Match with the M3 dataset record: the M3 manifest entry for `processed/features/pm25_features.parquet` (the upload
name of this local file, written by `store_preprocessed_data.py`) lists SHA-256
b2cd1f6ecfdb5d313688538dc415c3768aa987e0002f2b559b4d05895695ffc4, 9,963,583 bytes, 285,574 rows. The rewritten local
file has the same SHA-256, the same size (9,963,583 bytes) and the same row count, so it is byte-identical to the
M3 version of record. The manifest entry is the last line of
`manifests/dataset_versions.jsonl` in the frozen M3 copy (`frozen/m3-20261019T213934Z/`, dataset run
`20261019T213934Z`), read with `gcloud storage cat`. The same entry also lists the SHA-256 of
`canonical_hourly.parquet` (8b9a0831…, 943,965 rows) and `three_hour_aggregated.parquet` (f3d9209d…, 318,808 rows),
and both equal the hashes of the local files in the table above.

Split counts after the change: train 123,364; dev 31,192; test 25,944; held_out_test 13,362; excluded 91,712
(56 rows excluded because input and target fall in different periods). The per-split files in the bucket are written
by `store_preprocessed_data.py`, which was not run in this step.

## 2. Tests (`tests/`, made-up values only)
```
python -m pytest -q tests
........................                                                 [100%]
24 passed in 1.21s
```
Files: `test_aggregation.py`, `test_features.py`, `test_splits.py`, `test_high_values.py`. `python -m pyflakes src/*.py tests/*.py` is clean.

With the old condition order restored in `assign_splits`, two tests fail (6 pass), so the tests detect the bug:
`test_held_out_station_is_excluded_in_every_other_year_including_2026` and
`test_every_held_out_station_is_kept_out_of_training_and_retraining`.

## 3. Container compatibility of the champion (v3)
Image `python:3.14.2-slim` with `xgboost-cpu==3.4.1`, `numpy==2.5.3` (the same xgboost version as `requirements.txt`).
The model folder was mounted read-only. The 10 features of the 31,192 dev-split rows (2024) were built on the
host with the pipeline's own functions, saved as a NumPy array with the local predictions, and the container loaded
`models/xgboost/v3/model.json`, predicted with the booster's own feature names, and compared:

```
docker run --rm -v <repo>/models/xgboost/v3:/model:ro -v <work folder>:/work:ro <image> python /work/container_pred.py
container Linux xgboost 3.4.1 rows 31192 max abs diff 0.0
```
`container_pred.py` loads `/model/model.json`, predicts `/work/X.npy` and prints the maximum absolute difference to
`/work/pred_local.npy` (the host predictions, same model file, Windows). The host dev MAE was 3.1466, matching the
recorded value. The script is a throwaway and is not kept.
