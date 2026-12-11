# Build step 3 checks (forecast service with the v3 model)

Run on 2026-12-11 from commit 195bca42ace72096f92f2b5310d2cd0e50b4061d (clean tree).

## Service and bundle
- Code: `serving/` (app, NumPy features, bundle check); image recipe `Dockerfile.serving`; model bundle `bundles/xgboost_v3/`
  (bundle SHA-256 `748e6c5fd9c070d87404b842e4cb9e143d8dcdbc297956cc656baa222525b3e6`, 3,682 boosted rounds, XGBoost 3.4.1).
- Image `pm25-service` built from that commit: python:3.14.2-slim, 554 MB, CPU only. Installed packages (`pip freeze` in the image):
  annotated-doc 0.0.7, annotated-types 0.8.0, anyio 4.16.0, click 8.5.1, fastapi 0.162.5, h11 0.16.0, httptools 0.9.0, idna 3.22,
  numpy 2.5.3, opentelemetry-api 1.46.1, pydantic 2.14.4, pydantic_core 2.50.5, python-dotenv 1.2.4, PyYAML 6.0.3, scipy 1.18.1,
  starlette 1.10.0, typing-inspection 0.4.5, typing_extensions 4.16.0, tzdata 2026.4, uvicorn 0.54.0, uvloop 0.24.0, watchfiles 1.3.0,
  websockets 17.4, xgboost-cpu 3.4.1.
- A container started without a mounted bundle stops with exit code 1 and the message "BUNDLE CHECK FAILED ... not found"; a bundle
  with a changed file is refused (test `test_the_service_refuses_to_start_on_a_changed_bundle`).

## Tests: `python -m pytest -q tests`: 65 passed
Service tests (`tests/test_serving.py`): features against the pipeline's pandas features for 8 clock-change cases (Ireland, Greece,
Spain, Denmark, UK; March and October, 2024 and 2026); forecasts against the model on the pipeline's features (tolerance 0.00001);
the forecast times (issuance time = end of the origin block; target block = the 3 hours starting 3 hours later); headers; `/health`
and `/model`; negative values accepted; batch order and a repeated station; batch limits (100 accepted, 101 and 0 refused); 14 kinds
of invalid request, each answered 422 (gap, missing or extra block, duplicate or out-of-order or misaligned or timezone-less
timestamps, unknown station, null or text value, extra fields, missing station), plus `NaN` and `Infinity` in the JSON body.
Found while writing them: FastAPI's default 422 reply echoes the rejected input and crashed on `NaN`; the service now returns the
location and message of each problem without the input.

## Parity on real rows: `python src/m4_parity_check.py` (`service_parity_dev2024.json`)
31,192 rows of 2024 (the development rows; no 2025 or 2026 row is read), eight blocks per row sent through the service in batches of 100.
Largest forecast difference from the model on the pipeline's features: 0.0 (tolerance 0.00001), 0 rows over tolerance. Largest feature
differences: rolling mean 2.1e-14, rolling std 8.2e-7 (pandas' rolling standard deviation is an online calculation that leaves about 1e-6
for near-identical values), all other features 0.

## Single-request baseline (`loadtest/single_request_baseline.py`, `single_request_baseline.json`)
One client container sending one request at a time (50 warm-up, then 500) to the service in a second container on a Docker network;
laptop with 8 logical cores, 1 uvicorn worker, 1 XGBoost thread. No concurrency: this is the cost of a single request, not a load test.

| Request | Failures | Client p50 | Client p95 | Client p99 | Client max | Service p95 |
|---|---|---|---|---|---|---|
| one station (`/predict`) | 0 | 4.01 ms | 4.77 ms | 5.29 ms | 6.14 ms | 2.86 ms |
| 17 stations (`/predict/batch`) | 0 | 10.51 ms | 11.75 ms | 12.60 ms | 34.56 ms | 9.46 ms |

Both are far below the 100 ms target (p95). A first run from the host through a port published by Docker Desktop gave about 50 ms per
request (`single_request_baseline_via_docker_desktop_port.json`). That delay is in Docker Desktop's network layer, not in the
service: the same requests sent from inside the container took 2.5 ms (p50). It is the reason the load test uses a second machine and
the service's internal address.
