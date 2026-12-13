# Six-hour-ahead urban PM2.5 forecasting across Ireland and Europe

Forecasts the **mean PM2.5 concentration of a 3-hour block, six hours ahead**, at urban air-quality monitoring stations, from the station's own
recent readings. The project covers the whole path: data collection and versioning, preprocessing, model selection and tracking, a forecast
service, load testing, and retraining with a promotion check.

PM2.5 (particles under 2.5 micrometres) harms health, and a short-range forecast could support public warnings. This is a course project (SETU,
Certificate in AI and Machine Learning, Data Handling and Infrastructure for AI) and is not used for any real warning.

**Questions.** Can PM2.5 be forecast six hours ahead from past measurements? Does a model trained on some cities work in cities it has never
seen?

## Contents

[Results](#results) · [How it fits together](#how-it-fits-together) · [Technologies](#technologies) · [Repository structure](#repository-structure) ·
[Set up](#set-up) · [Reproduce the work](#reproduce-the-work) · [Documentation](#documentation) · [Data sources and licences](#data-sources-and-licences) ·
[Acknowledgements](#acknowledgements)

## Results

17 stations: 12 in nine cities are used to train and develop the model; 5 in Derry, London and Paris are held out as unseen cities. The model in
use is an XGBoost regressor (**v4**, trained on 2018-2024). "Persistence" repeats the current block as the forecast. MAE is in µg/m³.

| 2025 data, never used to make a choice | Rows | v4 MAE | Previous model (v3) | Persistence |
|---|---|---|---|---|
| Test (11 of the 12 training stations) | 25,944 | 3.027 | 3.038 | 3.699 |
| Held-out stations (unseen cities) | 13,362 | 3.064 | 3.069 | 3.480 |

The main weakness is high values: above 25 µg/m³ the model under-predicts by 15 µg/m³ on average. Details are in the
[model card](docs/MODEL_CARD.md).

## How it fits together

```mermaid
flowchart LR
    A[EEA, EPA Ireland, UK-AIR] -->|download scripts| B[(GCS: raw files + manifest)]
    B --> C[Clean, aggregate, features, splits, scalers]
    C --> D[(GCS: versioned datasets and models)]
    D --> E[Training and MLflow tracking]
    E --> F[Model bundle, hash-checked]
    F --> G[FastAPI service in Docker]
    H[Retraining pipeline] -->|new data| D
    H -->|candidate, promotion check, decision| E
```

## Technologies

Python 3.14.2 · pandas, NumPy, PyArrow (Parquet) · scikit-learn (Ridge), XGBoost, PyTorch (GRU), Optuna · MLflow (tracking and model registry) ·
FastAPI and Uvicorn · Docker · Google Cloud Storage and Compute Engine · Locust and k6 (load testing) · pytest.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | data pipeline, evidence and analysis scripts, training, evaluation, retraining and deployment |
| `serving/`, `Dockerfile.serving` | the forecast service and its image |
| `bundles/` | the two committed model bundles (v3, v4) |
| `configs/` | one YAML file per training experiment |
| `loadtest/` | load generators and the scripts that run and summarise the tests |
| `tests/` | pytest tests on made-up data |
| `metadata/station_reference.csv` | the station table: the single source of station facts |
| `reports/` | result tables and records written by the scripts |
| `docs/` | milestone reports, model card, runbook and images |
| `Dockerfile` | the training image (CPU or GPU) |
| `requirements.txt` | every dependency, pinned |

`raw_data/`, `processed_data/`, `models/` and `mlruns/` are generated locally and are not committed.

## Set up

Needs Git, Python 3.14.2 and, for the service, Docker. A Google Cloud account is needed only to store data and models in a bucket or to run the
virtual machines.

```bash
git clone https://github.com/Dazzmondo/dh-PM2.5-forecast.git
cd dh-PM2.5-forecast
python -m venv .venv
source .venv/Scripts/activate        # Git Bash on Windows. Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

In PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. All commands below run from the repository root.

For the two steps that write to Cloud Storage, choose your own project and bucket name. No key file is used:

```bash
export GCP_PROJECT_ID="<your project id>"
export GCS_BUCKET_NAME="<a unique bucket name>"
gcloud auth application-default login
```

PowerShell: `$env:GCP_PROJECT_ID="..."` and `$env:GCS_BUCKET_NAME="..."`.

**Git Bash on Windows:** run `export MSYS_NO_PATHCONV=1` before any `docker run -v` command below, or Git Bash rewrites the folder paths and the
container cannot find its files.

## Reproduce the work

### What works from a clone

| Task | Needs beyond the clone |
|---|---|
| Tests, forecast service, single-request baseline | nothing (the model bundles are committed) |
| Data pipeline, analysis, training | the public downloads (step 1) |
| Retraining experiment | the v3 model folder and the 2026 snapshot (step 5) |

The project's bucket is private. A new download is **not byte-identical** to the data used here, because the sources revise and add values, so
counts and scores can differ slightly.

### 1. Data pipeline

```bash
python src/download_ukair.py && python src/download_eea.py && python src/download_epa.py && python src/download_source_metadata.py
python src/canonicalize_raw_data.py && python src/validate_data_quality.py && python src/aggregate_to_3hour.py \
  && python src/feature_extraction.py && python src/create_splits.py && python src/fit_scalers.py
```

Optional, to store the raw files and the processed datasets in your bucket with their manifests:

```bash
python src/upload_raw_data.py && python src/store_preprocessed_data.py
```

With the data as used in the project, the splits have 123,364 training rows, 31,192 development rows (2024), 25,944 test rows (2025) and 13,362
held-out rows.

### 2. Evidence and exploratory analysis

Each script reads `processed_data/`, changes nothing and writes to `reports/`.

```bash
for s in src/check_negative_values.py src/check_high_values.py src/check_time_labels.py src/check_block_rule.py \
  src/check_training_coverage.py src/baseline_persistence.py src/eda_*.py; do python "$s" || break; done
```

### 3. Model training and experiments

The selected model:

```bash
export DATASET_RUN_ID=20261019T213934Z
python src/train.py --config configs/xgboost_tuned_v1.yaml --save-model
```

Expected on the project's data: selection-fold MAE 3.339 and 2024 MAE 3.147 (persistence 3.869). `DATASET_RUN_ID` is recorded with the run.

In the training container:

```bash
docker build -t pm25-m3:cpu --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
docker run --rm -v "$PWD/processed_data:/app/processed_data:ro" -v "$PWD/mlruns:/app/mlruns" -v "$PWD/reports:/app/reports" \
  pm25-m3:cpu src/train.py --config configs/xgboost_tuned_v1.yaml
```

Every other experiment is one file in `configs/` (`python src/train.py --config configs/<name>.yaml`); the GRU uses `train_gru.py`, and the
searches use `tune_xgboost.py`, `tune_ridge.py` and `tune_gru.py`. The order, the results and the compute benchmark are in
[M3](docs/M3.md).

### 4. Inference service

```bash
docker build -f Dockerfile.serving -t pm25-service --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
docker run --rm -p 8000:8000 -v "$PWD/bundles/xgboost_v4:/bundle:ro" pm25-service
```

Open `http://localhost:8000/docs` for the API page. A request gives one station and its last eight consecutive 3-hour blocks (UTC), oldest first:

```bash
curl -s http://localhost:8000/predict -H "Content-Type: application/json" -d '{"station_id":"IE0028A","blocks":[
 {"block_start_utc":"2026-06-14T15:00:00Z","pm25_mean":6.1},{"block_start_utc":"2026-06-14T18:00:00Z","pm25_mean":7.4},
 {"block_start_utc":"2026-06-14T21:00:00Z","pm25_mean":8.0},{"block_start_utc":"2026-06-15T00:00:00Z","pm25_mean":6.8},
 {"block_start_utc":"2026-06-15T03:00:00Z","pm25_mean":5.2},{"block_start_utc":"2026-06-15T06:00:00Z","pm25_mean":7.9},
 {"block_start_utc":"2026-06-15T09:00:00Z","pm25_mean":6.3},{"block_start_utc":"2026-06-15T12:00:00Z","pm25_mean":5.5}]}'
```

`/predict/batch` takes `{"requests": [...]}` with up to 100 such requests. `/health` and `/model` report the state and the model in use.

### 5. Retraining experiment

Retrains on 2018-2024 and checks the candidate against the current model on 2026, which neither was trained on. Besides step 1 it needs the v3
model folder (`models/xgboost/v3/`, from the project's bucket) and the 2026 snapshot
([runbook, M4-1](docs/GCP_RUNBOOK.md)). The commands below write to `trial/`, so the project's records of the real decision are kept:

```bash
python src/m4_prepare_2026.py
python src/m4_control_run.py
python src/m4_pipeline.py evaluate --store trial/mlruns --reports trial/reports --bundle-out trial/bundle
python src/m4_error_analysis.py --no-tracking
```

`evaluate` stops after its recommendation. The decision is a separate command, `python src/m4_pipeline.py decide promote --reason "<why>"`,
run with the same options (`keep` instead of `promote` keeps the current model). The control run and the error analysis rewrite their own files in `reports/m4/`.

### 6. Deployment and rollback

The deployment step starts the service on the bundle that the MLflow registry marks as champion. The registry is local (`mlruns/m4/`, made by
step 5), so on a clone without it, name the bundle by its hash (in `bundles/xgboost_v4/bundle.json`):

```bash
python src/m4_deploy.py up --bundle-sha256 <bundle_sha256>
python src/m4_deploy.py up          # with the registry
python src/m4_deploy.py rollback    # with the registry: champion -> previous -> champion, timed
```

### 7. Load tests

A single-request baseline runs against any running service:

```bash
python loadtest/single_request_baseline.py http://localhost:8000
```

The load tests run on Compute Engine virtual machines, described step by step in the [runbook](docs/GCP_RUNBOOK.md): a manual session driven by
Locust, and an unattended one (`loadtest/run_tests.sh`) with repeats, a fixed-rate test with k6, a load balancer and failover.
`loadtest/summarise.py` turns the raw results into the tables in `reports/m4/`.

## Documentation

| Document | What it covers |
|---|---|
| [M1](docs/M1.md) | storage, versioning, preprocessing and data splits |
| [M2](docs/M2.md) | data understanding, exploratory analysis and the pipeline |
| [M3](docs/M3.md) | model selection, tuning, experiment tracking and compute |
| [M4](docs/M4.md) | the service, load testing, retraining and deployment |
| [Model card](docs/MODEL_CARD.md) | intended use, performance, limitations and reproduction |
| [Profiling report](docs/PROFILING_REPORT.md) | where training time goes |
| [Hyperparameter history](docs/HYPERPARAMETER_HISTORY.md) | every search and its decision |
| [Runbook](docs/GCP_RUNBOOK.md) | the Google Cloud sessions, command by command |

The milestone reports describe the project as it was when each was submitted.

## Data sources and licences

The data describe places, not people: each station is a public monitoring code and location.

| Source | Licence | Attribution |
|---|---|---|
| UK-AIR (Defra) | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) | UK-AIR data, Defra. Contains public sector information licensed under the Open Government Licence v3.0 |
| [airquality.ie](https://airquality.ie/readings) (EPA Ireland) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | airquality.ie, EPA Ireland. The readings are not yet validated and may be revised |
| European Environment Agency | [CC BY](https://www.eea.europa.eu/en/legal-notice) | European Environment Agency |

The processed data and models are derived from these sources: hourly values are cleaned, aggregated to 3-hour means and turned into features.
The download scripts respect `robots.txt` (UK-AIR data come from its `.RData` files), identify themselves and pause between requests. No
credentials are stored in the code. No open-source licence is granted for the code itself.

## Acknowledgements

Thanks to the three data providers and to the module's lecturer for feedback on the milestones. AI tools (Claude Code, Claude Chat and ChatGPT)
were used throughout; how, and where they were wrong, is set out in the "AI Usage Disclosure" section of the final report.
