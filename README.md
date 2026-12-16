# Six-hour-ahead urban PM2.5 forecasting across Ireland and Europe

Forecasts the **mean PM2.5 concentration of a 3-hour block, six hours ahead**, at urban air-quality monitoring stations, from the station's own
recent readings. A forecast is issued when a 3-hour block (on the fixed UTC clock) ends; the target is the block that starts 3 hours later, which
is 6 hours after the latest block used started. The project covers the whole path: data collection and versioning, preprocessing, model selection and tracking, a forecast
service, load testing, and retraining with a promotion check.

PM2.5 (particles under 2.5 micrometres) harms health, and a short-range forecast could support public warnings. This is a course project (SETU,
Certificate in AI and Machine Learning, Data Handling and Infrastructure for AI) and is not used for any real warning.

**Questions.** Can PM2.5 be forecast six hours ahead from past measurements? Does a model trained on some cities work in cities it has never
seen?

## Contents

[Technologies](#technologies) · [Architecture](#architecture) · [Features](#features) · [Project structure](#project-structure) · [Data](#data) ·
[How the data are prepared](#how-the-data-are-prepared) · [Models](#models) · [Design decisions](#design-decisions) · [Serving and retraining](#serving-and-retraining) · [Objectives](#objectives) ·
[Results](#results) · [Performance](#performance) · [Limitations](#limitations) · [Future improvements](#future-improvements) · [Set up](#set-up) ·
[Reproduce the work](#reproduce-the-work) · [Troubleshooting](#troubleshooting) · [Where the results are](#where-the-results-are) · [Documentation](#documentation) · [What I learned](#what-i-learned) ·
[AI use](#ai-use) · [Resources](#resources) · [Data sources and licences](#data-sources-and-licences) · [Acknowledgements](#acknowledgements)

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.14.2 | all pipeline, training, service and load-test code |
| pandas, NumPy, PyArrow | cleaning, aggregation, features and Parquet files |
| rdata | reading the UK-AIR R data files |
| Google Cloud Storage | raw files, processed datasets, models and their manifests |
| Google Compute Engine | CPU and GPU benchmark, load tests |
| Google internal passthrough load balancer | load-balancer and failover tests |
| scikit-learn | Ridge regression |
| XGBoost | the selected model |
| PyTorch | the GRU comparison and its profiling |
| Optuna | random and TPE parameter search |
| MLflow | experiment tracking and the model registry |
| FastAPI, Uvicorn | the forecast service |
| Docker | the training and service images |
| Locust, k6 | closed-loop and fixed-rate load tests |
| Matplotlib | figures |
| pytest | 101 automated tests |

Exact versions are in [`requirements.txt`](requirements.txt).

## Architecture

![System architecture: sources, storage, processing, training, model bundle, deployment, service and retraining](docs/images/architecture.png)

The deployed system is **one machine** running the service. A load balancer is set up only for load testing and is not part of the deployment.

## Features

- **Forecast API** for one station or up to 100 requests, with an interactive page at `/docs`.
- **Strict input checks:** anything that would give a plausible but wrong forecast is refused.
- **Hashed model bundles,** verified when the service starts.
- **Versioned data:** every raw file and dataset is recorded with its SHA-256 in a manifest.
- **Leakage controls** across time and between cities, with tests.
- **Tracked experiments:** each model can be traced to its data, code and settings.
- **Guarded retraining:** a trigger, a promotion check and a recorded human decision.
- **Deployment and rollback** in one command each.

## Project structure

```text
dh-PM2.5-forecast/
├── Dockerfile              training image (CPU or GPU)
├── Dockerfile.serving      service image
├── requirements.txt        every dependency, pinned
├── metadata/
│   └── station_reference.csv   the station table: the single source of station facts
├── src/                    download, cleaning, features, splits, analysis,
│                           training, evaluation, retraining and deployment
├── serving/
│   ├── app.py              the API and its input checks
│   ├── features.py         the service's own feature code
│   └── bundle.py           bundle loading and hash checks
├── bundles/                the committed models, v3 and v4
├── configs/                one YAML file per training experiment
├── loadtest/               Locust, k6, the unattended test script and the summaries
├── tests/                  pytest tests on made-up data
├── reports/                result tables, figures and records written by the scripts
└── docs/                   milestone reports, model card, runbook and images
```

`raw_data/`, `processed_data/`, `models/` and `mlruns/` are generated locally and are not committed.

## Data

17 urban monitoring stations, hourly PM2.5, from three official open sources, 2018-2025 (86 raw files), plus 2026 (to 30 November) for retraining.

| Source | Stations | Cities | Format and status |
|---|---|---|---|
| European Environment Agency | 7 | Athens (2), Copenhagen, Madrid (2), **Paris (2)** | Parquet, verified |
| EPA Ireland (airquality.ie) | 6 | Cork, Dublin (2), Galway, Limerick, Waterford | CSV, not validated |
| UK-AIR (Defra) | 4 | Belfast, **Derry**, **London (2)** | R data files |

The five stations in **bold** cities are held out: they are never used for training or development. The Irish series start in 2022.

| Split | Period and stations | Rows | Used for |
|---|---|---|---|
| Train | 2018-2023, 12 stations | 123,364 | fitting and cross-validation |
| Development | 2024, same stations | 31,192 | every modelling choice |
| Test | 2025, same stations | 25,944 | final evaluation |
| Held-out test | 2025, five held-out stations | 13,362 | unseen cities |
| 2026 | January to November, 12 stations | 29,527 | the retraining promotion check |

## How the data are prepared

1. **One hourly table in UTC.** The sources label time differently (EEA on UTC+1, EPA at the end of the hour, UK-AIR in UTC). Values the EEA
   flags as invalid become missing, and rows before 2018 are dropped.
2. **A written rule for extreme values.** A value above 500 µg/m³ is kept only if it lasts and a nearby station confirms it. Seven values failed
   and were set to missing. Small negative readings (instrument noise) are kept.
3. **3-hour blocks** on the fixed UTC clock. A block needs at least 2 of its 3 hours. Nothing is imputed or interpolated.
4. **Ten model inputs:** the current block and the three before it, the mean and standard deviation of the last eight blocks, and the sine and
   cosine of the local hour and month. Station, city, country and coordinates are **not** inputs, so the model can be used in a new city.
5. **No leakage:** inputs use only the current and earlier blocks, rows that cross a split boundary are excluded, and anything learned from data
   (such as scalers) is fitted on training rows only.

Exploratory analysis, on training and development data only (apart from a count of missing hours over all stations and years), shaped these choices: most missing hours are in outages of a day or more (so no
gap filling), the target is strongly skewed, there are daily and yearly cycles, and the station explains only about 15% of the variance.
101 automated tests cover the aggregation, features, splits, rules and service.

## Models

Every model had to beat persistence. Development year 2024:

| Model | What it is | MAE | RMSE | Better than persistence |
|---|---|---|---|---|
| Persistence | repeat the current block | 3.869 | 7.99 | baseline |
| Rolling mean | average of the recent blocks | 3.853 | 7.28 | 0.4% |
| Ridge | linear regression | 3.471 | 6.58 | 10% |
| XGBoost, starting values | gradient-boosted trees | 3.152 | 6.26 | 19% |
| **XGBoost, tuned (selected)** | the same, after a parameter search | **3.147** | **6.26** | **19%** |
| GRU, tuned (3 seeds) | recurrent neural network on the eight blocks | 3.187 | 6.40 | 18% |

The same time yesterday was also tried as a baseline and was worse than persistence.

**Tuning.** Random search and Bayesian search (TPE) on three time-ordered folds gave the same result. Tuning improved the folds by only 0.48%.
The selected settings are a learning rate of 0.008, depth 6, 3,682 boosting rounds and an absolute-error objective.

**What did not help.** A log-transformed target, extra or longer input windows and adding place (latitude, longitude, country) were not adopted.

### Model card summary

The full card, with per-station results and reproduction steps, is [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

| Field | Content |
|---|---|
| Model | XGBoost 3.4.1 regressor, absolute-error objective, 3,682 rounds, seed 1. v4 is in use; v3 was the previous model |
| Output | Mean PM2.5 (µg/m³) of the 3-hour block starting six hours after the current block; a point forecast |
| Inputs | Current block, three lags, 8-block mean and standard deviation, sine and cosine of local hour and month; no place inputs |
| Training data | v4: 154,574 rows, 12 stations, 2018-2024 (Irish from 2022); v3: 123,364 rows, 2018-2023 |
| Intended use | A course experiment on forecasting and on transfer to unseen cities |
| Excluded uses | Health, regulatory, warning or operational decisions; other horizons, pollutants or averaging periods; unlike settings without a new evaluation |
| v4 MAE (persistence) | 2025 test 3.027 (3.699); unseen cities 3.064 (3.480); 2026 check 2.833 (3.432) |
| Limitations | Under-predicts values above 25 µg/m³ by 15.0 on average and loses to persistence there; no weather inputs or uncertainty; short, unvalidated Irish record |
| Ethics | Public data, no personal data; a low forecast could mislead, so persistence is shown beside it in evaluation |
| Releases | v3 tuned and frozen 15 November 2026; v4 retrained and promoted 11 December 2026 |

## Design decisions

### Why object storage and not a database?
The data are historical files, read in batches and never updated in place. A database, BigQuery or a feature store would add set-up without adding
capability: the 3-hour table has 319,000 rows and loads in pandas in seconds. Processed layers are Parquet, which is typed, compressed and columnar.

### Why split by time and by city?
A random split would put neighbouring hours of one pollution episode on both sides. Splitting by year tests the future, and holding out whole
cities tests places the model has never seen. Two stations in one city share episodes, so the city is held out, not the station.

### Why XGBoost?
It was the most accurate, trains in seconds on a CPU, needs no scaling and handles thresholds and interactions such as a high reading on a winter
evening. The GRU cost more to train and was not better. One model serves all stations, so it can forecast for a new city.

### Why an absolute-error objective?
It matches the metric. Changing to it gained 4.3%, far more than the 0.48% from tuning.

### Why no place inputs?
Latitude, longitude and country did not help in leave-one-city-out tests, and without them the model can be used in a new city.

### Why a CPU and not a GPU?
For the selected model a GPU saved about 9 seconds per fit with no gain in accuracy, and obtaining one took about four hours of refused requests.

### Why does the service have its own feature code?
If training and serving shared one function, a parity test would compare it with itself. With two implementations the test means something: on
31,192 rows they gave the same forecasts.

### Why does a person decide the promotion?
A change to the deployed model should have a reason on record, and one retraining a year does not justify a scheduler that promotes by itself.

### Why a mounted bundle, a virtual machine and no Kubernetes?
A new model needs no image rebuild, and rolling back is a restart on the previous bundle. The real demand is one batch every 3 hours, so there is
nothing for Kubernetes or autoscaling to scale to.

## Serving and retraining

**The service** (FastAPI in Docker) has `/health`, `/model`, `/predict` and `/predict/batch` (up to 100 requests). A request gives a station and
its last eight 3-hour means. Input that would give a plausible but wrong forecast is refused (gaps, wrong order, unknown station, missing time
zone). The model is not built into the image: a **bundle** of model, settings and file hashes is mounted read-only and checked at start-up.
The service gave exactly the same forecasts as the offline model on 31,192 rows.

**Retraining.** One command ingests new data, checks that there is enough of it (12 months, 10 of 12 stations at least 75% complete), retrains,
registers the candidate and compares it with the current model, then stops. A person records the decision with a reason.

**The retraining experiment.** v4 added 2024 to the training years, with every setting unchanged (2024 had been the development year, so it is
not newly collected data). On 2026, which neither model was trained on, MAE was 2.833 against 2.842 for v3 (persistence 3.432). The improvement
is very small but consistent, all promotion checks passed, and v4 was promoted.

**Deployment and rollback.** An MLflow registry marks the champion and previous versions, and the deployment step starts the matching bundle.
Rollback took about 6 seconds on a laptop, during which the service is down.

## Objectives

| Objective | Outcome |
|---|---|
| Forecast the 3-hour mean PM2.5 six hours ahead better than persistence | Met: 18% better on 2025 |
| Show whether the model works in cities it has never seen | Met: 12% better, a smaller gain |
| Test whether geographic diversity in training helps generalisation | Partly: place inputs did not help, except slightly in Ireland |
| Forecast high-pollution episodes usefully | Not met: worse than persistence above 25 µg/m³ |
| Store raw and processed data in the cloud, with every version traceable | Met |
| Prevent data leakage in time and between cities | Met |
| Build a repeatable pipeline from download to model-ready splits | Met, though a new download is not byte-identical |
| Compare persistence, linear regression, XGBoost and a GRU | Met: Ridge was the linear model |
| Record every experiment so any model can be traced to its data | Met, though records on deleted cloud machines survive only as exported tables |
| Serve forecasts through a validated API with p95 under 100 ms | Met |
| Measure how the service scales and behaves when a machine fails | Met in tests; the deployment is one machine |
| Retrain on new data and promote only on evidence, with rollback | Met: run by hand |
| Improve the model by retraining on extended data | Partly: about 0.3%, no clear change in unseen cities |
| Let someone else reproduce the results from the repository | Partly: exact data on request; a rebuild differs slightly |

## Results

The model in use is an XGBoost regressor, **v4**, trained on 2018-2024. "Persistence" repeats the current block as the forecast. MAE is the mean
absolute error in µg/m³ (lower is better).

| 2025 data, never used to make a choice | Rows | v4 MAE | Previous model (v3) | Persistence |
|---|---|---|---|---|
| Test (11 of the 12 training stations) | 25,944 | 3.027 | 3.038 | 3.699 |
| Held-out stations (unseen cities) | 13,362 | 3.064 | 3.069 | 3.480 |

The 2025 data were scored once after v3 was frozen, and compared again only after the decision to promote v4 had been recorded.

- **Past measurements help, modestly.** v4 is about 18% better than persistence on the test year, and v3 beat persistence at every station.
- **It carries over to unseen cities, with less gain:** about 12% better than persistence in Derry, London and Paris.
- **The main weakness is high values.** Above 25 µg/m³ the model under-predicts by 15 µg/m³ on average and is worse than persistence. Winter and
  evening forecasts are the hardest. The likely reason, not tested, is that pollution episodes depend on weather, which is not an input.

## Performance

The target was a 95th-percentile latency (p95) under 100 ms with no failures. Real demand is one batch of 17 forecasts every 3 hours. One
8-vCPU virtual machine ran the service and another generated the load. Medians of five repeats:

| Worker processes | One station, requests/s | 17 stations, requests/s |
|---|---|---|
| 1 | 373 | 87 |
| 2 | 669 | 170 |
| 4 | 1,137 | 326 |
| 8 | 1,635 | 476 |

- **More worker processes scale one machine a long way:** prediction is CPU work, so each worker serves one request at a time.
- **At a fixed request rate (open loop) the limit is lower.** At 90% of capacity every request was sent and median p95 stayed under 25 ms,
  although one single-station repeat reached 125 ms; at 100% the target was missed. Plan for no more than 90%.
- **Results vary between sessions.** These medians are 8 to 21% below a first, single run on another pair of machines.

**Two machines behind a load balancer** (p95 under 100 ms, five repeats):

| | One machine | Two machines |
|---|---|---|
| One station, requests/s | 1,760 | 3,507 |
| 17 stations, requests/s | 445 | 922 |

**Failover** (one of two machines, 817 requests/s for 3 minutes, five repeats; failed requests of about 147,000):

| What happened to one machine | Connections kept open | New connection per request |
|---|---|---|
| Service killed, later restarted | 245 to 342 | 2,882 to 4,423 |
| Model swapped, later swapped back | 272 to 314 | 5,756 to 6,204 |

- **The second machine doubled capacity**, with no failed request in the capacity runs.
- **A load balancer limits the disruption but does not remove it.** The health check removes a dead machine, but a log of its state,
  read about every 8 s, showed a model swap in only 6 of 10 runs. Whether draining a machine before a swap would help was not tested.

![p95 latency and throughput against concurrent users](docs/images/m4_loadtest_latency_throughput.png)

Full tables and method: [M4, section 3](docs/M4.md).

## Limitations

- One development year and one retraining.
- PM2.5 history is the only input, so high values are poorly forecast.
- The Irish time convention was inferred from the data.
- No live monitoring or scheduled retraining.
- No authentication or encryption of traffic on the service.
- The deployment is one machine.

## Future improvements

- Add weather and neighbouring-station inputs, and judge them on the peaks.
- Forecast quantiles as well as a single value.
- Re-tune when data is added.
- Repeat the 2026 comparison on verified data.
- Monitor live error as labels arrive, and let it trigger retraining.
- Schedule the pipeline while keeping the human decision.
- If availability matters, run two instances behind a load balancer and test whether draining one before a model change helps.

## Set up

Needs Git, Python 3.14.2 and, for the service, Docker. A Google Cloud account is needed only to store data and models in a bucket or to run the
virtual machines.

```bash
git clone https://github.com/Dazzmondo/dh-PM2.5-forecast.git
cd dh-PM2.5-forecast
python -m venv .venv
source .venv/Scripts/activate        # Git Bash on Windows. Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q            # expected: 101 passed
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

The commands are written for bash: Git Bash on Windows, or a Linux or macOS shell. In PowerShell, use `$env:NAME="value"` instead of
`export NAME=value`, join lines that end in `\`, and run the `for` loop, the `curl` request and the `mkdir ... && cp` line in Git Bash. Times are
from a laptop with 4 cores (i7-8565U).

### What works from a clone

| Task | Needs beyond the clone |
|---|---|
| Tests, forecast service, single-request baseline | nothing (the model bundles are committed) |
| Data pipeline, analysis, training | the public downloads (step 1) |
| Retraining experiment | the v3 model folder and the 2026 snapshot (step 5) |

The project's bucket is private. Read-only access is given to assessors' Google accounts on request (message me on the course Slack). A new download is **not byte-identical** to the data used here, because the sources revise and add values, so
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

Expected on the project's data: selection-fold MAE 3.339 and 2024 MAE 3.147 (persistence 3.869). `DATASET_RUN_ID` is recorded with the run. Training takes about 6 minutes. `--save-model` saves to the next free folder, so on a fresh clone it
is `models/xgboost/v1` (the project's own copy is `v3`).

**Final scores on 2025 and the held-out cities.** Run this once, on a model that will not be changed afterwards:

```bash
python src/final_evaluation.py --model-dir models/xgboost/v1 --confirm-freeze
```

Expected on the project's data: 2025 test MAE 3.038 (persistence 3.699) and held-out cities MAE 3.069 (persistence 3.480), saved to
`reports/final/`. A second run on the same folder is refused.

To browse the experiments, run `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` and open the address it prints.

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

The answer to this request, with model v4, has `"forecast_pm25": 6.135595798492432` for the block from 18:00 to 21:00 UTC.

`/predict/batch` takes `{"requests": [...]}` with up to 100 such requests. `/health` and `/model` report the state and the model in use. Press
Ctrl+C to stop the service.

### 5. Retraining experiment

Retrains on 2018-2024 and checks the candidate against the current model on 2026, which neither was trained on. It needs:

- the data from step 1;
- Docker running, with the `pm25-service` image from step 4 built. The check times the service in a container, and without it there is no
  recommendation;
- the v3 model folder and the 2026 snapshot.

The model folder can be made from the committed bundle:

```bash
mkdir -p models/xgboost/v3 && cp bundles/xgboost_v3/model.json bundles/xgboost_v3/config.yaml models/xgboost/v3/
```

The snapshot is in the project's private bucket (read access on request), so rebuild it from the sources:

```bash
python src/download_ukair.py --years 2026 --exclude-held-out --out raw_data_m4/snapshot_2026-12-11
python src/download_epa.py --start 2026-01-01 --end 2026-11-30 --exclude-held-out --out raw_data_m4/snapshot_2026-12-11
python src/download_eea.py --dataset up-to-date --exclude-held-out --out raw_data_m4/snapshot_2026-12-11
python src/m4_prepare_2026.py --write-manifest
```

Then run the experiment. Writing to `trial/` keeps the project's records of the real decision:

```bash
python src/m4_prepare_2026.py
python src/m4_control_run.py
python src/m4_pipeline.py evaluate --store trial/mlruns --reports trial/reports --bundle-out trial/bundle
python src/m4_pipeline.py decide promote --reason "<why>" --store trial/mlruns --reports trial/reports --bundle-out trial/bundle
python src/m4_error_analysis.py --no-tracking
```

`evaluate` stops after its recommendation and `decide` records your decision (`keep` instead of `promote` keeps the current model). Together
these commands take about 6 minutes.

Expected on the project's data: the control run passes, v4's 2026 MAE is 2.833 against 2.842 for v3 (persistence 3.432), and the recommendation
is to promote.

The control run checks that the retraining code reproduces v3 **exactly**: it refits v3 and compares its 2024 predictions with the saved
model's (tolerance 0.00001 µg/m³). On a fresh download it may report a difference, because the sources revise their data. The other
commands do not depend on its result, and the control run and the error analysis rewrite their own files in `reports/`.

### 6. Deployment and rollback

The deployment step starts the service on the bundle that the MLflow registry marks as champion. The registry is local (`mlruns/m4/`, made by
step 5), so on a clone without it, name the v4 bundle by its hash:

```bash
python src/m4_deploy.py up --bundle-sha256 57899fe652a3858b70b0ce69d1d06ec416b84a264d4c681556cb78f0059c4beb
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
`python loadtest/summarise.py` turns the raw results of the manual session into the tables in `reports/m4/`, and with `--repeats` those of the
unattended one.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `No module named pytest` or other missing packages | the virtual environment is not active | activate `.venv`, then `pip install -r requirements.txt` |
| In Git Bash, a container cannot find its files, or a `/health` path is rewritten | Git Bash converts paths starting with `/` | `export MSYS_NO_PATHCONV=1`, or run the command in PowerShell |
| PowerShell refuses to run `gcloud` | script execution is blocked for `gcloud.ps1` | call `gcloud.cmd` |
| `BUNDLE CHECK FAILED` when the service starts | the bundle folder is not mounted, or a file differs from its hash | mount a folder from `bundles/`; restore it with `git checkout` |
| `STOPPED: no bundle with hash ...` | the registry names a model that is not in `bundles/` | deploy by hash with `--bundle-sha256` |
| The control run reports a difference | a fresh download differs because the sources revise their data | expected; the other commands do not depend on it |
| Docker permission denied on a new virtual machine | the user is not yet in the `docker` group | `sudo usermod -aG docker $USER && newgrp docker` |
| `ZONE_RESOURCE_POOL_EXHAUSTED` | the zone has no free machines of that type | use another zone |

## Where the results are

| File | What it holds | Written by |
|---|---|---|
| `reports/m3/run_summary.csv` | one row per experiment run, search trials excluded (134 rows): settings, scores, and the lineage that ties each run to its code, data and machine | `src/export_runs.py` |
| `reports/m3/hpo_trials.csv` | **every hyperparameter-search trial** (820 rows: 780 XGBoost, 40 GRU): the sampler and seed, each value tried, and the score in each of the three validation folds. This is the record behind the tuning decisions | `src/export_runs.py` |
| `reports/m3/gru_search/` | the GRU search's trials and the importance of each hyperparameter | `src/tune_gru.py` |
| `reports/m3/ridge_sweep/` | validation error across the Ridge regularisation strengths | `src/tune_ridge.py` |
| `reports/m3/window_length/` | validation error with rolling statistics over 8, 16 and 24 blocks | `src/check_window_length.py` |
| `reports/m3/error_analysis/` | errors by station, city, country, year, month, weekday, local hour and concentration band, for each model | `src/error_analysis.py` |
| `reports/m3/m3_benchmark/` | training and prediction times on the laptop, the CPU VM and the GPU VM | `src/benchmark.py` |
| `reports/m3/profiling/` | where the training time goes: operators, batch size and data transfer | `src/profile_xgboost.py`, `src/profile_gru.py` |
| `reports/m3/figures_data/` | the numbers behind each Milestone 3 figure | `src/plot_results.py` |
| `reports/final/` | final 2025 and held-out scores by station, for each model | `src/final_evaluation.py` |
| `reports/eda/`, `reports/figures/` | exploratory tables and figures | `src/eda_*.py` |
| `reports/m4/promotion_check.json`, `decision.json` | the promotion check of v4 and the recorded decision | `src/m4_pipeline.py` |
| `reports/m4/comparison_2025/` | v3 against v4 on 2025 | `src/m4_pipeline.py` |
| `reports/m4/registry_export.csv` | model registry versions and aliases | `src/m4_pipeline.py` |
| `reports/m4/loadtest/`, `loadtest_repeat/` | load-test tables and records | `loadtest/summarise.py`, `run_tests.sh` |
| `bundles/` | the two model bundles the service can load | training and retraining |

## Documentation

| Document | What it covers |
|---|---|
| [Final report](docs/FinalReport20119105.pdf) | the whole project in one report, as submitted for assessment |
| [M1](docs/M1.md) | storage, versioning, preprocessing and data splits |
| [M2](docs/M2.md) | data understanding, exploratory analysis and the pipeline |
| [M3](docs/M3.md) | model selection, tuning, experiment tracking and compute |
| [M4](docs/M4.md) | the service, load testing, retraining and deployment |
| [Model card](docs/MODEL_CARD.md) | intended use, performance, limitations and reproduction |
| [Profiling report](docs/PROFILING_REPORT.md) | where training time goes |
| [Hyperparameter history](docs/HYPERPARAMETER_HISTORY.md) | every search and its decision |
| [Runbook](docs/GCP_RUNBOOK.md) | the Google Cloud sessions, command by command |

The milestone reports describe the project as it was when each was submitted.

## What I learned

| What I learned | What supports it |
|---|---|
| To distrust a design that has not been run | plans that passed several reviews still failed when run; rehearsals and known results found the faults |
| The choice of loss and the evaluation design mattered far more than tuning | changing to absolute error gained 4.3%; tuning gained 0.48% |
| More data doesn't automatically mean a much better model | a whole extra year changed MAE by only about 0.01 µg/m³ |
| One measurement is not a result | five repeats gave 8 to 21% less capacity than the single first run |
| Public data can't be taken at face value | sources label time differently, mark bad values with codes such as −999, report negative readings and have whole months missing |

## AI use

Generative AI tools were used throughout this project. They wrote much of the code and text; I directed the work, made the decisions, and checked,
challenged and often rejected or changed what they proposed. I am responsible for the content of the repository.

### My role

- **The design came from me:** the research questions, the target (a 3-hour mean six hours ahead), the cities, stations and data sources, the use of
  Cloud Storage and Parquet, the split by time and by held-out city, the models to compare, the evaluation design and the compute plan.
- **I set the working rules:** the AI was not to commit or push, edit a submitted report, or add files, tools or rules I had not approved, and it had
  to propose changes and show evidence first. When it broke a rule or did not follow an instruction, I stopped it and had the work corrected.
- **I guided it with the course:** sample code from the labs, principles from the lectures, the marking rubrics and the lecturers' feedback. I put
  open questions to the lecturers myself.
- **I did not rely on one opinion:** I put each tool's suggestions to the others, asked for disagreements and justifications, and decided myself.
- **I ran the project:** every cloud session from my own accounts and terminal (quotas, budget alerts, creating and deleting the virtual machines),
  the screenshots, the model promotion decision and every commit. I checked every line of the code.

### Tools

| Tool | Models | When | Access |
|---|---|---|---|
| Claude Code (Anthropic's coding agent) | Claude Sonnet 5.5 | from late in Milestone 1 | the repository and a terminal on my computer |
| Claude Chat | Claude Sonnet 5 (Milestones 1 and 2), Sonnet 5.5 (Milestones 2 to 4), Opus 5.5 (Milestone 4) | all four milestones | no access to my computer or cloud account |
| ChatGPT (OpenAI) | the free public version at the time | all four milestones, for design discussion and review | a chat window |

### What the AI did

| Sprint | What it did |
|---|---|
| 1: storage and splits | Claude Chat helped build most of the first storage, preprocessing and split scripts and documents. Claude Code joined near the end and completed and tested the download scripts. |
| 2: exploratory analysis and pipelines | Claude Code turned my decisions into the analysis scripts and drafted documents. ChatGPT drew the pipeline diagram, which I corrected over several versions. |
| 3: models and MLOps | Claude Code proposed code, experiment structure and search ranges, and ran the experiments. |
| 4: serving and retraining | Claude Code wrote the service, retraining pipeline, deployment step, load-test scripts and error analysis. |

Claude Code also supplied the commands for the cloud sessions, diagnosed errors, and drafted this README and the first draft of the final report.
Claude Chat and ChatGPT were mainly used to challenge designs and to review work against the rubrics.

### Where the AI was wrong, and what I did

| Milestone | What the AI got wrong or proposed | What I did |
|---|---|---|
| 2 | Added bootstrap confidence intervals that the project did not justify | Judged them unnecessary complexity for that analysis and had the code and documents restored. The later decision to promote v4 depended on an interval, so a bootstrap was used there |
| 2 | Quoted licence terms in wording that did not match the source pages, and gave links that did not work | Checked them against the pages, supplied the page text and had them corrected |
| 2 | Added a second requirements file | Had it removed: one file only |
| 2 | Claimed a change between Milestones 1 and 2 that Milestone 1 already contained, and suggested rewriting Git history | Rejected both |
| 2 | Kept advising a `.gitignore` change I had already refused, and did not follow an instruction because of its own concerns | Restated the rule: raise concerns, but I decide |
| 3 | Planned the experiments as if the starting hyperparameters would stay fixed, and did not tell me the values or ranges it had chosen | Required tuning, and reviewed and recorded a justification for every value before freezing |
| 3 | Left wrong numbers in the report after being asked to check them | Asked for repeated checks until they were found |
| 3 | Built the profiling report around the GRU rather than the selected model, and let profiling data be overwritten without warning | Challenged it, and required a warning and a list before anything is lost |
| 3 | Gave out-of-date cloud console guidance and prices | Corrected it against the live console and the billing records |
| 4 | Claude Chat's first brief misstated the rule for extreme values and applied a split rule to the test set | Not adopted |
| 4 | ChatGPT suggested the service share the training feature code, so the parity test would test nothing | Not adopted |
| 4 | Added rules and hard stops without proposing them | Objected; each was kept, softened or removed after discussion |
| 4 | Proposed changes from earlier milestones without justification, including a different operating system | Required continuity, or a written reason for each change |
| 4 | First analysis of the 2026 gaps counted only missing rows | Questioned the data and required a station-by-station check |
| 4 | The first load-test reset would have overstated throughput | Caught in a rehearsal and fixed |
| 4 | Recommended a single load-test run | Accepted it first for early results and a view of the cost, then required five repeats, an open-loop test, a load balancer and failover |

These are examples from the project's records, not a complete list.

## Resources

| Resource | Used for |
|---|---|
| [EEA Air Quality Download Service](https://eeadmz1-downloads-webapp.azurewebsites.net), [airquality.ie](https://airquality.ie/readings), [UK-AIR](https://uk-air.defra.gov.uk/) | the data (licences below) |
| [Python](https://www.python.org/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Apache Arrow](https://arrow.apache.org/), [rdata](https://github.com/vnmabus/rdata) | processing and file formats |
| [scikit-learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/), [PyTorch](https://pytorch.org/), [Optuna](https://optuna.org/) | models and parameter search |
| [MLflow](https://mlflow.org/) | experiment tracking and model registry |
| [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://uvicorn.dev/), [Docker](https://www.docker.com/) | the forecast service |
| [Google Cloud Storage](https://cloud.google.com/storage), [Compute Engine](https://cloud.google.com/compute), [Cloud Load Balancing](https://cloud.google.com/load-balancing) | storage, virtual machines and the load-balancer test |
| [Locust](https://locust.io/), [k6](https://k6.io/), [pytest](https://docs.pytest.org/) | load tests and unit tests |
| [Matplotlib](https://matplotlib.org/) | figures |

### Further reading

Background reading on the choices made in this project, much of it from the module's reading lists.

**Forecasting and data**

- [WHO global air quality guidelines](https://www.who.int/publications/i/item/9789240034228): why PM2.5 matters for health
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/) (Hyndman and Athanasopoulos): the persistence baseline, time-ordered folds and bootstrap intervals
- [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) (scikit-learn): avoiding data leakage
- [Cloud Storage buckets](https://docs.cloud.google.com/storage/docs/buckets): the storage design
- [Why choose Parquet](https://motherduck.com/learn/why-choose-parquet-table-file-format/) (MotherDuck): the file format of the processed data

**Models and training**

- [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754): the selected model
- [Learning phrase representations using RNN encoder-decoder](https://arxiv.org/abs/1406.1078): the paper that introduced the GRU
- [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902): the TPE searches
- [Deep Learning Tuning Playbook](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook) (Google): parameter search
- [What is overfitting?](https://aws.amazon.com/what-is/overfitting/) (AWS): the diagnosis of the starting models
- [PyTorch profiler](https://docs.pytorch.org/docs/2.15/profiler.html): profiling the GRU
- [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993): the model card

**Serving and performance**

- [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml/) (Google): training-serving skew and the parity tests
- [Machine Learning in Production, ch. 10: Deploying a Model](https://mlip-cmu.github.io/book/10-deploying-a-model.html): the forecast service
- [Server workers](https://fastapi.tiangolo.com/deployment/server-workers/) (FastAPI): scaling by worker processes
- [Course example: a model served on Hugging Face](https://huggingface.co/spaces/Grosy/dh-infra-titanic-demo): a lab example of serving a model
- [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/) (Google SRE): the p95 latency target
- [Load test types](https://grafana.com/docs/k6/latest/testing-guides/test-types/) (Grafana k6): the design of the load tests
- [Little's law on its 50th anniversary](https://projectproduction.org/journal/reprint-littles-law-as-viewed-on-its-50th-anniversary/): the check applied to the load-test results

**Cloud and infrastructure**

- [Model inference on GKE](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/machine-learning/inference): the Kubernetes option that was not built
- [Containers on Compute Engine](https://docs.cloud.google.com/compute/docs/containers/deploying-containers): running the service with Docker on a virtual machine
- [Health checks](https://cloud.google.com/load-balancing/docs/health-check-concepts) (Google Cloud): how the balancer detects a failed machine
- [Connection draining](https://cloud.google.com/load-balancing/docs/enabling-connection-draining) (Google Cloud): the untested step for model swaps

**Lifecycle and operations**

- [MLOps: continuous delivery and automation pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) (Google Cloud): the retraining pipeline and its level of automation
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry): champion and previous versions
- [Data distribution shifts and monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html) (Chip Huyen): the monitoring that a next iteration needs
- [Hidden technical debt in machine learning systems](https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf): why the model is a small part of the system
- [The ML Test Score](https://research.google/pubs/pub46555/): testing and production readiness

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

Thanks to the three data providers and to the module's lecturers for their feedback on the milestones.
