"""
The forecast service (FastAPI): 3-hour mean PM2.5 for the block that starts 6 hours after the origin block starts.

START:  uvicorn serving.app:create_app --factory   (environment: BUNDLE_DIR, XGB_NTHREAD; defaults /bundle and 1)
        The bundle is checked and loaded once, at start-up; any mismatch stops the service before it serves anything.

Time definitions (also stated in every response):
  origin block      the 3-hour UTC block that has just finished; the last of the eight blocks in the request
  issuance time     the end of the origin block (the earliest moment the forecast can be made)
  target block      starts 3 hours after the issuance time (6 hours after the origin block starts) and lasts 3 hours

Endpoints: GET /health, GET /model, POST /predict (one station), POST /predict/batch (1-100 requests; a station may repeat).
Every response carries X-Model-Version and X-Process-Time-ms. Requests that break a rule get status 422 and a message.
"""
import csv
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from serving.bundle import load_bundle
from serving.features import BLOCK_HOURS, FEATURE_NAMES, HORIZON_BLOCKS, N_BLOCKS, build_features

STATION_FILE = Path(__file__).resolve().parent.parent / "metadata" / "station_reference.csv"
MAX_BATCH = 100
BLOCK = timedelta(hours=BLOCK_HOURS)


class Block(BaseModel):
    """One 3-hour block: its start (UTC) and the mean PM2.5 over it (ug/m3; negative readings are allowed)."""
    model_config = ConfigDict(extra="forbid")
    block_start_utc: AwareDatetime
    pm25_mean: float = Field(allow_inf_nan=False)


class ForecastRequest(BaseModel):
    """A station and its last eight consecutive blocks, oldest first, the last one being the origin block."""
    model_config = ConfigDict(extra="forbid")
    station_id: str
    blocks: list[Block] = Field(min_length=N_BLOCKS, max_length=N_BLOCKS)

    @model_validator(mode="after")
    def check_blocks(self):
        """Blocks must start on 3-hour UTC boundaries and follow each other with no gap, repeat or reordering."""
        starts = [b.block_start_utc.astimezone(timezone.utc) for b in self.blocks]
        for s in starts:
            if s.minute or s.second or s.microsecond or s.hour % BLOCK_HOURS:
                raise ValueError(f"block_start_utc {s.isoformat()} is not on a 3-hour UTC boundary (00, 03, ..., 21 UTC)")
        for earlier, later in zip(starts, starts[1:]):
            if later == earlier:
                raise ValueError(f"duplicate block_start_utc {later.isoformat()}")
            if later < earlier:
                raise ValueError("blocks must be in ascending time order, oldest first")
            if later - earlier != BLOCK:
                raise ValueError(f"gap between {earlier.isoformat()} and {later.isoformat()}: blocks must be consecutive")
        return self


class BatchRequest(BaseModel):
    """1 to 100 forecast requests (a station may appear more than once, e.g. for different origin blocks)."""
    model_config = ConfigDict(extra="forbid")
    requests: list[ForecastRequest] = Field(min_length=1, max_length=MAX_BATCH)


class Forecast(BaseModel):
    """One forecast and the times it refers to."""
    station_id: str
    forecast_pm25: float
    unit: str
    origin_block_start_utc: datetime
    issuance_time_utc: datetime
    target_block_start_utc: datetime
    target_block_end_utc: datetime
    model_version: str


class BatchResponse(BaseModel):
    """The forecasts of a batch, in request order."""
    model_version: str
    predictions: list[Forecast]


class HeaderMiddleware:
    """Adds X-Model-Version and X-Process-Time-ms to every HTTP response (plain ASGI: no per-request task or buffering)."""

    def __init__(self, app, model_version: str):
        self.app = app
        self.version = model_version.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                elapsed = f"{(time.perf_counter() - start) * 1000:.3f}".encode()
                message["headers"] = list(message.get("headers", [])) + [(b"x-model-version", self.version),
                                                                         (b"x-process-time-ms", elapsed)]
            await send(message)

        await self.app(scope, receive, send_with_headers)


def read_stations(path: Path = STATION_FILE) -> dict:
    """station_id -> IANA time zone, from the project's station table."""
    with open(path, newline="", encoding="utf-8") as f:
        return {row["station_id"]: row["timezone"] for row in csv.DictReader(f)}


def create_app(bundle_dir: Path = None, nthread: int = None) -> FastAPI:
    """Build the app: verify and load the bundle (stops with SystemExit on any problem), then register the endpoints."""
    bundle_dir = Path(bundle_dir or os.environ.get("BUNDLE_DIR", "/bundle"))
    nthread = nthread or int(os.environ.get("XGB_NTHREAD", "1"))
    record, booster = load_bundle(bundle_dir, nthread)
    stations = read_stations()
    version = record["model_version"]
    app = FastAPI(title="PM2.5 six-hour forecast", version=version)
    app.add_middleware(HeaderMiddleware, model_version=version)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        """Status 422 with the location and message of each problem. The default handler echoes the rejected input, which breaks
        when that input is NaN or infinity (not valid JSON), so the input is left out."""
        problems = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": problems})

    def forecast(items: list) -> list:
        """Validate the stations, build the features of all requests together and predict once."""
        unknown = sorted({r.station_id for r in items} - set(stations))
        if unknown:
            raise HTTPException(422, detail=f"unknown station_id: {unknown}")
        values = [[b.pm25_mean for b in r.blocks] for r in items]
        origins = [r.blocks[-1].block_start_utc.astimezone(timezone.utc) for r in items]
        X = build_features(values, origins, [stations[r.station_id] for r in items])
        predicted = booster.inplace_predict(X)
        out = []
        for r, origin, p in zip(items, origins, predicted):
            issued = origin + BLOCK                                   # the origin block has just ended
            target_start = origin + HORIZON_BLOCKS * BLOCK            # 6 h after the origin block started
            out.append({"station_id": r.station_id, "forecast_pm25": float(p), "unit": "ug/m3",
                        "origin_block_start_utc": origin, "issuance_time_utc": issued,
                        "target_block_start_utc": target_start, "target_block_end_utc": target_start + BLOCK,
                        "model_version": version})
        return out

    @app.get("/health")
    async def health():
        """The service is up and the bundle was verified at start-up."""
        return {"status": "ok", "model_version": version}

    @app.get("/model")
    async def model():
        """Which model is serving, and the record that identifies it."""
        return {"model_version": version, "bundle_sha256": record["bundle_sha256"], "files": record["files"],
                "feature_names": FEATURE_NAMES, "boosted_rounds": record["boosted_rounds"],
                "trained_on": record["trained_on"], "mlflow_run_id": record["mlflow_run_id"],
                "training_git_commit": record["training_git_commit"], "features_file_sha256": record["features_file_sha256"],
                "dataset_run_id": record["dataset_run_id"], "training_rows": record.get("training_rows"),
                "training_rows_sha256": record.get("training_rows_sha256"), "xgboost_version": record["xgboost_version"],
                "horizon": "origin block = last of the 8 blocks; issuance time = end of the origin block; "
                           "target block = the 3 hours starting 3 hours after the issuance time"}

    @app.post("/predict", response_model=Forecast)
    async def predict(request: ForecastRequest):
        """Forecast one station."""
        return forecast([request])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    async def predict_batch(batch: BatchRequest):
        """Forecast up to 100 requests in one call."""
        return {"model_version": version, "predictions": forecast(batch.requests)}

    return app
