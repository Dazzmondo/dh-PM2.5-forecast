"""The forecast service: features and predictions against the pipeline, the 422 rules, headers, and the bundle check.

Input values are made up (seeded random numbers); the model is the committed v3 bundle.
"""
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

import feature_extraction as fe
from fit_scalers import cyclical_features
from serving.app import create_app, read_stations
from serving.features import FEATURE_NAMES, build_features

BUNDLE = Path(__file__).resolve().parents[1] / "bundles" / "xgboost_v3"
STATIONS = read_stations()
BLOCK = timedelta(hours=3)


def utc(text: str) -> datetime:
    """A UTC datetime from 'YYYY-MM-DD HH:MM'."""
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def payload(station="IE0028A", origin="2026-06-15 12:00", values=None):
    """A valid request: eight consecutive blocks ending at the origin block."""
    values = values if values is not None else [8.0, 9.5, 7.2, 6.1, 5.5, 6.0, 7.5, 9.0]
    first = utc(origin) - 7 * BLOCK
    return {"station_id": station, "blocks": [{"block_start_utc": (first + i * BLOCK).isoformat().replace("+00:00", "Z"),
                                               "pm25_mean": v} for i, v in enumerate(values)]}


@pytest.fixture(scope="module")
def client():
    """The service app on the v3 bundle."""
    return TestClient(create_app(BUNDLE))


def pipeline_rows(station: str, start: str, n_blocks: int, seed: int) -> pd.DataFrame:
    """Made-up block means for one station, passed through the PIPELINE's own feature functions (pandas)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_blocks, freq="3h", tz="UTC")
    df = pd.DataFrame({"station_id": station, "block_start_utc": idx, "pm25_3h_mean": rng.gamma(3, 3, n_blocks) - 1.0,
                       "timezone": STATIONS[station]})
    df = fe.add_temporal_features(df)
    df = fe.add_lag_rolling_and_target(df).reset_index(drop=True)
    df = df.dropna(subset=["pm25_lag_3", "pm25_rolling_mean", "pm25_rolling_std"]).reset_index(drop=True)
    return pd.concat([df, cyclical_features(df)], axis=1)


# clock-change weeks: Ireland and Spain/Denmark/Greece change on the same dates in 2026; the 2018 and 2024 dates differ
DST_CASES = [("IE0028A", "2026-03-27", 50, 1), ("IE0028A", "2026-10-23", 50, 2), ("GR0003A", "2026-03-27", 50, 3),
             ("GR0003A", "2026-10-23", 50, 4), ("ES0118A", "2026-03-28", 50, 5), ("DK0034A", "2026-10-24", 50, 6),
             ("GB0567A", "2024-03-30", 50, 7), ("GR0039A", "2024-10-26", 50, 8)]


@pytest.mark.parametrize("station,start,n,seed", DST_CASES)
def test_features_equal_the_pipeline_features_across_clock_changes(station, start, n, seed):
    rows = pipeline_rows(station, start, n, seed)
    assert len(rows) >= 30
    full = pd.date_range(start, periods=n, freq="3h", tz="UTC")
    rng = np.random.default_rng(seed)
    values = (rng.gamma(3, 3, n) - 1.0)   # the same numbers the pipeline rows were built from
    for _, row in rows.iterrows():
        pos = int(np.where(full == row["block_start_utc"])[0][0])
        window = values[pos - 7:pos + 1]
        got = build_features([window], [row["block_start_utc"].to_pydatetime()], [STATIONS[station]])[0]
        want = row[FEATURE_NAMES].to_numpy(dtype=float)
        # pandas' rolling std is an online calculation (about 1e-6 off for near-identical values); everything else agrees to rounding
        assert np.allclose(got[:5], want[:5], atol=1e-9, rtol=0)
        assert abs(got[5] - want[5]) < 1e-5
        assert np.allclose(got[6:], want[6:], atol=1e-12, rtol=0)


def test_predictions_equal_the_model_on_the_pipelines_features(client):
    booster = xgb.Booster()
    booster.load_model(str(BUNDLE / "model.json"))
    rows = pipeline_rows("IE0028A", "2026-03-20", 120, 11)
    full = pd.date_range("2026-03-20", periods=120, freq="3h", tz="UTC")
    values = np.random.default_rng(11).gamma(3, 3, 120) - 1.0
    expected = booster.inplace_predict(rows[FEATURE_NAMES].to_numpy(dtype=float))
    for i in (0, 10, 20, 40, len(rows) - 1):
        pos = int(np.where(full == rows.loc[i, "block_start_utc"])[0][0])
        body = payload("IE0028A", rows.loc[i, "block_start_utc"].strftime("%Y-%m-%d %H:%M"), list(values[pos - 7:pos + 1]))
        got = client.post("/predict", json=body).json()["forecast_pm25"]
        assert abs(got - float(expected[i])) < 0.00001


def test_forecast_times_follow_the_horizon_definition(client):
    r = client.post("/predict", json=payload(origin="2026-06-15 12:00")).json()
    assert r["origin_block_start_utc"].startswith("2026-06-15T12:00:00")
    assert r["issuance_time_utc"].startswith("2026-06-15T15:00:00")        # the origin block ends
    assert r["target_block_start_utc"].startswith("2026-06-15T18:00:00")   # 3 h after issuance = 6 h after the origin start
    assert r["target_block_end_utc"].startswith("2026-06-15T21:00:00")
    assert r["model_version"] == "xgboost-v3" and r["unit"] == "ug/m3"


def test_headers_health_and_model(client):
    r = client.post("/predict", json=payload())
    assert r.headers["x-model-version"] == "xgboost-v3" and float(r.headers["x-process-time-ms"]) >= 0
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/model").json()
    assert info["bundle_sha256"] == "748e6c5fd9c070d87404b842e4cb9e143d8dcdbc297956cc656baa222525b3e6"
    assert info["feature_names"] == FEATURE_NAMES and info["boosted_rounds"] == 3682
    assert client.get("/model").headers["x-model-version"] == "xgboost-v3"


def test_negative_values_are_accepted(client):
    assert client.post("/predict", json=payload(values=[-1.5, -0.5, 0.0, 1.0, -2.0, 3.0, 2.0, -0.1])).status_code == 200


def test_batch_keeps_request_order_and_allows_a_repeated_station(client):
    items = [payload("IE0028A", "2026-06-15 12:00"), payload("GR0003A", "2026-06-15 12:00"), payload("IE0028A", "2026-06-15 15:00")]
    r = client.post("/predict/batch", json={"requests": items}).json()
    assert [p["station_id"] for p in r["predictions"]] == ["IE0028A", "GR0003A", "IE0028A"]
    single = client.post("/predict", json=items[1]).json()["forecast_pm25"]
    assert abs(r["predictions"][1]["forecast_pm25"] - single) < 1e-9   # a batch answer equals the single answer


def test_batch_size_limits(client):
    assert client.post("/predict/batch", json={"requests": [payload()] * 100}).status_code == 200
    assert client.post("/predict/batch", json={"requests": [payload()] * 101}).status_code == 422
    assert client.post("/predict/batch", json={"requests": []}).status_code == 422


def bad(change):
    """A valid payload altered by `change`."""
    body = payload()
    change(body)
    return body


REJECTED = {
    "gap": bad(lambda b: b["blocks"].__setitem__(3, {**b["blocks"][3], "block_start_utc": "2026-06-15T01:00:00Z"})),
    "missing block": bad(lambda b: b["blocks"].pop(0)),
    "nine blocks": bad(lambda b: b["blocks"].append(b["blocks"][-1])),
    "duplicate timestamp": bad(lambda b: b["blocks"].__setitem__(4, dict(b["blocks"][3]))),
    "out of order": bad(lambda b: b["blocks"].reverse()),
    "misaligned minute": bad(lambda b: [x.__setitem__("block_start_utc", x["block_start_utc"].replace(":00:00Z", ":30:00Z")) for x in b["blocks"]]),
    "misaligned hour": bad(lambda b: [x.__setitem__("block_start_utc", x["block_start_utc"].replace("T12:", "T13:").replace("T09:", "T10:")
                                                    .replace("T06:", "T07:").replace("T03:", "T04:").replace("T00:", "T01:")
                                                    .replace("T21:", "T22:").replace("T18:", "T19:").replace("T15:", "T16:")) for x in b["blocks"]]),
    "naive timestamp": bad(lambda b: [x.__setitem__("block_start_utc", x["block_start_utc"].rstrip("Z")) for x in b["blocks"]]),
    "unknown station": bad(lambda b: b.__setitem__("station_id", "XX0000A")),
    "null value": bad(lambda b: b["blocks"][2].__setitem__("pm25_mean", None)),
    "text value": bad(lambda b: b["blocks"][2].__setitem__("pm25_mean", "high")),
    "extra field": bad(lambda b: b.__setitem__("extra", 1)),
    "extra block field": bad(lambda b: b["blocks"][0].__setitem__("flag", "x")),
    "no station": bad(lambda b: b.pop("station_id")),
}


@pytest.mark.parametrize("name", list(REJECTED))
def test_invalid_requests_get_422(client, name):
    assert client.post("/predict", json=REJECTED[name]).status_code == 422


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_values_get_422(client, literal):
    text = '{"station_id": "IE0028A", "blocks": [' + ",".join(
        f'{{"block_start_utc": "2026-06-{day}Z", "pm25_mean": {literal if i == 5 else 5.0}}}'
        for i, day in enumerate(["14T15:00:00", "14T18:00:00", "14T21:00:00", "15T00:00:00", "15T03:00:00", "15T06:00:00",
                                 "15T09:00:00", "15T12:00:00"])) + "]}"
    r = client.post("/predict", content=text, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_one_bad_request_in_a_batch_rejects_the_batch(client):
    assert client.post("/predict/batch", json={"requests": [payload(), REJECTED["gap"]]}).status_code == 422


def test_the_service_refuses_to_start_on_a_changed_bundle(tmp_path):
    copy = tmp_path / "bundle"
    shutil.copytree(BUNDLE, copy)
    create_app(copy)   # an untouched copy starts
    (copy / "config.yaml").write_text("seed: 2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        create_app(copy)


def test_the_service_refuses_to_start_without_a_bundle(tmp_path):
    with pytest.raises(SystemExit):
        create_app(tmp_path)
