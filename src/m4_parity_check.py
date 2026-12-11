"""
Parity of the service with the offline pipeline on real rows: do both calculations give the same features and forecasts?

USAGE:  python src/m4_parity_check.py [bundle folder]      (default bundles/xgboost_v3; rows: the 2024 development rows)
INPUT:  processed_data/ (via m3_data.load_rows, which refuses the 2025 and 2026 sets), the bundle
OUTPUT: reports/m4/service_parity_dev2024.json

For each row, the eight blocks (t-7 ... t) are sent through the service's own code (serving/, NumPy only) and compared with the
pipeline's pandas features and with the model's predictions on those features. Features: largest absolute difference per feature.
Forecasts: the service's HTTP answers (batches of 100, through the real app) against the booster on the pipeline's features.
Fails (exit code 1) if any forecast differs by more than TOLERANCE (ug/m3), fixed before the run. Rows from 2025 or 2026 are not read here;
their parity runs belong to the promotion check and to the 2025 comparison after the decision.

Requires: pip install pandas pyarrow numpy xgboost fastapi httpx
"""
import json
import sys
from datetime import timedelta

import numpy as np
import xgboost as xgb
from fastapi.testclient import TestClient

from config import REPO_ROOT, git_commit

sys.path.insert(0, str(REPO_ROOT))   # the service package lives in the repo root, not in src/
from serving.app import create_app, read_stations   # noqa: E402
from serving.features import FEATURE_NAMES, build_features   # noqa: E402
from m3_data import build_features as pipeline_inputs, load_rows   # noqa: E402

TOLERANCE = 0.00001   # ug/m3
BATCH = 100
WINDOW = [f"pm25_lag_{k}" for k in range(7, 0, -1)] + ["pm25_current"]   # the 8 blocks t-7 ... t, oldest first


def window_values(rows) -> np.ndarray:
    """The n x 8 block means of the rows, oldest first (the service's request)."""
    return rows[WINDOW].to_numpy(dtype=float)


def offline_forecasts(booster, rows) -> np.ndarray:
    """The model's forecasts on the PIPELINE's features (pandas) for rows that have the t-7 ... t window columns."""
    return booster.inplace_predict(pipeline_inputs(rows, "A")[FEATURE_NAMES].to_numpy(dtype=float))


def service_forecasts(client, rows) -> np.ndarray:
    """The forecasts the service returns for the same rows: eight blocks per row, sent in batches of 100 through the app."""
    window = window_values(rows)
    origins = [t.to_pydatetime() for t in rows["block_start_utc"]]
    served = np.empty(len(rows))
    stations = rows["station_id"].to_numpy()
    for start in range(0, len(rows), BATCH):
        items = []
        for i in range(start, min(start + BATCH, len(rows))):
            items.append({"station_id": stations[i],
                          "blocks": [{"block_start_utc": (origins[i] + (j - 7) * timedelta(hours=3)).isoformat(),
                                      "pm25_mean": float(window[i, j])} for j in range(8)]})
        r = client.post("/predict/batch", json={"requests": items})
        if r.status_code != 200:
            raise SystemExit(f"The service answered {r.status_code}: {r.text[:300]}")
        served[start:start + len(items)] = [p["forecast_pm25"] for p in r.json()["predictions"]]
    return served


def main():
    """Compare features and forecasts on the 2024 development rows and write the record."""
    bundle = REPO_ROOT / (sys.argv[1] if len(sys.argv) > 1 else "bundles/xgboost_v3")
    rows = load_rows(("dev",))                                   # 31,192 rows with the t-7 ... t window columns
    stations = read_stations()
    window = window_values(rows)
    origins = [t.to_pydatetime() for t in rows["block_start_utc"]]
    zones = [stations[s] for s in rows["station_id"]]

    ours = build_features(window, origins, zones)
    theirs = pipeline_inputs(rows, "A")[FEATURE_NAMES].to_numpy(dtype=float)
    feature_diff = {name: float(np.abs(ours[:, i] - theirs[:, i]).max()) for i, name in enumerate(FEATURE_NAMES)}

    booster = xgb.Booster()
    booster.load_model(str(bundle / "model.json"))
    offline = offline_forecasts(booster, rows)
    served = service_forecasts(TestClient(create_app(bundle)), rows)
    diff = np.abs(served - offline)
    passed = bool(diff.max() <= TOLERANCE)
    record = {"passed": passed, "rows": len(rows), "set": "2024 development rows", "tolerance": TOLERANCE,
              "max_abs_forecast_difference": float(diff.max()), "rows_over_tolerance": int((diff > TOLERANCE).sum()),
              "max_abs_feature_difference": feature_diff, "bundle": bundle.name, "git_commit": git_commit()}
    out = REPO_ROOT / "reports" / "m4" / "service_parity_dev2024.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    print("PARITY " + ("PASSED" if passed else "FAILED") + f". Saved {out}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
