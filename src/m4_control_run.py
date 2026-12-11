"""
Control run for Milestone 4: retrain v3 through the M4 loader and check that it reproduces v3.

USAGE:  python src/m4_control_run.py
INPUT:  processed_data/features/pm25_features_with_splits.parquet, models/xgboost/v3/ (model.json and config.yaml)
OUTPUT: reports/m4/control_run.json (row counts, fingerprints, the largest prediction difference)

What it does: select the 2018-2023 training rows with m4_data.training_rows (periods from timestamps, not the saved `split`
column), check they are exactly M3's train rows, fit XGBoost with v3's settings and its 3,682 rounds, predict the 2024
development rows and compare with the saved v3 model. The run stops (exit code 1) if any prediction differs by more than
TOLERANCE (ug/m3). It never reads 2025 or held-out rows. Also prints how many training rows the retraining set will have.

Requires: pip install pandas pyarrow numpy xgboost pyyaml scikit-learn mlflow
"""
import json
import time

import numpy as np
import xgboost as xgb
import yaml

from config import REPO_ROOT, git_commit
from m3_data import build_features
from m4_data import FEATURE_SET, dev_rows_2024, read_m3_features, same_rows_as_m3, training_rows
from train import build_estimator

TOLERANCE = 0.00001   # ug/m3, fixed before the run
MODEL_DIR = REPO_ROOT / "models" / "xgboost" / "v3"
REPORT_PATH = REPO_ROOT / "reports" / "m4" / "control_run.json"


def main():
    """Run the control and write its record."""
    df = read_m3_features()
    train = training_rows(df, last_target_year=2023)
    dev = dev_rows_2024(df)
    # the M4 selection must be M3's train and dev rows, key for key and in the same order (order can affect a fit)
    check_train = same_rows_as_m3(train, df[df["split"] == "train"].reset_index(drop=True), "train")
    check_dev = same_rows_as_m3(dev, df[df["split"] == "dev"].reset_index(drop=True), "dev")
    retrain_rows = len(training_rows(df, last_target_year=2024))
    print(f"Training rows 2018-2023: {len(train)} (identical to M3's train split). "
          f"Retraining set 2018-2024: {retrain_rows} (+{retrain_rows - len(train)}).")

    saved = xgb.Booster()
    saved.load_model(str(MODEL_DIR / "model.json"))
    rounds = saved.num_boosted_rounds()
    cfg = yaml.safe_load((MODEL_DIR / "config.yaml").read_text(encoding="utf-8"))
    model = build_estimator(cfg, n_estimators=rounds)
    X, V = build_features(train, FEATURE_SET), build_features(dev, FEATURE_SET)
    if list(X.columns) != saved.feature_names:
        raise SystemExit(f"Feature names differ from the saved model: {list(X.columns)} vs {saved.feature_names}")
    start = time.perf_counter()
    model.fit(X, train["target_pm25"])
    seconds = time.perf_counter() - start

    new = model.predict(V).astype(float)
    old = saved.inplace_predict(V[saved.feature_names].to_numpy()).astype(float)
    diff = float(np.abs(new - old).max())
    mae = float(np.abs(new - dev["target_pm25"].to_numpy()).mean())
    passed = diff <= TOLERANCE
    record = {"passed": passed, "tolerance": TOLERANCE, "max_abs_prediction_difference": diff, "rounds": rounds,
              "fit_seconds": round(seconds), "dev_mae_refit": mae, "train": check_train, "dev": check_dev,
              "retraining_rows_2018_2024": retrain_rows, "git_commit": git_commit(),
              "xgboost": xgb.__version__, "seed": cfg["seed"]}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Refit {rounds} rounds in {seconds:.0f} s. 2024 predictions: max difference {diff:.2e} over {len(dev)} rows "
          f"(tolerance {TOLERANCE}); dev MAE {mae:.4f}.")
    print("CONTROL " + ("PASSED" if passed else "FAILED") + f". Saved {REPORT_PATH}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
