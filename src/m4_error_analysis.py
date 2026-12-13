"""
Error analysis of v4 on the 2025 test split and the held-out cities, the same rows and tables as Milestone 3's final analysis of v3.

USAGE:  python src/m4_error_analysis.py [--no-tracking]
INPUT:  the Milestone 3 feature file, the two committed bundles (bundles/xgboost_v3 and v4) and reports/m3/error_analysis/xgboost_v3_final/
OUTPUT: reports/m4/error_analysis/xgboost_v4_final/   the CSV tables and error_analysis.png of src/error_analysis.py, and (unless
        --no-tracking) one MLflow run in experiment `m4_error_analysis` of the M4 store (mlruns/m4), with the same files as artefacts

2024 cannot be used for v4 as it was for v3: it is part of v4's training data. Like Milestone 3's --final analysis, this is run after the
promotion decision and is for REPORTING ONLY: nothing seen here may change the model or the decision.

The tables are made by the functions of src/error_analysis.py (unchanged). The concentration band edges are Milestone 3's (from its
training targets), so the two models can be compared band by band. Before anything is written for v4, v3 is run through this script and
every table is compared with the one Milestone 3 saved; a difference above 0.00001 stops the run.

Requires: pip install pandas pyarrow numpy matplotlib mlflow xgboost
"""
import argparse
import io
import sys

import mlflow
import pandas as pd

import m4_data
from config import REPORTS_DIR, REPO_ROOT, git_commit
from error_analysis import build_frame, draw_figure, losing_slices, make_bands, slice_table, worst_cases
from m3_data import CORK_UCC, build_features

sys.path.insert(0, str(REPO_ROOT))   # the service package (serving/) lives in the repo root
from serving.bundle import load_bundle   # noqa: E402

M3_TABLES = REPORTS_DIR / "m3" / "error_analysis" / "xgboost_v3_final"
OUT = REPORTS_DIR / "m4" / "error_analysis" / "xgboost_v4_final"
STORE = REPO_ROOT / "mlruns" / "m4"
EXPERIMENT = "m4_error_analysis"
TOLERANCE = 0.00001                                      # the same tolerance as the service parity checks
TRAINED_ON = {"v3": ("train",), "v4": ("train", "dev")}  # which Milestone 3 splits each model was fitted on


def analyse(version: str, rows: pd.DataFrame, edges: list, names: list) -> tuple:
    """Every table of the Milestone 3 final analysis for one model, plus the analysed rows and the worst-1% cutoff."""
    record, booster = load_bundle(REPO_ROOT / "bundles" / f"xgboost_{version}")
    forecast = booster.inplace_predict(build_features(rows, m4_data.FEATURE_SET))
    df = build_frame(rows, forecast, edges, names)
    df["in_sample"] = df["split"].isin(TRAINED_ON[version])
    focus = df[df["split"].isin(["test", "held_out_test"])].copy()
    tables = {"overall": pd.concat([slice_table(focus.assign(all_rows="all rows"), "all_rows").rename(columns={"all_rows": "group"}),
                                    slice_table(focus[focus["station_id"] != CORK_UCC].assign(all_rows="without Cork UCC"),
                                                "all_rows").rename(columns={"all_rows": "group"})]),
              "by_station": slice_table(focus, ["station_id", "city", "country"]), "by_city": slice_table(focus, "city"),
              "by_country": slice_table(focus, "country"), "by_month": slice_table(focus, "month"),
              "by_local_hour": slice_table(focus, "local_hour"), "by_weekday": slice_table(focus, "day_of_week"),
              "by_band": slice_table(focus, "band"), "by_year": slice_table(df, ["year", "in_sample"]),
              "by_group": slice_table(focus, "split")}
    worst, compare, stations, cutoff = worst_cases(focus)
    cork = focus.groupby("station_id").agg(n=("target_pm25", "size"), negative_target_share=("target_pm25", lambda s: float((s < 0).mean())))
    percentiles = focus["error"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).rename("error").to_frame()
    # (file name) -> (table, keep the index), as src/error_analysis.py saves them
    files = {name: (table, False) for name, table in tables.items()}
    files.update({"worst_1pct_cases": (worst, False), "worst_1pct_vs_all_rows": (compare, True),
                  "worst_1pct_station_shares": (stations, True), "negative_target_share_by_station": (cork, True),
                  "residual_percentiles": (percentiles, True), "slices_where_model_loses_to_persistence": (losing_slices(tables), False)})
    return record, tables, files, focus, float(cutoff)


def check_v3(files: dict) -> None:
    """Stop unless every v3 table made here equals the one Milestone 3 saved (numbers within TOLERANCE)."""
    saved_names = {p.stem for p in M3_TABLES.glob("*.csv")}
    if saved_names != set(files):
        raise SystemExit(f"STOPPED: the tables differ: only in M3 {sorted(saved_names - set(files))}, only here {sorted(set(files) - saved_names)}.")
    for name, (table, index) in files.items():
        ours = pd.read_csv(io.StringIO(table.to_csv(index=index)))   # through CSV, so both sides are read the same way
        theirs = pd.read_csv(M3_TABLES / f"{name}.csv")
        try:
            pd.testing.assert_frame_equal(ours, theirs, check_dtype=False, check_exact=False, rtol=0, atol=TOLERANCE)
        except AssertionError as problem:
            raise SystemExit(f"STOPPED: v3 table {name} does not match Milestone 3's: {problem}")
    print(f"Check passed: all {len(files)} v3 tables equal Milestone 3's (tolerance {TOLERANCE}).")


def main():
    """Check v3 against Milestone 3, then analyse v4, save its tables and figure, and record the run."""
    parser = argparse.ArgumentParser(description="Error analysis of v4 on the 2025 test split and the held-out cities.")
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()

    features = m4_data.read_m3_features()
    rows = features[features["split"].isin(["train", "dev", "test", "held_out_test"])].reset_index(drop=True)
    test, held = m4_data.comparison_rows_2025(features)
    for split, expected in (("test", test), ("held_out_test", held)):
        if (rows["split"] == split).sum() != len(expected):
            raise SystemExit(f"STOPPED: the {split} rows are not the rows of the 2025 comparison.")
    edges, names = make_bands(rows.loc[rows["split"] == "train", "target_pm25"])

    check_v3(analyse("v3", rows, edges, names)[2])
    record, tables, files, focus, cutoff = analyse("v4", rows, edges, names)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, (table, index) in files.items():
        table.to_csv(OUT / f"{name}.csv", index=index)
    draw_figure(focus, tables, OUT / "error_analysis.png", f"xgboost/v4 on final: {len(focus):,} rows")
    print(f"v4: {len(focus):,} rows; tables and figure saved in {OUT}")
    for name in ("overall", "by_group", "by_band"):
        print(tables[name].round(3).to_string(index=False))
    if args.no_tracking:
        return

    mlflow.set_tracking_uri(f"sqlite:///{(STORE / 'mlflow.db').resolve().as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(STORE / "artifacts" / EXPERIMENT).resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    overall = tables["overall"].iloc[0]
    with mlflow.start_run(run_name="error_analysis_xgboost_v4_final"):
        mlflow.set_tags({"model_dir": "xgboost/v4", "focus": "final", "kind": "error_analysis",
                         "bundle_sha256": record["bundle_sha256"], "git_commit": git_commit()})
        mlflow.log_metrics({"n": float(overall["n"]), "mae": float(overall["mae"]), "rmse": float(overall["rmse"]),
                            "bias": float(overall["bias"]), "persistence_mae": float(overall["persistence_mae"]),
                            "skill": float(overall["skill"]), "worst_1pct_cutoff": cutoff,
                            "slices_losing_to_persistence": float(len(files["slices_where_model_loses_to_persistence"][0]))})
        mlflow.log_artifacts(str(OUT))
    print(f"Logged the run in experiment {EXPERIMENT}.")


if __name__ == "__main__":
    main()
