"""
The Milestone 4 retraining pipeline, in two commands.

USAGE:  python src/m4_pipeline.py evaluate                                    command 1
        python src/m4_pipeline.py decide promote|keep --reason "<why>"        command 2
        python src/m4_pipeline.py compare                                     repeat the 2025 comparison if it was interrupted
        (options: --store, --bundle-out, --reports, --image, --champion, --rehearsal; the defaults are the real run)

COMMAND 1 (evaluate) does, in order, and then STOPS with a recommendation:
  1 ingest     process the pinned 2026 snapshot (m4_prepare_2026.py: manifest check, parsing, the 2026 feature rows)
  2 validate   row counts per station, coverage, the high-value audit (written by step 1) and the checks below
  3 version    fingerprints (row count and SHA-256 of the row keys) of the training set, the 2025 set and the 2026 set
  4 trigger    m4_gate.trigger_check: is there at least a year of new labelled data after the champion's cutoff?
  5 retrain    XGBoost with the champion's settings and its 3,682 rounds on the 2018-2024 rows -> bundles/xgboost_v4
  6 register   MLflow registry: the champion (v3, alias `champion`) and the candidate (alias `challenger`)
  7 check      the promotion check on the 2026 rows (m4_gate.py): non-inferiority interval, persistence, bundle hashes, finite
               forecasts, service == offline within 0.00001, and p95 under 100 ms in a local container
Neither the 2025 test rows nor any held-out station is scored by command 1: 2026 (never trained on) is the only evaluation set.

COMMAND 2 (decide) records the person's decision, the reason and the date; moves the registry aliases; and ONLY THEN runs the 2025
comparison (v3, v4 and persistence on the unchanged 2025 test rows, by station and by month; the held-out stations separately; the
service-vs-offline parity on 2025). It writes the promotion log and the registry export.

OUTPUT: reports/m4/ (retraining_run.json, promotion_check.json, promotion_check_by_station.csv, decision.json, promotion_log.csv,
        registry_export.csv, comparison_2025/), bundles/xgboost_v4/, the MLflow store mlruns/m4/ (git-ignored; backed up separately)

Requires: pip install pandas pyarrow numpy xgboost scikit-learn mlflow pyyaml fastapi httpx; Docker with the serving image for the latency check.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
import xgboost as xgb   # noqa: E402
import yaml   # noqa: E402
from fastapi.testclient import TestClient   # noqa: E402
from mlflow import MlflowClient   # noqa: E402

import m4_data   # noqa: E402
import m4_gate as gate   # noqa: E402
import m4_prepare_2026   # noqa: E402
from config import REPO_ROOT, git_commit   # noqa: E402
from create_splits import HELD_OUT_STATIONS   # noqa: E402
from m3_data import BLOCKS_PATH, FEATURES_PATH, add_window_columns, build_features, rows_hash   # noqa: E402
from m4_parity_check import TOLERANCE, offline_forecasts, service_forecasts   # noqa: E402
from train import build_estimator   # noqa: E402

sys.path.insert(0, str(REPO_ROOT))   # the service package lives in the repo root
from serving.app import create_app   # noqa: E402
from serving.bundle import load_bundle, make_bundle, read_record   # noqa: E402

EXPERIMENT = "m4_retraining"
REGISTERED_MODEL = "pm25-forecast"
CHAMPION_CUTOFF = pd.Timestamp("2024-01-01", tz="UTC")     # v3 was trained on targets before this instant
TRIGGER_START, TRIGGER_END = CHAMPION_CUTOFF, pd.Timestamp("2025-01-01", tz="UTC")
LAST_TRAINING_YEAR = 2024
LATENCY_LIMIT_MS = 100
M3_TEST_MAE_V3 = 3.038     # the Milestone 3 result on the 2025 test rows, quoted for consistency only
TRAINED_ON = "2018-2024 (Irish stations from 2022), 12 development stations"
CANDIDATE_DIR = m4_data.M4_DIR / "candidate_v4"
LOADTEST_DIR = REPO_ROOT / "loadtest"


class Setup:
    """Paths and names for one run (the defaults are the real run; tests and dry runs point them elsewhere)."""

    def __init__(self, args):
        self.store = Path(args.store)
        self.bundle_out = Path(args.bundle_out)
        self.reports = Path(args.reports)
        self.champion_dir = Path(args.champion)
        self.image = args.image


# ---------------------------------------------------------------- small helpers

def now_utc() -> str:
    """The current time, UTC, to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, record: dict) -> None:
    """Write a JSON file (creating its folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")


def fingerprint(rows: pd.DataFrame) -> dict:
    """Row count, stations and SHA-256 of the (station, block) keys of a set of rows."""
    return {"rows": len(rows), "stations": int(rows["station_id"].nunique()), "rows_sha256": rows_hash(rows)}


def open_store(store: Path) -> MlflowClient:
    """Point MLflow's tracking and registry at the M4 SQLite store and select the experiment."""
    store.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(store / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(store / "artifacts" / EXPERIMENT).resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient(uri, uri)


def register_version(client: MlflowClient, run_id: str, artifact_uri: str, tags: dict) -> str:
    """Register the bundle logged under `bundle/` of a run as a new version of the registered model; return the version."""
    try:
        client.create_registered_model(REGISTERED_MODEL)
    except mlflow.exceptions.MlflowException:
        pass   # already exists
    return client.create_model_version(REGISTERED_MODEL, f"{artifact_uri}/bundle", run_id, tags=tags).version


def alias_versions(client: MlflowClient) -> dict:
    """alias -> version of the registered model (empty if it does not exist yet)."""
    try:
        return dict(client.get_registered_model(REGISTERED_MODEL).aliases)
    except mlflow.exceptions.MlflowException:
        return {}


def export_registry(client: MlflowClient, path: Path) -> None:
    """The registry as a CSV: one row per version with its aliases, bundle hash, run and decision tags (no local paths)."""
    aliases = alias_versions(client)
    rows = []
    for v in sorted(client.search_model_versions(f"name='{REGISTERED_MODEL}'"), key=lambda v: int(v.version)):
        rows.append({"version": v.version, "aliases": " ".join(a for a, n in aliases.items() if n == v.version),
                     "model_version_label": v.tags.get("model_version_label", ""), "bundle_sha256": v.tags.get("bundle_sha256", ""),
                     "run_id": v.run_id, "created_utc": datetime.fromtimestamp(v.creation_timestamp / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "decision": v.tags.get("decision", ""), "decision_date_utc": v.tags.get("decision_date_utc", "")})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def docker(*args, check=True) -> subprocess.CompletedProcess:
    """Run a docker command and return the result (output captured)."""
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def container_latency(bundle_dir: Path, image: str) -> dict:
    """Start the service image on a private Docker network with the bundle mounted, and run the single-request baseline from a
    second container (the same image), as the load test will. Returns the baseline record, a record with an `error` (the service
    did not start or answer) or a record with `unavailable` (no Docker: the check could not be made)."""
    tag = uuid.uuid4().hex[:8]
    network, name = f"pm25-check-net-{tag}", f"pm25-check-{tag}"
    try:
        docker("network", "create", network)   # fails if Docker is missing or not running: the check is then "not measured"
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        return {"unavailable": f"Docker could not be used: {type(e).__name__}"}
    try:
        docker("run", "-d", "--name", name, "--network", network, "-v", f"{bundle_dir.resolve().as_posix()}:/bundle:ro", image)
        for _ in range(40):   # wait until the service answers /health
            probe = docker("exec", name, "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')", check=False)
            if probe.returncode == 0:
                break
            time.sleep(1)
        else:
            return {"error": "the service did not start: " + docker("logs", name, check=False).stdout[-300:]}
        out = docker("run", "--rm", "--network", network, "-v", f"{LOADTEST_DIR.resolve().as_posix()}:/loadtest:ro", image,
                     "python", "/loadtest/single_request_baseline.py", f"http://{name}:8000", "--json")
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {getattr(e, 'stderr', e)}"}
    finally:
        docker("rm", "-f", name, check=False)
        docker("network", "rm", network, check=False)


# ---------------------------------------------------------------- command 1

def retrain(train: pd.DataFrame, champion_dir: Path, run_id: str, hashes: dict, setup: Setup, commit: str) -> dict:
    """Fit the candidate with the champion's settings and rounds; write its model folder and bundle. Returns the training record."""
    champion = read_record(champion_dir)
    cfg = yaml.safe_load((champion_dir / "config.yaml").read_text(encoding="utf-8"))
    model = build_estimator(cfg, n_estimators=champion["boosted_rounds"])
    X = build_features(train, m4_data.FEATURE_SET)
    start = time.perf_counter()
    model.fit(X, train["target_pm25"])
    seconds = time.perf_counter() - start
    shutil.rmtree(CANDIDATE_DIR, ignore_errors=True)
    CANDIDATE_DIR.mkdir(parents=True)
    model.get_booster().save_model(str(CANDIDATE_DIR / "model.json"))
    cfg_out = {**cfg, "run_name": "xgboost_v4_retrain_2018_2024", "experiment": EXPERIMENT}
    (CANDIDATE_DIR / "config.yaml").write_text(yaml.safe_dump(cfg_out), encoding="utf-8")
    write_json(CANDIDATE_DIR / "metrics.json", {"training_rows": len(train), "fit_seconds": round(seconds), "rounds": champion["boosted_rounds"]})
    write_json(CANDIDATE_DIR / "metadata.json", {
        "mlflow_run_id": run_id, "git_commit": commit, "features_file_sha256": hashes["features_file_sha256"],
        "dataset_run_id": champion["dataset_run_id"], "training_rows": len(train), "training_rows_sha256": rows_hash(train)})
    make_bundle(CANDIDATE_DIR, setup.bundle_out, "xgboost-v4", TRAINED_ON)
    return {"fit_seconds": round(seconds), "rounds": champion["boosted_rounds"], "settings_from": str(champion_dir.name)}


def check_candidate(setup: Setup, client: MlflowClient, versions: dict) -> dict:
    """The promotion check on the 2026 rows (see the module docstring, step 7). Returns the full record."""
    rows = m4_data.rows_2026()
    coverage = pd.read_csv(m4_data.M4_DIR / "validation_report_2026.csv").set_index("station_id")["valid_block_share"].to_dict()
    out = {"rows": len(rows), "stations": int(rows["station_id"].nunique())}
    bundles = {"champion": setup.champion_dir, "candidate": setup.bundle_out}
    boosters, offline, served, integrity_notes = {}, {}, {}, []
    for role, folder in bundles.items():
        record, boosters[role] = load_bundle(folder)     # also verifies every file hash and the bundle hash
        offline[role] = offline_forecasts(boosters[role], rows)
        served[role] = service_forecasts(TestClient(create_app(folder)), rows)
        registered = next(v for v in client.search_model_versions(f"name='{REGISTERED_MODEL}'") if v.version == versions[role])
        integrity_notes.append((role, record["bundle_sha256"] == registered.tags.get("bundle_sha256")))
    finite = all(np.isfinite(offline[r]).all() and np.isfinite(served[r]).all() for r in bundles)
    parity = {r: float(np.abs(served[r] - offline[r]).max()) for r in bundles}
    latency = container_latency(setup.bundle_out, setup.image)
    p95 = {k["kind"]: k["client_ms"]["p95"] for k in latency.get("results", [])}
    failures = sum(k["failures"] for k in latency.get("results", []))
    latency_ok = ("error" not in latency and failures == 0 and all(v < LATENCY_LIMIT_MS for v in p95.values()) and len(p95) == 2)
    if "unavailable" in latency:
        latency_ok = None   # not measured: neither a pass nor a failure
    frame = pd.DataFrame({"station_id": rows["station_id"].to_numpy(), "y": rows["target_pm25"].to_numpy(),
                          "champion": offline["champion"], "candidate": offline["candidate"], "persistence": rows["pm25_current"].to_numpy()})
    abs_err = {k: (frame[k] - frame["y"]).abs().to_numpy() for k in ("champion", "candidate")}
    interval = gate.weekly_bootstrap(rows["block_start_utc"], abs_err["candidate"], abs_err["champion"])
    integrity = {
        "bundle_hash": (all(ok for _, ok in integrity_notes), "bundle files and hash verified; equal to the registry tags"),
        "finite_forecasts": (finite, "all forecasts finite (offline and through the service)"),
        "service_matches_offline": (max(parity.values()) <= TOLERANCE, f"largest difference {max(parity.values()):.2e} (tolerance {TOLERANCE})"),
        "latency_under_100ms": (latency_ok, latency.get("unavailable") or latency.get("error") or f"p95 {p95}, failures {failures}")}
    result = gate.evaluate_gate(frame, interval, integrity)
    by_station = gate.station_flags(gate.by_group(frame, "station_id"), coverage)
    skill = {k: 1 - result["mae"][k] / result["mae"]["persistence"] for k in ("champion", "candidate")}
    out.update({"interval": interval, "gate": result, "skill_vs_persistence": skill,
                "rmse": {k: float(np.sqrt(((frame[k] - frame["y"]) ** 2).mean())) for k in ("champion", "candidate", "persistence")},
                "stations_flagged": by_station.loc[by_station["flagged"], "station_id"].tolist(),
                "stations_not_checked_low_coverage": by_station.loc[~by_station["checked"], "station_id"].tolist(),
                "service_parity_max_difference": parity, "latency": latency})
    by_station.to_csv(setup.reports / "promotion_check_by_station.csv", index=False)
    return out


def evaluate(setup: Setup) -> None:
    """Command 1."""
    commit = git_commit()
    if commit.endswith("-dirty"):   # only a warning: the commit is recorded with the "-dirty" tag in every run record
        print(f"NOTE: the working tree has uncommitted changes ({commit}); the records will carry this tag.")
    client = open_store(setup.store)
    if alias_versions(client) or client.search_registered_models():
        raise SystemExit(f"STOPPED: the registry in {setup.store} already holds {REGISTERED_MODEL}: a decision is pending or recorded. "
                         f"Use another --store to start again.")
    started = now_utc()
    setup.reports.mkdir(parents=True, exist_ok=True)

    print("\n=== 1-2 ingest and validate ===")
    m4_prepare_2026.main()
    snapshot = json.loads((m4_data.M4_DIR / "run_record_2026.json").read_text(encoding="utf-8"))
    rows_2026 = m4_data.rows_2026()

    print("\n=== 3 version: fingerprints ===")
    features = m4_data.read_m3_features()
    train = m4_data.training_rows(features, LAST_TRAINING_YEAR)
    old_train = m4_data.training_rows(features, LAST_TRAINING_YEAR - 1)
    test_2025, held_2025 = m4_data.comparison_rows_2025(features)
    prints = {"training_2018_2024": fingerprint(train), "training_2018_2023_champion": fingerprint(old_train),
              "comparison_2025_test": fingerprint(test_2025), "comparison_2025_held_out": fingerprint(held_2025),
              "promotion_2026": {**fingerprint(rows_2026), "features_2026_sha256": snapshot["features_2026_sha256"]}}
    matches_m3 = (len(test_2025), test_2025["station_id"].nunique()) == (25_944, 11)
    prints["comparison_2025_test"]["same_size_as_milestone_3 (25,944 rows, 11 stations)"] = matches_m3
    if not matches_m3:   # only a warning: regenerated or different data can legitimately differ; the record says so
        print(f"WARNING: the 2025 test rows are {len(test_2025)} rows / {test_2025['station_id'].nunique()} stations, not the 25,944 / 11 of Milestone 3.")
    print(json.dumps(prints, indent=2))
    hashes = {"features_file_sha256": m4_prepare_2026.sha256_of(FEATURES_PATH)}

    print("\n=== 4 trigger ===")
    blocks = pd.read_parquet(BLOCKS_PATH, filters=[("block_start_utc", "<", TRIGGER_END)])   # no 2025 block is read
    dev_stations = sorted(set(features["station_id"]) - HELD_OUT_STATIONS)
    trigger = gate.trigger_check(blocks, dev_stations, TRIGGER_START, TRIGGER_END, CHAMPION_CUTOFF)
    print(json.dumps({k: v for k, v in trigger.items() if k != "coverage_by_station"}, indent=2))
    if not trigger["triggered"]:
        write_json(setup.reports / "retraining_run.json", {"started_utc": started, "triggered": False, "trigger": trigger})
        raise SystemExit("The trigger is not met: no retraining.")

    print("\n=== 5-6 retrain and register ===")
    with mlflow.start_run(run_name="register_xgboost_v3") as champion_run:
        mlflow.log_artifacts(str(setup.champion_dir), "bundle")
        champion_record = read_record(setup.champion_dir)
        tags_v3 = {"bundle_sha256": champion_record["bundle_sha256"], "model_version_label": champion_record["model_version"],
                   "role": "champion from Milestone 3", "m3_mlflow_run_id": str(champion_record["mlflow_run_id"])}
        mlflow.set_tags(tags_v3)
    v_champion = register_version(client, champion_run.info.run_id, champion_run.info.artifact_uri, tags_v3)
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", v_champion)

    with mlflow.start_run(run_name="retrain_xgboost_v4") as run:
        training = retrain(train, setup.champion_dir, run.info.run_id, hashes, setup, commit)
        candidate_record = read_record(setup.bundle_out)
        mlflow.log_params({"training_period": "2018-2024", "training_rows": len(train), "rounds": training["rounds"],
                           "settings_from": "xgboost-v3 config.yaml", "feature_set": m4_data.FEATURE_SET})
        mlflow.log_metrics({"fit_seconds": training["fit_seconds"], "training_rows": len(train)})
        mlflow.set_tags({"git_commit": commit, "features_file_sha256": hashes["features_file_sha256"],
                         "features_2026_sha256": snapshot["features_2026_sha256"], "snapshot_manifest_sha256": snapshot["snapshot_manifest_sha256"],
                         "training_rows_sha256": prints["training_2018_2024"]["rows_sha256"], "bundle_sha256": candidate_record["bundle_sha256"],
                         "xgboost": xgb.__version__, "pandas": pd.__version__, "numpy": np.__version__, "mlflow": mlflow.__version__})
        mlflow.log_artifacts(str(setup.bundle_out), "bundle")
    tags_v4 = {"bundle_sha256": candidate_record["bundle_sha256"], "model_version_label": candidate_record["model_version"],
               "role": "candidate retrained on 2018-2024"}
    v_candidate = register_version(client, run.info.run_id, run.info.artifact_uri, tags_v4)
    client.set_registered_model_alias(REGISTERED_MODEL, "challenger", v_candidate)
    versions = {"champion": v_champion, "candidate": v_candidate}
    print(f"Registered {REGISTERED_MODEL}: version {v_champion} = champion (xgboost-v3), version {v_candidate} = challenger (xgboost-v4)")

    print("\n=== 7 promotion check on the 2026 rows ===")
    check = check_candidate(setup, client, versions)
    for name, c in check["gate"]["checks"].items():
        print(f"  {'NOT MEASURED' if c['passed'] is None else 'PASS' if c['passed'] else 'FAIL'}  {name}: {c['detail']}")
    print(f"  flagged stations (more than 3% worse): {check['stations_flagged'] or 'none'}")
    for key, value in {"mae_" + k: v for k, v in check["gate"]["mae"].items()}.items():
        client.log_metric(run.info.run_id, "2026_" + key, value)
    client.log_metric(run.info.run_id, "2026_diff_mae_upper", check["interval"]["upper"])

    record = {"started_utc": started, "finished_utc": now_utc(), "git_commit": commit, "triggered": True, "trigger": trigger,
              "fingerprints": prints, "training": training, "registry_versions": versions, "snapshot_run_record": snapshot,
              "candidate_bundle_sha256": candidate_record["bundle_sha256"], "champion_bundle_sha256": champion_record["bundle_sha256"]}
    write_json(setup.reports / "retraining_run.json", record)
    write_json(setup.reports / "promotion_check.json", {**check, "git_commit": commit, "registry_versions": versions,
                                                         "candidate_bundle_sha256": candidate_record["bundle_sha256"]})
    export_registry(client, setup.reports / "registry_export.csv")
    print(f"\nRECOMMENDATION: {check['gate']['recommendation']}\n"
          f"Command 1 stops here. To record your decision: python src/m4_pipeline.py decide promote|keep --reason \"...\"")


# ---------------------------------------------------------------- command 2

def comparison_2025(setup: Setup, rehearsal: bool = False) -> dict:
    """v3, v4 and persistence on the 2025 test rows (by station and month), the held-out stations, and the service parity.

    rehearsal=True runs the same code on the 2024 development rows (and a 200-row slice standing in for the held-out set) so that the
    command can be tested without reading any 2025 or held-out result; it is refused unless the store and reports are not the real ones.
    """
    features = m4_data.read_m3_features()
    if rehearsal:
        test = m4_data.dev_rows_2024(features)
        held = test.iloc[:200].copy()
    else:
        test, held = m4_data.comparison_rows_2025(features)
        m4_data.same_rows_as_m3(test, features[features["split"] == "test"].reset_index(drop=True), "test")
        m4_data.same_rows_as_m3(held, features[features["split"] == "held_out_test"].reset_index(drop=True), "held_out_test")
        if (len(test), test["station_id"].nunique()) != (25_944, 11):   # only a warning, recorded in the summary below
            print(f"WARNING: the 2025 test set is {len(test)} rows / {test['station_id'].nunique()} stations, not the 25,944 / 11 of Milestone 3.")
    out_dir = setup.reports / "comparison_2025"
    out_dir.mkdir(parents=True, exist_ok=True)
    boosters = {"champion": load_bundle(setup.champion_dir)[1], "candidate": load_bundle(setup.bundle_out)[1]}
    summary = {"rows_test": len(test), "rows_held_out": len(held),
               "same_size_as_milestone_3 (25,944 rows, 11 stations)": (len(test), test["station_id"].nunique()) == (25_944, 11)}
    for name, rows in (("test", test), ("held_out", held)):
        rows = add_window_columns(rows, allow_final=True)
        frame = pd.DataFrame({"station_id": rows["station_id"].to_numpy(), "y": rows["target_pm25"].to_numpy(),
                              "month": rows["target_block_start_utc"].dt.month.to_numpy(), "all": "all",
                              "persistence": rows["pm25_current"].to_numpy(),
                              **{k: offline_forecasts(b, rows) for k, b in boosters.items()}})
        for group, file in (("all", "overall"), ("station_id", "by_station"), ("month", "by_month")):
            by_group_table = gate.by_group(frame, group)
            by_group_table.to_csv(out_dir / f"{name}_{file}.csv", index=False)
            if group == "all":
                summary[name] = by_group_table.iloc[0].drop("all").to_dict()
        abs_err = {k: (frame[k] - frame["y"]).abs().to_numpy() for k in ("champion", "candidate")}
        summary[name + "_interval_candidate_minus_champion"] = gate.weekly_bootstrap(rows["block_start_utc"], abs_err["candidate"], abs_err["champion"])
        if name == "test":
            parity = {}
            for role, folder in (("champion", setup.champion_dir), ("candidate", setup.bundle_out)):
                served = service_forecasts(TestClient(create_app(folder)), rows)
                parity[role] = float(np.abs(served - frame[role].to_numpy()).max())
            summary["service_parity_max_difference"] = parity
    summary["champion_mae_vs_milestone_3"] = {"recomputed": summary["test"]["mae_champion"], "milestone_3": M3_TEST_MAE_V3,
                                              "agrees_to_0.0005": bool(abs(summary["test"]["mae_champion"] - M3_TEST_MAE_V3) < 0.0005)}
    write_json(out_dir / "comparison_2025.json", summary)
    return summary


def compare(setup: Setup, rehearsal: bool = False) -> None:
    """Run the 2025 comparison, print its summary and refresh the registry export (called by `decide`, or alone to repeat it)."""
    summary = comparison_2025(setup, rehearsal)
    print(json.dumps({k: summary[k] for k in ("test", "test_interval_candidate_minus_champion", "held_out", "service_parity_max_difference",
                                             "champion_mae_vs_milestone_3")}, indent=2, default=str))
    export_registry(open_store(setup.store), setup.reports / "registry_export.csv")


def decide(setup: Setup, decision: str, reason: str, rehearsal: bool = False) -> None:
    """Command 2."""
    if rehearsal and (setup.store == REPO_ROOT / "mlruns" / "m4" or setup.reports == REPO_ROOT / "reports" / "m4"):
        raise SystemExit("STOPPED: a rehearsal must use its own --store and --reports, never the real ones.")
    if not reason.strip():   # only a warning: the log then says so
        print("WARNING: no reason given (--reason); the log will say so.")
        reason = "(no reason given)"
    check_path = setup.reports / "promotion_check.json"
    if not check_path.exists():
        raise SystemExit(f"{check_path} not found: run `evaluate` first.")
    check = json.loads(check_path.read_text(encoding="utf-8"))
    client = open_store(setup.store)
    aliases = alias_versions(client)
    versions = check["registry_versions"]
    if aliases.get("champion") != versions["champion"] or aliases.get("challenger") != versions["candidate"]:
        raise SystemExit(f"STOPPED: the registry aliases {aliases} are not those of the promotion check {versions}: a decision was probably already recorded.")
    recommendation = check["gate"]["recommendation"]
    gate_result = check["gate"]
    recommended = "keep" if gate_result["failed"] else None if gate_result.get("not_measured") else "promote"
    follows = None if recommended is None else decision == recommended   # None: no recommendation was made
    date = now_utc()
    for role, version in versions.items():
        client.set_model_version_tag(REGISTERED_MODEL, version, "decision", decision)
        client.set_model_version_tag(REGISTERED_MODEL, version, "decision_date_utc", date)
    if decision == "promote":
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", versions["candidate"])
        client.set_registered_model_alias(REGISTERED_MODEL, "previous", versions["champion"])
        client.delete_registered_model_alias(REGISTERED_MODEL, "challenger")
    champion_after = versions["candidate"] if decision == "promote" else versions["champion"]
    entry = {"decision_date_utc": date, "decision": decision, "recommendation": recommendation, "follows_recommendation": follows,
             "reason": reason, "champion_before": versions["champion"], "champion_after": champion_after,
             "candidate_version": versions["candidate"], "candidate_bundle_sha256": check["candidate_bundle_sha256"],
             "checks_failed": " ".join(check["gate"]["failed"]), "checks_not_measured": " ".join(check["gate"].get("not_measured", [])), "stations_flagged": " ".join(check["stations_flagged"]),
             "git_commit": git_commit()}
    log = setup.reports / "promotion_log.csv"
    new_file = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(entry))
        if new_file:
            writer.writeheader()
        writer.writerow(entry)
    write_json(setup.reports / "decision.json", entry)
    print(f"Decision recorded: {decision} (recommendation was: {recommendation}). Champion is now registry version {champion_after}.")
    print("\n=== 2025 comparison (after the decision) ===" if not rehearsal else "\n=== REHEARSAL of the comparison on 2024 rows ===")
    compare(setup, rehearsal)


def main():
    """Parse the command line and run command 1 or 2."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["evaluate", "decide", "compare"])
    parser.add_argument("decision", nargs="?", choices=["promote", "keep"])
    parser.add_argument("--reason", default="")
    parser.add_argument("--store", default=str(REPO_ROOT / "mlruns" / "m4"))
    parser.add_argument("--bundle-out", default=str(REPO_ROOT / "bundles" / "xgboost_v4"))
    parser.add_argument("--champion", default=str(REPO_ROOT / "bundles" / "xgboost_v3"))
    parser.add_argument("--reports", default=str(REPO_ROOT / "reports" / "m4"))
    parser.add_argument("--image", default="pm25-service")
    parser.add_argument("--rehearsal", action="store_true", help="test `decide`/`compare` on 2024 rows in a scratch store")
    args = parser.parse_args()
    setup = Setup(args)
    if args.command == "evaluate":
        evaluate(setup)
    elif args.command == "compare":
        compare(setup, args.rehearsal)
    else:
        if not args.decision:
            parser.error("decide needs promote or keep")
        decide(setup, args.decision, args.reason, args.rehearsal)


if __name__ == "__main__":
    main()
