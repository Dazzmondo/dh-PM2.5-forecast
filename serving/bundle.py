"""
Model bundles: a folder holding one trained model and the record that identifies it.

A bundle folder contains model.json (the XGBoost booster), config.yaml, metrics.json (copied from the training run) and
bundle.json, which lists the SHA-256 of each of the other files, the feature names and order, the model version and the training
record. bundle_sha256 is the SHA-256 of the lines "<file name>:<file sha256>" of the other files, sorted by name, so one value
identifies the whole bundle. The service checks all of this at start-up and refuses to run on any mismatch.

Commands (standard library plus xgboost):
  python -m serving.bundle make  <model folder> <bundle folder> <model_version> <trained_on>   build a bundle from a models/<name>/vN folder
  python -m serving.bundle verify <bundle folder>                                               check a bundle; exit code 1 if it is wrong
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from serving.features import FEATURE_NAMES

BUNDLE_FILE = "bundle.json"
MODEL_FILE = "model.json"
RECORD_FILES = ["model.json", "config.yaml", "metrics.json"]   # copied into every bundle (metadata.json is not: it names the training machine)
FORMAT = 1


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle_hash(file_hashes: dict) -> str:
    """One SHA-256 for a set of files: the sorted lines "<name>:<sha256>"."""
    text = "".join(f"{name}:{file_hashes[name]}\n" for name in sorted(file_hashes))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_bundle(model_dir: Path, bundle_dir: Path, model_version: str, trained_on: str) -> dict:
    """Copy a model folder's record files into bundle_dir and write bundle.json. Returns the bundle record."""
    import xgboost as xgb
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for name in RECORD_FILES:
        shutil.copyfile(model_dir / name, bundle_dir / name)
    booster = xgb.Booster()
    booster.load_model(str(bundle_dir / MODEL_FILE))
    if booster.feature_names != FEATURE_NAMES:
        raise SystemExit(f"The model's features {booster.feature_names} are not the service's {FEATURE_NAMES}.")
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))   # read only; not copied into the bundle
    files = {name: sha256_file(bundle_dir / name) for name in RECORD_FILES}
    record = {"bundle_format": FORMAT, "model_version": model_version, "trained_on": trained_on,
              "feature_names": booster.feature_names, "boosted_rounds": booster.num_boosted_rounds(),
              "xgboost_version": xgb.__version__, "mlflow_run_id": meta.get("mlflow_run_id"),
              "training_git_commit": meta.get("git_commit"), "features_file_sha256": meta.get("features_file_sha256"),
              "dataset_run_id": meta.get("dataset_run_id"), "training_rows": meta.get("training_rows"),
              "training_rows_sha256": meta.get("training_rows_sha256"), "files": files, "bundle_sha256": bundle_hash(files)}
    (bundle_dir / BUNDLE_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record


def read_record(bundle_dir: Path) -> dict:
    """Read bundle.json and check every listed file's SHA-256 and the bundle hash. Raises SystemExit on any problem."""
    path = bundle_dir / BUNDLE_FILE
    if not path.exists():
        raise SystemExit(f"BUNDLE CHECK FAILED: {path} not found (is the bundle folder mounted?).")
    record = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    for name, expected in record["files"].items():
        actual = sha256_file(bundle_dir / name) if (bundle_dir / name).exists() else "missing"
        if actual != expected:
            problems.append(f"{name}: expected {expected[:12]}..., found {actual[:12]}...")
    if bundle_hash(record["files"]) != record["bundle_sha256"]:
        problems.append("bundle_sha256 does not match the file hashes listed in bundle.json")
    if record["feature_names"] != FEATURE_NAMES:
        problems.append(f"the bundle's feature names {record['feature_names']} are not the service's {FEATURE_NAMES}")
    if problems:
        raise SystemExit("BUNDLE CHECK FAILED:\n  - " + "\n  - ".join(problems))
    return record


def load_bundle(bundle_dir: Path, nthread: int = 1) -> tuple:
    """Verify a bundle and load its booster. Returns (record, booster). The booster's own feature names must match the record."""
    import xgboost as xgb
    record = read_record(bundle_dir)
    booster = xgb.Booster(params={"nthread": nthread})
    booster.load_model(str(bundle_dir / MODEL_FILE))
    if booster.feature_names != record["feature_names"]:
        raise SystemExit(f"BUNDLE CHECK FAILED: the booster's features {booster.feature_names} differ from bundle.json.")
    return record, booster


def main(argv: list) -> int:
    """The two commands in the module docstring."""
    if len(argv) == 6 and argv[1] == "make":
        record = make_bundle(Path(argv[2]), Path(argv[3]), argv[4], argv[5])
        print(f"Bundle written to {argv[3]}: {record['model_version']}, bundle_sha256 {record['bundle_sha256']}")
        return 0
    if len(argv) == 3 and argv[1] == "verify":
        record = read_record(Path(argv[2]))
        print(f"Bundle OK: {record['model_version']}, bundle_sha256 {record['bundle_sha256']}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
