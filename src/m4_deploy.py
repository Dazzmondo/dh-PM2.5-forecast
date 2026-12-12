"""
Deployment step for the forecast service: find the champion's bundle, start the service on it, and roll back.

USAGE:  python src/m4_deploy.py resolve                          which bundle does the registry's `champion` alias point to?
        python src/m4_deploy.py up [--bundle-sha256 <hash>]      start the service container on that bundle (or on the bundle with the given hash)
        python src/m4_deploy.py rollback                         the rollback drill: champion -> previous, restart, check, then back
        (options: --store, --bundles, --reports, --image, --name, --host, --port, --workers, --nthread)

How it works. The registry (MLflow, mlruns/m4) knows each model version's bundle hash. The bundle folders are committed in bundles/. The
step finds the folder whose hash equals the registry's and mounts it read-only into the service image at /bundle. The service itself
never imports MLflow: it checks the bundle's files against bundle.json at start-up and refuses to run on any mismatch. On a machine without
the registry (the VM), `up --bundle-sha256 <hash>` does the same with a hash that was resolved on the laptop.

Rules (each was approved before it was written):
  - stops if the registry's hash matches no folder in bundles/, or that folder fails its own hash check
  - the port is published on 127.0.0.1 only unless --host says otherwise
  - an existing container with the same name is stopped and removed ONLY if it carries this script's label; otherwise the step refuses
  - waits up to 60 s for /health; on failure it prints the container's log and stops
  - rollback time = from the alias move until /model reports the expected version and /health is OK, in wall-clock seconds
  - the drill moves the real registry's `champion` alias for a few seconds and puts it back (separate record: rollback_drill.json, never the
    promotion log); if a step fails after the move, the alias is restored before the script stops

OUTPUT: reports/m4/deployment_record.json, reports/m4/rollback_drill.json (no local paths or addresses)

Requires: Docker; for resolve/rollback also mlflow (pip install mlflow); `up --bundle-sha256` needs only the standard library.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from config import REPO_ROOT, git_commit

sys.path.insert(0, str(REPO_ROOT))   # the service package (serving/) lives in the repo root
from serving.bundle import BUNDLE_FILE, read_record   # noqa: E402

REGISTERED_MODEL = "pm25-forecast"
LABEL = "pm25.deployment"       # put on every container this script starts; only such containers are ever replaced
READY_TIMEOUT_S = 60


def now_utc() -> str:
    """The current time, UTC, to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def docker(*args, check=True) -> subprocess.CompletedProcess:
    """Run a docker command and return the result (output captured)."""
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def write_json(path: Path, record: dict) -> None:
    """Write a JSON file (creating its folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def find_bundle(sha256: str, bundles_dir: Path) -> Path:
    """The folder in bundles_dir whose bundle_sha256 is `sha256`, after its own check passes. Stops if there is none."""
    for folder in sorted(p for p in bundles_dir.iterdir() if (p / BUNDLE_FILE).exists()):
        if json.loads((folder / BUNDLE_FILE).read_text(encoding="utf-8")).get("bundle_sha256") == sha256:
            read_record(folder)   # verifies every file hash and the bundle hash; stops on a mismatch
            return folder
    raise SystemExit(f"STOPPED: no bundle with hash {sha256[:16]}... in {bundles_dir}. The registry points to a model that is not in bundles/.")


def open_registry(store: Path):
    """An MLflow client on the M4 store (imported here so that `up --bundle-sha256` works without MLflow)."""
    from mlflow import MlflowClient
    uri = f"sqlite:///{(store / 'mlflow.db').resolve().as_posix()}"
    return MlflowClient(uri, uri)


def resolve(store: Path, bundles_dir: Path, alias: str = "champion") -> dict:
    """What the registry says `alias` is, and the bundle folder that holds it."""
    client = open_registry(store)
    version = client.get_model_version_by_alias(REGISTERED_MODEL, alias)
    sha = version.tags["bundle_sha256"]
    folder = find_bundle(sha, bundles_dir)
    return {"alias": alias, "registry_version": version.version, "model_version_label": version.tags.get("model_version_label"),
            "bundle_sha256": sha, "bundle_folder": f"{bundles_dir.name}/{folder.name}", "_path": folder}


def get_json(url: str, timeout: float = 2.0) -> dict:
    """GET a URL and parse the JSON answer."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def wait_ready(base: str, expected_sha: str, expected_label: str, timeout: float = READY_TIMEOUT_S) -> dict:
    """Wait until /health is OK and /model reports the expected version and hash. Returns the /model answer, or None on timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if get_json(f"{base}/health").get("status") == "ok":
                model = get_json(f"{base}/model")
                if model["bundle_sha256"] == expected_sha and model["model_version"] == expected_label:
                    return model
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, json.JSONDecodeError):
            pass
        time.sleep(0.5)
    return None


def up(bundle_dir: Path, args, resolved: dict = None) -> dict:
    """Start the service container on a bundle and wait until it serves that bundle. Returns the deployment record."""
    record = read_record(bundle_dir)
    existing = docker("ps", "-a", "--filter", f"name=^{args.name}$", "--format", f'{{{{.Label "{LABEL}"}}}}', check=False).stdout.strip()
    exists = bool(docker("ps", "-a", "--filter", f"name=^{args.name}$", "-q", check=False).stdout.strip())
    if exists and existing != "true":
        raise SystemExit(f"STOPPED: a container named {args.name} exists and was not started by this script (no {LABEL} label); not touching it.")
    if exists:
        docker("rm", "-f", args.name)
    start = time.monotonic()
    docker("run", "-d", "--name", args.name, "--label", f"{LABEL}=true", "--label", f"pm25.bundle_sha256={record['bundle_sha256']}",
           "-p", f"{args.host}:{args.port}:8000", "-v", f"{bundle_dir.resolve().as_posix()}:/bundle:ro",
           "-e", f"WORKERS={args.workers}", "-e", f"XGB_NTHREAD={args.nthread}", args.image)
    base = f"http://{args.host}:{args.port}"
    model = wait_ready(base, record["bundle_sha256"], record["model_version"])
    seconds = time.monotonic() - start
    if model is None:
        print(docker("logs", "--tail", "30", args.name, check=False).stdout)
        raise SystemExit(f"STOPPED: the service did not serve {record['model_version']} within {READY_TIMEOUT_S} s (log above).")
    image_id = docker("image", "inspect", args.image, "--format", "{{.Id}}", check=False).stdout.strip()
    deployed = {"deployed_utc": now_utc(), "container": args.name, "image": args.image, "image_id": image_id, "workers": args.workers,
                "xgb_nthread": args.nthread, "port": args.port, "published_on": "loopback only" if args.host == "127.0.0.1" else "other address",
                "bundle_folder": f"{bundle_dir.parent.name}/{bundle_dir.name}", "model_version": model["model_version"],
                "bundle_sha256": model["bundle_sha256"], "seconds_to_ready": round(seconds, 2), "git_commit": git_commit()}
    write_json(Path(args.reports) / "deployment_record.json",
               {"resolved": {k: v for k, v in (resolved or {"source": "bundle hash given on the command line"}).items() if k != "_path"},
                "deployed": deployed})
    print(f"Serving {model['model_version']} (bundle {model['bundle_sha256'][:12]}...) on {base} after {seconds:.1f} s.")
    return deployed


def rollback(args, deploy=up) -> None:
    """The rollback drill: champion -> previous, restart and check, then champion back and check; timed; always restores the alias."""
    store, bundles_dir = Path(args.store), Path(args.bundles)
    client = open_registry(store)
    aliases = dict(client.get_registered_model(REGISTERED_MODEL).aliases)
    if "champion" not in aliases or "previous" not in aliases:
        raise SystemExit(f"STOPPED: the drill needs both a `champion` and a `previous` alias; the registry has {aliases}.")
    champion, previous = aliases["champion"], aliases["previous"]
    steps = []
    start_state = resolve(store, bundles_dir)
    steps.append({"step": "start", "champion": champion, "model": deploy(start_state["_path"], args, start_state)["model_version"]})
    moved = False
    try:
        t0 = time.monotonic()
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", previous)
        moved = True
        target = resolve(store, bundles_dir)
        shown = deploy(target["_path"], args, target)
        rollback_seconds = time.monotonic() - t0
        steps.append({"step": "rolled back", "champion": previous, "model": shown["model_version"], "seconds": round(rollback_seconds, 2)})
        t1 = time.monotonic()
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", champion)
        moved = False
        back = resolve(store, bundles_dir)
        shown = deploy(back["_path"], args, back)
        steps.append({"step": "restored", "champion": champion, "model": shown["model_version"], "seconds": round(time.monotonic() - t1, 2)})
    finally:
        if moved:   # something failed after the move: put the alias back before stopping
            client.set_registered_model_alias(REGISTERED_MODEL, "champion", champion)
            print(f"The drill failed; the champion alias was put back to version {champion}. Run `python src/m4_deploy.py up` to restart the service.")
    final = dict(client.get_registered_model(REGISTERED_MODEL).aliases)
    if final != aliases:
        raise SystemExit(f"STOPPED: the aliases are {final} after the drill, they were {aliases}. Put them back by hand.")
    write_json(Path(args.reports) / "rollback_drill.json", {
        "drill_utc": now_utc(), "note": "a drill: the champion alias was moved to the previous version and back; the real decision is unchanged",
        "aliases_before_and_after": aliases, "steps": steps, "rollback_seconds": steps[1]["seconds"], "restore_seconds": steps[2]["seconds"],
        "workers": args.workers, "xgb_nthread": args.nthread, "git_commit": git_commit()})
    print(f"Rollback to version {previous} took {steps[1]['seconds']} s; restore {steps[2]['seconds']} s. Aliases unchanged: {final}.")


def main():
    """Parse the command line and run the command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["resolve", "up", "rollback"])
    parser.add_argument("--bundle-sha256", default=None, help="up: deploy the bundle with this hash instead of asking the registry")
    parser.add_argument("--store", default=str(REPO_ROOT / "mlruns" / "m4"))
    parser.add_argument("--bundles", default=str(REPO_ROOT / "bundles"))
    parser.add_argument("--reports", default=str(REPO_ROOT / "reports" / "m4"))
    parser.add_argument("--image", default="pm25-service")
    parser.add_argument("--name", default="pm25-service")
    parser.add_argument("--host", default="127.0.0.1", help="address to publish the port on (default: this machine only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "1")))
    parser.add_argument("--nthread", type=int, default=int(os.environ.get("XGB_NTHREAD", "1")))
    args = parser.parse_args()
    if args.command == "resolve":
        found = resolve(Path(args.store), Path(args.bundles))
        write_json(Path(args.reports) / "deployment_record.json", {"resolved": {k: v for k, v in found.items() if k != "_path"}})
        print(json.dumps({k: v for k, v in found.items() if k != "_path"}, indent=2))
    elif args.command == "up":
        if args.bundle_sha256:
            up(find_bundle(args.bundle_sha256, Path(args.bundles)), args)
        else:
            found = resolve(Path(args.store), Path(args.bundles))
            up(found["_path"], args, found)
    else:
        rollback(args)


if __name__ == "__main__":
    main()
