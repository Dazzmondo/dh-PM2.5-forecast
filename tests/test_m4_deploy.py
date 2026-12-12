"""The deployment step: bundle lookup by hash, the container rules, and the rollback drill (made-up bundles, a scratch registry, no Docker)."""
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import pytest
from mlflow import MlflowClient

import m4_deploy as deploy
from serving.bundle import bundle_hash, sha256_file
from serving.features import FEATURE_NAMES


def make_bundle(folder, label, content=b"model"):
    """A small made-up bundle folder that passes the service's own hash check."""
    folder.mkdir(parents=True)
    for name, data in (("model.json", content), ("config.yaml", b"seed: 1\n"), ("metrics.json", b"{}")):
        (folder / name).write_bytes(data)
    files = {n: sha256_file(folder / n) for n in ("model.json", "config.yaml", "metrics.json")}
    record = {"bundle_format": 1, "model_version": label, "feature_names": FEATURE_NAMES, "files": files, "bundle_sha256": bundle_hash(files)}
    (folder / "bundle.json").write_text(json.dumps(record), encoding="utf-8")
    return record["bundle_sha256"]


@pytest.fixture
def world(tmp_path):
    """Two bundles, a registry whose champion is version 2 and previous is version 1, and the arguments a command would get."""
    bundles = tmp_path / "bundles"
    sha_v3 = make_bundle(bundles / "xgboost_v3", "xgboost-v3", b"old")
    sha_v4 = make_bundle(bundles / "xgboost_v4", "xgboost-v4", b"new")
    store = tmp_path / "store"
    store.mkdir()
    uri = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri, uri)
    client.create_registered_model(deploy.REGISTERED_MODEL)
    for sha, label in ((sha_v3, "xgboost-v3"), (sha_v4, "xgboost-v4")):
        client.create_model_version(deploy.REGISTERED_MODEL, "file:///unused", tags={"bundle_sha256": sha, "model_version_label": label})
    client.set_registered_model_alias(deploy.REGISTERED_MODEL, "previous", "1")
    client.set_registered_model_alias(deploy.REGISTERED_MODEL, "champion", "2")
    args = Namespace(store=str(store), bundles=str(bundles), reports=str(tmp_path / "reports"), image="img", name="svc", host="127.0.0.1",
                     port=8000, workers=1, nthread=1)
    return SimpleNamespace(bundles=bundles, store=store, client=client, args=args, sha_v3=sha_v3, sha_v4=sha_v4)


def test_find_bundle_by_hash_and_stops_when_missing_or_changed(world):
    assert deploy.find_bundle(world.sha_v4, world.bundles).name == "xgboost_v4"
    with pytest.raises(SystemExit):
        deploy.find_bundle("0" * 64, world.bundles)
    (world.bundles / "xgboost_v4" / "config.yaml").write_bytes(b"seed: 2\n")
    with pytest.raises(SystemExit):
        deploy.find_bundle(world.sha_v4, world.bundles)


def test_resolve_follows_the_alias_to_the_bundle_folder(world):
    found = deploy.resolve(world.store, world.bundles)
    assert (str(found["registry_version"]), found["model_version_label"], found["bundle_folder"]) == ("2", "xgboost-v4", "bundles/xgboost_v4")
    assert deploy.resolve(world.store, world.bundles, "previous")["model_version_label"] == "xgboost-v3"


class FakeDocker:
    """Stands in for the docker command: records the calls and answers the questions `up` asks."""

    def __init__(self, existing=None):
        self.calls, self.existing = [], existing   # existing: None (no container), "true" (ours) or "" (not ours)

    def __call__(self, *args, check=True):
        self.calls.append(args)
        out = ""
        if args[0] == "ps":
            if "-q" in args:
                out = "abc123" if self.existing is not None else ""
            else:
                out = self.existing or ""
        return SimpleNamespace(stdout=out, returncode=0)


def patch_up(monkeypatch, fake, world, sha):
    monkeypatch.setattr(deploy, "docker", fake)
    monkeypatch.setattr(deploy, "wait_ready", lambda base, expected_sha, expected_label, timeout=0: {"bundle_sha256": expected_sha, "model_version": expected_label})
    monkeypatch.setattr(deploy, "git_commit", lambda: "test")


def test_up_publishes_on_loopback_mounts_read_only_and_labels_the_container(world, monkeypatch):
    fake = FakeDocker()
    patch_up(monkeypatch, fake, world, world.sha_v4)
    deploy.up(world.bundles / "xgboost_v4", world.args)
    run = next(c for c in fake.calls if c[0] == "run")
    assert "127.0.0.1:8000:8000" in run and any(a.endswith(":/bundle:ro") for a in run) and f"{deploy.LABEL}=true" in run
    assert not any(c[:2] == ("rm", "-f") for c in fake.calls)
    record = json.loads((Path(world.args.reports) / "deployment_record.json").read_text(encoding="utf-8"))
    assert record["deployed"]["published_on"] == "loopback only" and "\\" not in json.dumps(record) and "Users" not in json.dumps(record)


def test_up_replaces_only_its_own_container(world, monkeypatch):
    ours = FakeDocker(existing="true")
    patch_up(monkeypatch, ours, world, world.sha_v4)
    deploy.up(world.bundles / "xgboost_v4", world.args)
    assert ("rm", "-f", "svc") in ours.calls
    other = FakeDocker(existing="")
    patch_up(monkeypatch, other, world, world.sha_v4)
    with pytest.raises(SystemExit):
        deploy.up(world.bundles / "xgboost_v4", world.args)
    assert not any(c[0] in ("run", "rm") for c in other.calls)


def test_wait_ready_gives_up_after_the_timeout(monkeypatch):
    def refuse(url, timeout=2.0):
        raise URLError("connection refused")
    monkeypatch.setattr(deploy, "get_json", refuse)
    monkeypatch.setattr(deploy.time, "sleep", lambda s: None)
    assert deploy.wait_ready("http://x", "h", "v", timeout=0.05) is None


def fake_deploy(log, fail_on=None):
    def run(folder, args, resolved=None):
        log.append(folder.name)
        if fail_on and len(log) == fail_on:
            raise SystemExit("the service did not start")
        return {"model_version": json.loads((folder / "bundle.json").read_text(encoding="utf-8"))["model_version"]}
    return run


def test_rollback_drill_moves_the_alias_and_puts_it_back(world):
    log = []
    deploy.rollback(world.args, deploy=fake_deploy(log))
    assert log == ["xgboost_v4", "xgboost_v3", "xgboost_v4"]                 # start on the champion, roll back, restore
    assert dict(world.client.get_registered_model(deploy.REGISTERED_MODEL).aliases) == {"champion": 2, "previous": 1}
    record = json.loads((Path(world.args.reports) / "rollback_drill.json").read_text(encoding="utf-8"))
    assert [s["model"] for s in record["steps"]] == ["xgboost-v4", "xgboost-v3", "xgboost-v4"] and record["rollback_seconds"] >= 0


def test_rollback_drill_restores_the_alias_when_a_step_fails(world):
    with pytest.raises(SystemExit):
        deploy.rollback(world.args, deploy=fake_deploy([], fail_on=2))      # the restart on the previous bundle fails
    assert dict(world.client.get_registered_model(deploy.REGISTERED_MODEL).aliases) == {"champion": 2, "previous": 1}


def test_rollback_needs_both_aliases(world):
    world.client.delete_registered_model_alias(deploy.REGISTERED_MODEL, "previous")
    with pytest.raises(SystemExit):
        deploy.rollback(world.args, deploy=fake_deploy([]))
