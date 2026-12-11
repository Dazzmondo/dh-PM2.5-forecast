"""Milestone 4 row selection (periods from timestamps) and the snapshot check. Made-up rows; real station reference."""
import hashlib
import json

import pandas as pd
import pytest

import m4_data
import m4_prepare_2026 as prep

HELD = "FR04002"


def rows(*specs):
    """Made-up feature rows from (station, origin block start) pairs; the target block starts 6 hours later."""
    starts = [pd.Timestamp(s, tz="UTC") for _, s in specs]
    return pd.DataFrame({"station_id": [s for s, _ in specs], "block_start_utc": starts,
                         "target_block_start_utc": [t + pd.Timedelta(hours=6) for t in starts]})


def keys(df):
    """(station, origin) pairs of a selection, as strings."""
    return list(df["station_id"] + "|" + df["block_start_utc"].dt.strftime("%Y-%m-%d %H:%M"))


def test_training_boundary_is_on_the_target_not_the_origin():
    df = rows(("GB0567A", "2023-12-31 12:00"), ("GB0567A", "2023-12-31 15:00"), ("GB0567A", "2023-12-31 18:00"),
              ("GB0567A", "2023-12-31 21:00"))
    assert keys(m4_data.training_rows(df, 2023)) == ["GB0567A|2023-12-31 12:00", "GB0567A|2023-12-31 15:00"]
    assert len(m4_data.training_rows(df, 2024)) == 4   # the rows crossing into 2024 join the retraining set


def test_no_training_target_after_the_last_year_and_2025_is_never_selected():
    df = rows(("GB0567A", "2024-12-31 15:00"), ("GB0567A", "2024-12-31 18:00"), ("GB0567A", "2025-06-01 00:00"))
    out = m4_data.training_rows(df, 2024)
    assert keys(out) == ["GB0567A|2024-12-31 15:00"]
    assert out["target_block_start_utc"].max() < pd.Timestamp("2025-01-01", tz="UTC")


def test_held_out_stations_are_never_training_rows():
    df = rows((HELD, "2021-06-01 00:00"), ("GB0567A", "2021-06-01 00:00"))
    assert keys(m4_data.training_rows(df, 2024)) == ["GB0567A|2021-06-01 00:00"]


def test_irish_stations_start_in_2022():
    df = rows(("IE0028A", "2021-06-01 00:00"), ("IE0028A", "2022-06-01 00:00"))
    assert keys(m4_data.training_rows(df, 2024)) == ["IE0028A|2022-06-01 00:00"]


def test_2025_comparison_rows_split_into_test_and_held_out():
    df = rows(("GB0567A", "2025-03-01 00:00"), (HELD, "2025-03-01 00:00"), ("GB0567A", "2025-12-31 21:00"),
              ("GB0567A", "2024-06-01 00:00"))
    test, held = m4_data.comparison_rows_2025(df)
    assert keys(test) == ["GB0567A|2025-03-01 00:00"] and keys(held) == [f"{HELD}|2025-03-01 00:00"]


def test_same_rows_as_m3_stops_on_a_different_order():
    a = rows(("GB0567A", "2021-06-01 00:00"), ("GB0567A", "2021-06-01 03:00"))
    assert m4_data.same_rows_as_m3(a, a.copy(), "train")["rows"] == 2
    with pytest.raises(SystemExit):
        m4_data.same_rows_as_m3(a, a.iloc[::-1].reset_index(drop=True), "train")


def make_snapshot(tmp_path):
    """A tiny made-up snapshot folder with a matching manifest."""
    (tmp_path / "epa").mkdir()
    data = tmp_path / "epa" / "a.csv"
    data.write_bytes(b"x,y\n1,2\n")
    entry = {"file": "epa/a.csv", "sha256": hashlib.sha256(data.read_bytes()).hexdigest(), "size_bytes": data.stat().st_size}
    (tmp_path / "manifest.jsonl").write_text(json.dumps(entry) + "\n" + json.dumps({"notes": {}}) + "\n", encoding="utf-8")
    return data


def test_snapshot_check_passes_warns_on_an_extra_file_and_stops_on_a_changed_or_missing_one(tmp_path, monkeypatch, capsys):
    data = make_snapshot(tmp_path)
    monkeypatch.setattr(prep, "SNAPSHOT_DIR", tmp_path)
    assert prep.check_snapshot()[1] == []
    (tmp_path / "epa" / "extra.csv").write_bytes(b"z")
    assert prep.check_snapshot()[1] == ["epa/extra.csv"]            # only a warning
    assert "WARNING" in capsys.readouterr().out
    (tmp_path / "epa" / "extra.csv").unlink()
    data.write_bytes(b"x,y\n1,3\n")   # same size, different content
    with pytest.raises(SystemExit):
        prep.check_snapshot()
    data.unlink()                                                    # a listed file that is gone
    with pytest.raises(SystemExit):
        prep.check_snapshot()


def test_write_manifest_lists_the_files_and_never_overwrites(tmp_path, monkeypatch):
    (tmp_path / "epa").mkdir()
    (tmp_path / "epa" / "a.csv").write_bytes(b"x")
    (tmp_path / "_provenance").mkdir()
    (tmp_path / "_provenance" / "script.py").write_bytes(b"y")
    monkeypatch.setattr(prep, "SNAPSHOT_DIR", tmp_path)
    prep.write_manifest()
    entries = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["file"] for e in entries] == ["epa/a.csv"] and entries[0]["sha256"] == hashlib.sha256(b"x").hexdigest()
    prep.check_snapshot()                                            # the written manifest passes the check
    with pytest.raises(SystemExit):
        prep.write_manifest()
