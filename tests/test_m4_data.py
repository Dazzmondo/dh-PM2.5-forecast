"""Milestone 4 row selection (periods from timestamps), the snapshot check and its quality table, and the download options.
Made-up rows; real station reference."""
import hashlib
import inspect
import json
from datetime import date

import pandas as pd
import pytest
import requests

import check_snapshot_2026 as chk
import download_eea
import download_epa
import download_source_metadata
import download_ukair
import m4_data
import m4_prepare_2026 as prep
from config import RAW_DIR, refuse_new_data_in_raw_data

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


# ---------------------------------------------------------------- the snapshot quality table (check_snapshot_2026.py)

def test_gap_runs_groups_consecutive_hours():
    hours = pd.DatetimeIndex(pd.to_datetime(["2026-02-01 00:00", "2026-02-01 01:00", "2026-02-01 05:00", "2026-02-02 00:00",
                                             "2026-02-02 01:00", "2026-02-02 02:00"], utc=True))
    assert [r[2] for r in chk.gap_runs(hours)] == [2, 1, 3]
    assert chk.gap_runs(pd.DatetimeIndex([], tz="UTC")) == []


def test_summarise_counts_the_window_only_and_finds_the_gaps():
    index = chk.WINDOW.append(pd.DatetimeIndex([pd.Timestamp("2026-12-01 00:00", tz="UTC")]))   # one row after the window
    values = pd.Series(5.0, index=index)
    values.iloc[100:130] = float("nan")          # 30 hours with a row but no value
    values.iloc[1000:1010] = float("nan")        # 10 hours
    values = values.drop(index[2000:2050])       # 50 hours with no row at all
    values.iloc[3000] = -2.0
    values.iloc[3001] = 150.0
    out = chk.summarise(values)
    assert out["window_hours"] == 8016 and out["hours_with_value"] == 8016 - 30 - 10 - 50
    assert out["longest_gap_hours"] == 50 and out["gaps_of_24h_or_more"] == 2 and out["hours_in_those_gaps"] == 80
    assert out["negative_values"] == 1 and out["values_above_100"] == 1 and out["rows_after_30_nov_not_used"] == 1


# ---------------------------------------------------------------- the download scripts' options

def test_download_defaults_are_the_original_behaviour():
    ukair, epa, eea = download_ukair.parse_args([]), download_epa.parse_args([]), download_eea.parse_args([])
    assert ukair.years == list(range(2018, 2026)) and ukair.out == RAW_DIR and not ukair.exclude_held_out
    assert epa.start is None and epa.end == date(2025, 12, 31) and epa.out == RAW_DIR and not epa.exclude_held_out
    assert eea.dataset == "verified" and download_eea.DATASETS[eea.dataset] == 2 and eea.out == RAW_DIR
    assert inspect.signature(download_eea.list_file_urls).parameters["dataset"].default == 2


def test_download_scripts_carry_no_personal_contact_address():
    for module in (download_epa, download_ukair, download_source_metadata):
        assert "@" not in module.USER_AGENT and "https://github.com/" in module.USER_AGENT


def test_new_data_is_refused_inside_raw_data_only(tmp_path):
    for inside in (RAW_DIR, RAW_DIR / "eea", RAW_DIR / "epa" / "cork"):
        with pytest.raises(SystemExit):
            refuse_new_data_in_raw_data(inside, True)
        refuse_new_data_in_raw_data(inside, False)                          # the 2018-2025 downloads are allowed there
    refuse_new_data_in_raw_data(tmp_path, True)
    refuse_new_data_in_raw_data(RAW_DIR.parent / "raw_data_m4" / "snapshot", True)   # a sibling folder, not inside raw_data/


def test_each_download_script_stops_before_any_request_when_asked_for_new_data_into_raw_data(monkeypatch):
    def no_request(*args, **kwargs):
        raise AssertionError("a network request was made")
    for name in ("get", "post", "request"):
        monkeypatch.setattr(requests, name, no_request)
    with pytest.raises(SystemExit):
        download_ukair.main(["--years", "2026"])
    with pytest.raises(SystemExit):
        download_epa.main(["--end", "2026-11-30"])
    with pytest.raises(SystemExit):
        download_eea.main(["--dataset", "up-to-date"])


def recorded_destinations(monkeypatch, module, function, argv):
    """Run module.main(argv) with the download function replaced by a recorder; returns the destination paths."""
    seen = []
    monkeypatch.setattr(module, function, lambda *args: seen.append(args[-1]) or "saved")
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    module.main(argv)
    return seen


def test_ukair_years_out_and_held_out_options(monkeypatch, tmp_path):
    seen = recorded_destinations(monkeypatch, download_ukair, "download_station_year",
                                 ["--years", "2026", "--exclude-held-out", "--out", str(tmp_path)])
    assert seen == [tmp_path / "uk_air" / "belfast" / "BEL2_2026.RData"]       # the other three UK stations are held out
    seen = recorded_destinations(monkeypatch, download_ukair, "download_station_year", ["--years", "2026", "--out", str(tmp_path)])
    assert len(seen) == 4


def test_epa_start_end_and_out_options(monkeypatch, tmp_path):
    seen = recorded_destinations(monkeypatch, download_epa, "download_window",
                                 ["--start", "2026-01-01", "--end", "2026-11-30", "--exclude-held-out", "--out", str(tmp_path)])
    names = sorted(path.relative_to(tmp_path).as_posix() for path in seen)
    assert len(names) == 12                                                    # six stations, two windows each
    assert "epa/cork/cork010126-020726.csv" in names and "epa/cork/cork030726-301126.csv" in names


def test_epa_start_after_end_is_an_error(monkeypatch):
    monkeypatch.setattr(download_epa, "download_window", lambda *args: pytest.fail("a download was attempted"))
    with pytest.raises(SystemExit) as stopped:
        download_epa.main(["--start", "2026-12-01", "--end", "2026-11-30", "--out", "raw_data_m4/none"])
    assert stopped.value.code == 2
    assert download_epa.parse_args(["--start", "2026-11-30", "--end", "2026-11-30"]).start == date(2026, 11, 30)   # equal days are fine


def test_eea_dataset_out_and_held_out_options(monkeypatch, tmp_path):
    asked, saved = [], []
    listing = ["https://example.invalid/SPO-DK0034A_06001_104.parquet", "https://example.invalid/SPO-FR04002_06001_1.parquet"]
    monkeypatch.setattr(download_eea, "list_file_urls", lambda countries, dataset=2: asked.append(dataset) or listing)
    monkeypatch.setattr(download_eea, "request_with_retries", lambda method, url, **kw: type("Response", (), {"content": b"x"})())
    monkeypatch.setattr(download_eea, "is_hourly", lambda content: True)
    monkeypatch.setattr(download_eea, "save_file", lambda content, dest: saved.append(dest))
    monkeypatch.setattr(download_eea.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit):     # the other stations are not in this made-up list, which the script reports and stops on
        download_eea.main(["--dataset", "up-to-date", "--exclude-held-out", "--out", str(tmp_path)])
    assert asked == [1]
    assert saved == [tmp_path / "eea" / "copenhagen" / "SPO-DK0034A_06001_104.parquet"]   # the Paris file is held out
