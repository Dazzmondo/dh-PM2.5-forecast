"""The retraining decision rules (made-up numbers)."""
import numpy as np
import pandas as pd

import m4_gate as gate

START, END = pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
CUTOFF = pd.Timestamp("2024-01-01", tz="UTC")


def blocks(valid_share: dict, start=START, end=END):
    """Block table where each station has the given share of valid blocks (the rest NaN)."""
    idx = pd.date_range(start, end, freq="3h", inclusive="left", tz="UTC")
    frames = []
    for sid, share in valid_share.items():
        valid = np.arange(len(idx)) < int(share * len(idx))
        frames.append(pd.DataFrame({"station_id": sid, "block_start_utc": idx, "pm25_3h_mean": np.where(valid, 5.0, np.nan)}))
    return pd.concat(frames, ignore_index=True)


def test_trigger_needs_a_year_after_the_cutoff_and_ten_covered_stations():
    ids = [f"S{i}" for i in range(12)]
    ok = gate.trigger_check(blocks({s: 0.9 for s in ids}), ids, START, END, CUTOFF)
    assert ok["triggered"] and ok["stations_with_enough_coverage"] == 12
    nine = {s: (0.9 if i < 9 else 0.5) for i, s in enumerate(ids)}
    assert not gate.trigger_check(blocks(nine), ids, START, END, CUTOFF)["triggered"]
    ten = {s: (0.9 if i < 10 else 0.5) for i, s in enumerate(ids)}
    assert gate.trigger_check(blocks(ten), ids, START, END, CUTOFF)["triggered"]


def test_trigger_not_met_by_six_months_or_by_data_before_the_cutoff():
    ids = [f"S{i}" for i in range(12)]
    half_end = pd.Timestamp("2024-07-01", tz="UTC")
    assert not gate.trigger_check(blocks({s: 0.9 for s in ids}, START, half_end), ids, START, half_end, CUTOFF)["triggered"]
    before = pd.Timestamp("2023-01-01", tz="UTC")
    assert not gate.trigger_check(blocks({s: 0.9 for s in ids}, before, START), ids, before, START, CUTOFF)["triggered"]


def test_weeks_start_on_monday():
    t = pd.Series(pd.to_datetime(["2026-03-01 12:00", "2026-03-02 00:00", "2026-03-08 23:00", "2026-03-09 00:00"], utc=True))
    ids = gate.week_ids(t)
    assert ids[0] != ids[1] and ids[1] == ids[2] and ids[2] != ids[3]   # Sunday 1 Mar | Monday 2 - Sunday 8 | Monday 9


def make_errors(shift, n=4000, seed=0):
    """Made-up absolute errors of two models over about 40 weeks; the new model's are `shift` smaller on average."""
    rng = np.random.default_rng(seed)
    times = pd.Series(pd.date_range("2026-01-05", periods=n, freq="1h", tz="UTC"))
    old = rng.gamma(2, 1.5, n)
    return times, old - shift + rng.normal(0, 0.05, n), old


def test_bootstrap_interval_is_reproducible_and_brackets_a_known_difference():
    times, new, old = make_errors(0.3)
    a, b = gate.weekly_bootstrap(times, new, old), gate.weekly_bootstrap(times, new, old)
    assert a == b                                                   # fixed seed
    assert a["lower"] < a["diff_mae"] < a["upper"]
    assert a["upper"] < -0.2                                        # the new model is clearly better
    same = gate.weekly_bootstrap(times, old, old)
    assert same["diff_mae"] == 0 and same["lower"] == 0 and same["upper"] == 0


def frame_for(shift):
    """A scored frame: truth, champion, candidate (error scaled), persistence."""
    n = 2000
    rng = np.random.default_rng(1)
    y = rng.gamma(3, 3, n)
    champion = y + rng.normal(0, 3, n)
    candidate = y + (champion - y) * (1 + shift)
    return pd.DataFrame({"y": y, "champion": champion, "candidate": candidate, "persistence": y + rng.normal(0, 6, n)})


GOOD = {"bundle_hash": (True, "ok"), "finite": (True, "ok"), "service_parity": (True, "ok"), "latency": (True, "ok")}


def test_gate_promotes_a_better_model_and_keeps_a_worse_one():
    times = pd.Series(pd.date_range("2026-01-05", periods=2000, freq="1h", tz="UTC"))
    for shift, expected in ((-0.1, True), (0.05, False)):
        frame = frame_for(shift)
        interval = gate.weekly_bootstrap(times, (frame.candidate - frame.y).abs().to_numpy(), (frame.champion - frame.y).abs().to_numpy())
        result = gate.evaluate_gate(frame, interval, GOOD)
        assert (not result["failed"]) is expected, result


def test_gate_fails_on_any_integrity_problem():
    times = pd.Series(pd.date_range("2026-01-05", periods=2000, freq="1h", tz="UTC"))
    frame = frame_for(-0.1)
    interval = gate.weekly_bootstrap(times, (frame.candidate - frame.y).abs().to_numpy(), (frame.champion - frame.y).abs().to_numpy())
    result = gate.evaluate_gate(frame, interval, {**GOOD, "latency": (False, "p95 130 ms")})
    assert result["failed"] == ["latency"] and result["recommendation"].startswith("KEEP")


def test_a_check_that_could_not_be_measured_gives_no_recommendation():
    times = pd.Series(pd.date_range("2026-01-05", periods=2000, freq="1h", tz="UTC"))
    frame = frame_for(-0.1)
    interval = gate.weekly_bootstrap(times, (frame.candidate - frame.y).abs().to_numpy(), (frame.champion - frame.y).abs().to_numpy())
    result = gate.evaluate_gate(frame, interval, {**GOOD, "latency": (None, "Docker could not be used")})
    assert result["failed"] == [] and result["not_measured"] == ["latency"]
    assert result["recommendation"].startswith("NO RECOMMENDATION")
    failed = gate.evaluate_gate(frame, interval, {**GOOD, "latency": (None, "x"), "finite": (False, "nan")})
    assert failed["recommendation"].startswith("KEEP")              # a real failure still decides


def test_station_flag_needs_three_percent_and_enough_coverage():
    table = pd.DataFrame({"station_id": ["A", "B", "C", "D"], "candidate_vs_champion_pct": [2.9, 3.1, 10.0, -5.0]})
    out = gate.station_flags(table, {"A": 0.9, "B": 0.9, "C": 0.6, "D": 0.9})
    assert list(out["flagged"]) == [False, True, False, False]      # C is under 75% coverage: listed, not checked
    assert list(out["checked"]) == [True, True, False, True]
