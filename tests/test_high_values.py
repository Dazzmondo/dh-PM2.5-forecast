"""The above-500 rule: kept only if sustained AND corroborated; the audit file is redirected to a temp folder."""
import pandas as pd

import canonicalize_raw_data as canon


def table(rows):
    """Made-up hourly table from (station, city, country, hour offset, value) rows."""
    base = pd.Timestamp("2024-06-01 00:00", tz="UTC")
    return pd.DataFrame([{"station_id": s, "city": c, "country": k, "timestamp_utc": base + pd.Timedelta(hours=h), "pm25": v}
                         for s, c, k, h, v in rows])


def history(station, city, country):
    """Eighty quiet hours (value 10) before the event, so the station has a median."""
    return [(station, city, country, h, 10.0) for h in range(-80, -10)]


def run(df, tmp_path, monkeypatch):
    monkeypatch.setattr(canon, "AUDIT_PATH", tmp_path / "audit.csv")
    return canon.handle_high_values(df)


def test_isolated_spike_is_set_to_missing(tmp_path, monkeypatch):
    rows = history("A", "X", "C") + [("A", "X", "C", h, 20.0) for h in range(-10, 10)] + [("A", "X", "C", 0, 900.0)]
    df = table(rows).drop_duplicates(["station_id", "timestamp_utc"], keep="last").reset_index(drop=True)
    out = run(df, tmp_path, monkeypatch)
    assert out.pm25.isna().sum() == 1 and out.pm25.max() < 500


def test_sustained_and_corroborated_value_is_kept(tmp_path, monkeypatch):
    rows = history("A", "X", "C") + history("B", "X", "C")
    rows += [("A", "X", "C", h, 150.0) for h in range(-3, 4) if h != 0] + [("A", "X", "C", 0, 900.0)]
    rows += [("B", "X", "C", h, 400.0) for h in range(-3, 4)]
    out = run(table(rows), tmp_path, monkeypatch)
    assert (out.pm25 == 900.0).sum() == 1


def test_sustained_but_uncorroborated_value_is_set_to_missing(tmp_path, monkeypatch):
    rows = history("A", "X", "C") + history("B", "X", "C")
    rows += [("A", "X", "C", h, 150.0) for h in range(-3, 4) if h != 0] + [("A", "X", "C", 0, 900.0)]
    rows += [("B", "X", "C", h, 12.0) for h in range(-3, 4)]
    out = run(table(rows), tmp_path, monkeypatch)
    assert (out.pm25 == 900.0).sum() == 0


def test_the_rule_needs_history_before_2025_to_set_the_corroboration_threshold(tmp_path, monkeypatch):
    """Cleaning a 2026-only file would silently drop every high value: history must be cleaned together with it."""
    rows = [("A", "Y", "D", h, 150.0) for h in range(-3, 4) if h != 0] + [("A", "Y", "D", 0, 900.0)]
    rows += [("B", "Y", "D", h, 400.0) for h in range(-3, 4)]
    df = table(rows)
    df["timestamp_utc"] = df["timestamp_utc"] + pd.DateOffset(years=2)   # 2026: no station median exists
    out = run(df.copy(), tmp_path, monkeypatch)
    assert (out.pm25 == 900.0).sum() == 0   # dropped for lack of history; the M4 code must avoid this case
