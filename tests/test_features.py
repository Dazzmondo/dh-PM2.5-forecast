"""Features and target: lags, rolling statistics, the 6-hour target, gaps and causality."""
import numpy as np
import pandas as pd
import pytest

from feature_extraction import ROLLING_WINDOW_BLOCKS, add_lag_rolling_and_target, ensure_full_grid


def series(values, station="S1", start="2024-03-01 00:00"):
    """A made-up 3-hour block table for one station; None means a block with no mean."""
    idx = pd.date_range(start, periods=len(values), freq="3h", tz="UTC")
    return pd.DataFrame({"station_id": station, "block_start_utc": idx,
                         "pm25_3h_mean": [np.nan if v is None else float(v) for v in values]})


def built(values, **kw):
    """Run the pipeline's own feature function on a made-up series."""
    return add_lag_rolling_and_target(series(values, **kw)).reset_index(drop=True)


def test_lags_are_the_earlier_blocks():
    out = built(range(10, 20))
    row = out.iloc[5]
    assert (row.pm25_current, row.pm25_lag_1, row.pm25_lag_2, row.pm25_lag_3) == (15, 14, 13, 12)


def test_target_is_two_blocks_later_and_six_hours_after_the_input_start():
    out = built(range(10, 20))
    assert out.iloc[3].target_pm25 == 15
    assert out.iloc[3].target_block_start_utc - out.iloc[3].block_start_utc == pd.Timedelta(hours=6)
    assert np.isnan(out.iloc[-1].target_pm25) and np.isnan(out.iloc[-2].target_pm25)


def test_rolling_mean_and_std_use_the_last_eight_blocks_including_the_current_one():
    values = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
    out = built(values)
    window = values[2:10]
    assert out.iloc[9].pm25_rolling_mean == pytest.approx(np.mean(window))
    assert out.iloc[9].pm25_rolling_std == pytest.approx(np.std(window, ddof=1))   # sample std (ddof=1)
    assert ROLLING_WINDOW_BLOCKS == 8


def test_rolling_needs_all_eight_blocks():
    out = built([1, 2, 3, 4, 5, 6, None, 8, 9, 10])
    assert out["pm25_rolling_mean"].iloc[7:9].isna().all()   # windows still containing the missing block
    assert out["pm25_rolling_mean"].iloc[:7].isna().all()    # fewer than eight blocks so far


def test_features_are_causal_a_future_value_never_changes_an_earlier_row():
    base = [5, 7, 6, 8, 9, 7, 6, 5, 4, 6, 8, 9]
    changed = base[:-3] + [100, 200, 300]
    a, b = built(base), built(changed)
    inputs = ["pm25_current", "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_rolling_mean", "pm25_rolling_std"]
    # rows up to index 8 have inputs that end at or before block 8; the changed values start at block 9
    pd.testing.assert_frame_equal(a.loc[:8, inputs], b.loc[:8, inputs])


def test_a_station_never_borrows_from_another_station():
    two = pd.concat([series(range(1, 11), station="A"), series(range(101, 111), station="B")], ignore_index=True)
    out = add_lag_rolling_and_target(two).reset_index(drop=True)
    first_b = out[out.station_id == "B"].iloc[0]
    assert np.isnan(first_b.pm25_lag_1)   # not station A's last block


def test_full_grid_adds_the_missing_blocks_so_a_shift_is_exactly_one_block():
    df = series(range(10))
    df = df.drop(index=[4, 5]).reset_index(drop=True)             # two blocks vanish from the table
    for col in ["city", "country", "timezone", "latitude", "longitude"]:
        df[col] = "x" if col in ("city", "country", "timezone") else 1.0
    grid = ensure_full_grid(df)
    assert len(grid) == 10
    assert grid["pm25_3h_mean"].isna().sum() == 2
    out = add_lag_rolling_and_target(grid).reset_index(drop=True)
    assert np.isnan(out.iloc[6].pm25_lag_1) and np.isnan(out.iloc[6].pm25_lag_2)
