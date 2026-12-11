"""The 3-hour aggregation: fixed UTC windows and the 2-of-3 valid-hours rule."""
import numpy as np
import pandas as pd

from aggregate_to_3hour import aggregate_station


def hourly(values, start="2024-03-01 00:00"):
    """A made-up hourly series (UTC) from a list of values; None means a missing hour."""
    idx = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"timestamp_utc": idx, "pm25": [np.nan if v is None else v for v in values]})


def test_full_block_is_the_mean_and_is_labelled_by_its_start():
    out = aggregate_station(hourly([1, 2, 3, 4, 5, 6]))
    assert list(out["block_start_utc"]) == [pd.Timestamp("2024-03-01 00:00", tz="UTC"),
                                            pd.Timestamp("2024-03-01 03:00", tz="UTC")]
    assert list(out["pm25_3h_mean"]) == [2.0, 5.0]
    assert list(out["valid_hours"]) == [3, 3]


def test_two_of_three_valid_hours_is_enough():
    out = aggregate_station(hourly([4, None, 6]))
    assert out["pm25_3h_mean"].iloc[0] == 5.0
    assert out["valid_hours"].iloc[0] == 2


def test_one_valid_hour_gives_no_mean_and_nothing_is_filled():
    out = aggregate_station(hourly([4, None, None]))
    assert np.isnan(out["pm25_3h_mean"].iloc[0])
    assert out["valid_hours"].iloc[0] == 1


def test_windows_follow_utc_boundaries_not_the_data_start():
    # the series starts at 01:00, so the first block holds only the hours 01:00 and 02:00
    out = aggregate_station(hourly([10, 20, 30, 40, 50, 60], start="2024-03-01 01:00"))
    assert out["block_start_utc"].iloc[0] == pd.Timestamp("2024-03-01 00:00", tz="UTC")
    assert out["valid_hours"].iloc[0] == 2
    assert out["pm25_3h_mean"].iloc[0] == 15.0
    assert out["pm25_3h_mean"].iloc[1] == 40.0   # hours 03, 04, 05


def test_negative_values_are_kept():
    out = aggregate_station(hourly([-2, -4, -6]))
    assert out["pm25_3h_mean"].iloc[0] == -4.0
