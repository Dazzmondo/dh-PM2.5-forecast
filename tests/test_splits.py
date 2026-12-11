"""Split labels: held-out stations never reach train/dev/test/future_update, and periods never straddle."""
import pandas as pd

from create_splits import HELD_OUT_STATIONS, assign_splits

HELD = sorted(HELD_OUT_STATIONS)[0]


def label(station, block_start, train_start_year=2018):
    """Split label of one made-up row whose target block is 6 hours after the input block start."""
    start = pd.Timestamp(block_start, tz="UTC")
    df = pd.DataFrame({"station_id": [station], "block_start_utc": [start],
                       "target_block_start_utc": [start + pd.Timedelta(hours=6)]})
    return assign_splits(df, pd.Series([train_start_year], index=df.index)).iloc[0]


def test_ordinary_periods():
    assert label("S1", "2021-06-01 00:00") == "train"
    assert label("S1", "2024-06-01 00:00") == "dev"
    assert label("S1", "2025-06-01 00:00") == "test"
    assert label("S1", "2026-06-01 00:00") == "future_update"


def test_held_out_station_2025_is_held_out_test():
    assert label(HELD, "2025-06-01 00:00") == "held_out_test"


def test_held_out_station_is_excluded_in_every_other_year_including_2026():
    for when in ["2019-06-01 00:00", "2023-06-01 00:00", "2024-06-01 00:00", "2026-06-01 00:00"]:
        assert label(HELD, when) == "excluded", when


def test_every_held_out_station_is_kept_out_of_training_and_retraining():
    for station in HELD_OUT_STATIONS:
        for year in range(2018, 2027):
            assert label(station, f"{year}-06-01 00:00") in {"excluded", "held_out_test"}


def test_rows_straddling_a_boundary_are_excluded():
    assert label("S1", "2023-12-31 21:00") == "excluded"   # input 2023 (train), target 2024 (dev)
    assert label("S1", "2024-12-31 21:00") == "excluded"   # dev -> test
    assert label("S1", "2025-12-31 21:00") == "excluded"   # test -> 2026
    assert label("S1", "2023-12-31 15:00") == "train"      # the target 2023-12-31 21:00 is still 2023


def test_new_year_inside_the_training_period_is_not_a_boundary():
    assert label("S1", "2020-12-31 21:00") == "train"


def test_no_training_row_has_a_target_after_2023():
    starts = pd.date_range("2022-01-01", "2024-02-01", freq="3h", tz="UTC")
    df = pd.DataFrame({"station_id": "S1", "block_start_utc": starts,
                       "target_block_start_utc": starts + pd.Timedelta(hours=6)})
    split = assign_splits(df, pd.Series(2018, index=df.index))
    assert df.loc[split == "train", "target_block_start_utc"].max() < pd.Timestamp("2024-01-01", tz="UTC")


def test_a_station_starts_training_in_its_own_first_year():
    assert label("S1", "2021-06-01 00:00", train_start_year=2022) == "excluded"
    assert label("S1", "2022-06-01 00:00", train_start_year=2022) == "train"
