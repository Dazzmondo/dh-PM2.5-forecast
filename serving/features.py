"""
Model inputs for the service, from eight 3-hour PM2.5 blocks. NumPy and the standard library only.

This is a SEPARATE implementation of the pipeline's feature definition (src/feature_extraction.py, src/fit_scalers.py): the
service must not import the pipeline's code, so that the parity tests (tests/test_serving.py, src/m4_parity_check.py) compare two
independent calculations. The definition, for the block that has just finished (the origin block, t) and the seven before it:

  pm25_current = block t;  pm25_lag_1..3 = blocks t-1..t-3
  pm25_rolling_mean / pm25_rolling_std = mean / sample std (ddof=1) of the 8 blocks t-7..t
  hour_sin / hour_cos   = sin/cos(2 pi h / 24), h = LOCAL clock hour at the block MIDPOINT (start + 1.5 h, wall-clock)
  month_sin / month_cos = sin/cos(2 pi (m - 1) / 12), m = LOCAL month of the block START

Local time is the station's own IANA time zone (Europe/Dublin, Europe/Athens, ...), so the daylight-saving shift is handled the
same way as in training.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

N_BLOCKS = 8                    # blocks in a request: t-7 ... t
BLOCK_HOURS = 3
HORIZON_BLOCKS = 2              # the target block is two blocks after the origin block (6 h after its start)
FEATURE_NAMES = ["pm25_current", "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_rolling_mean", "pm25_rolling_std",
                 "hour_sin", "hour_cos", "month_sin", "month_cos"]

_ZONES = {}   # time-zone name -> ZoneInfo, so each zone is built once


def _zone(name: str) -> ZoneInfo:
    """The ZoneInfo for an IANA name (cached)."""
    if name not in _ZONES:
        _ZONES[name] = ZoneInfo(name)
    return _ZONES[name]


def local_time_parts(origin_start_utc: datetime, timezone: str) -> tuple:
    """(local hour at the block midpoint as a fraction, local month of the block start) for an origin block start (aware, UTC)."""
    local_start = origin_start_utc.astimezone(_zone(timezone)).replace(tzinfo=None)   # wall-clock time, like the pipeline's local_timestamp
    midpoint = local_start + timedelta(hours=BLOCK_HOURS / 2)                          # wall-clock addition, as in fit_scalers.py
    return midpoint.hour + midpoint.minute / 60, local_start.month


def build_features(values, origin_starts: list, timezones: list):
    """Feature matrix (a NumPy array: n rows, 10 columns in FEATURE_NAMES order).

    values: n x 8 PM2.5 block means, oldest first, the last column being the origin block. origin_starts: the n origin block starts
    (aware datetimes, UTC). timezones: the n IANA time-zone names.
    """
    import numpy as np   # imported here so the deploy script, which only needs FEATURE_NAMES, runs without NumPy on the VM
    v = np.asarray(values, dtype=float)
    if v.ndim != 2 or v.shape[1] != N_BLOCKS:
        raise ValueError(f"expected an n x {N_BLOCKS} array of block means, got shape {v.shape}")
    parts = [local_time_parts(start, tz) for start, tz in zip(origin_starts, timezones)]
    hour = np.array([p[0] for p in parts])
    month = np.array([p[1] for p in parts])
    return np.column_stack([
        v[:, -1], v[:, -2], v[:, -3], v[:, -4],
        v.mean(axis=1), v.std(axis=1, ddof=1),
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)])
