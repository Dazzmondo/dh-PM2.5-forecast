"""
The decision rules of the Milestone 4 retraining pipeline, as plain functions (no files are read or written here).

Every number below was fixed BEFORE the retrained model was built and before either model was scored on 2026:
  trigger     at least 12 months of new labelled data after the champion's training cutoff, with at least 10 of the 12 development
              stations having 75% or more valid 3-hour blocks over that period
  gate        the upper end of the two-sided 95% interval of MAE(new) - MAE(champion) on the 2026 rows must be below 1% of the
              champion's MAE; the intervals resample whole calendar weeks (all stations together), so the several stations observed in
              one week, which share weather, are never split
  flag        a station whose MAE is more than 3% worse than the champion's needs a written reason (a flag, not a veto); stations with
              under 75% valid blocks are listed but not checked against the flag
The margin and the station flag were informed by checks on 2024 data (the M3 development year), not on 2025 or 2026.

Requires: pip install pandas numpy
"""
import numpy as np
import pandas as pd

TRIGGER_MONTHS = 12
TRIGGER_STATIONS = 10
COVERAGE_MIN = 0.75
MARGIN = 0.01             # of the champion's MAE
STATION_FLAG = 0.03       # share worse than the champion
RESAMPLES = 10_000
CONFIDENCE = 0.95
SEED = 0


def trigger_check(blocks: pd.DataFrame, stations: list, start: pd.Timestamp, end: pd.Timestamp, champion_cutoff: pd.Timestamp) -> dict:
    """Is there enough new labelled data? `blocks`: station_id, block_start_utc, pm25_3h_mean (NaN where the 2-of-3 rule failed).

    The new period is [start, end); it must begin on or after the champion's training cutoff and span at least TRIGGER_MONTHS months.
    A station's coverage is its valid blocks over all the 3-hour blocks of the period.
    """
    in_period = blocks[(blocks["block_start_utc"] >= start) & (blocks["block_start_utc"] < end) & blocks["station_id"].isin(stations)]
    expected = int((end - start) / pd.Timedelta(hours=3))
    valid = in_period.groupby("station_id")["pm25_3h_mean"].count().reindex(stations, fill_value=0)
    share = (valid / expected).round(4)
    months_ok = start + pd.DateOffset(months=TRIGGER_MONTHS) <= end
    after_cutoff = start >= champion_cutoff
    covered = int((share >= COVERAGE_MIN).sum())
    return {"start": str(start), "end": str(end), "champion_cutoff": str(champion_cutoff), "months_ok": bool(months_ok),
            "after_cutoff": bool(after_cutoff), "stations_with_enough_coverage": covered,
            "coverage_by_station": {k: float(v) for k, v in share.items()},
            "triggered": bool(months_ok and after_cutoff and covered >= TRIGGER_STATIONS)}


def week_ids(times: pd.Series) -> np.ndarray:
    """Calendar-week number (weeks start on Monday) of each timestamp, as a small integer."""
    days = (times.dt.tz_convert("UTC").dt.normalize() - pd.Timestamp("2018-01-01", tz="UTC")).dt.days   # 2018-01-01 was a Monday
    return (days // 7).to_numpy()


def weekly_bootstrap(times: pd.Series, abs_new: np.ndarray, abs_old: np.ndarray) -> dict:
    """Interval of MAE(new) - MAE(old), resampling whole calendar weeks with replacement (the same weeks for both models)."""
    weeks = week_ids(times)
    _, inverse = np.unique(weeks, return_inverse=True)
    n = np.bincount(inverse).astype(float)
    new_sum = np.bincount(inverse, weights=abs_new)
    old_sum = np.bincount(inverse, weights=abs_old)
    pick = np.random.default_rng(SEED).integers(0, len(n), size=(RESAMPLES, len(n)))
    diff = (new_sum[pick].sum(axis=1) - old_sum[pick].sum(axis=1)) / n[pick].sum(axis=1)
    low, high = np.percentile(diff, [(1 - CONFIDENCE) / 2 * 100, (1 + CONFIDENCE) / 2 * 100])
    return {"weeks": int(len(n)), "diff_mae": float(abs_new.mean() - abs_old.mean()), "lower": float(low), "upper": float(high)}


def by_group(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    """MAE and RMSE of the champion, the candidate and persistence per group. `frame` needs: y, champion, candidate, persistence."""
    rows = []
    for key, g in frame.groupby(group):
        row = {group: key, "rows": len(g)}
        for name in ("champion", "candidate", "persistence"):
            err = g[name] - g["y"]
            row[f"mae_{name}"] = float(err.abs().mean())
            row[f"rmse_{name}"] = float(np.sqrt((err ** 2).mean()))
        row["candidate_vs_champion_pct"] = 100 * (row["mae_candidate"] / row["mae_champion"] - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def station_flags(by_station: pd.DataFrame, coverage: dict) -> pd.DataFrame:
    """Add `coverage`, `checked` (coverage at least COVERAGE_MIN) and `flagged` (checked and more than STATION_FLAG worse)."""
    out = by_station.copy()
    out["coverage"] = out["station_id"].map(coverage)
    out["checked"] = out["coverage"] >= COVERAGE_MIN
    out["flagged"] = out["checked"] & (out["candidate_vs_champion_pct"] > 100 * STATION_FLAG)
    return out


def evaluate_gate(frame: pd.DataFrame, interval: dict, integrity: dict) -> dict:
    """The hard requirements and the recommendation.

    frame: y, champion, candidate, persistence per 2026 row. interval: from weekly_bootstrap. integrity: (passed, detail) pairs for the
    bundle hash, finite forecasts, service parity and the container latency (decided elsewhere); passed is None when a check could not
    be measured (for example no Docker): it is then neither a pass nor a failure, and no recommendation is made. Returns the checks
    and the recommendation.
    """
    mae = {name: float((frame[name] - frame["y"]).abs().mean()) for name in ("champion", "candidate", "persistence")}
    limit = MARGIN * mae["champion"]
    checks = {
        "non_inferiority": {"passed": bool(interval["upper"] < limit),
                            "detail": f"upper end of the 95% interval {interval['upper']:.4f} ug/m3 vs limit {limit:.4f} (1% of the champion's MAE)"},
        "beats_persistence": {"passed": bool(mae["candidate"] < mae["persistence"]),
                              "detail": f"MAE {mae['candidate']:.4f} vs persistence {mae['persistence']:.4f}"}}
    for name, (passed, detail) in integrity.items():
        checks[name] = {"passed": None if passed is None else bool(passed), "detail": detail}
    failed = [k for k, v in checks.items() if v["passed"] is False]
    not_measured = [k for k, v in checks.items() if v["passed"] is None]
    if failed:
        recommendation = "KEEP the champion (failed: " + ", ".join(failed) + ")"
    elif not_measured:
        recommendation = "NO RECOMMENDATION: not measured: " + ", ".join(not_measured)
    else:
        recommendation = "PROMOTE the candidate"
    return {"mae": mae, "limit": limit, "checks": checks, "failed": failed, "not_measured": not_measured,
            "recommendation": recommendation}
