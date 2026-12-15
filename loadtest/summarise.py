"""
Combine the Locust output of the load test into the tables and the figure for the report.

USAGE:  python loadtest/summarise.py [raw_folder] [--out reports/m4/loadtest] [--figure docs/images/m4_loadtest_single_run.png]
        raw_folder (default processed_data/m4/loadtest) holds one <model>_w<workers>_<kind>_u<users>_stats.csv per run.

OUTPUT: results.csv    one row per run: requests, failures, throughput, latency percentiles, the Little's law ratio
                       (throughput x mean latency / users; near 1 in a closed loop) and the throughput change from the level before
        capacity.csv   per model, workers and request kind: the highest throughput with p95 under 100 ms (and under 300 ms)
                       among the runs with no failure
        the figure     p95 latency and throughput against users, v4 only

REPEATED RUNS:  python loadtest/summarise.py --repeats [raw_folder] [--out reports/m4/loadtest_repeat] [--figure ...]
        raw_folder (default processed_data/m4/loadtest_repeat) is what run_tests.sh writes. Each part is read if it is there:
        session1/closed/r*/   results.csv (every run), summary.csv (median, lowest and highest of the repeats), capacity.csv
                              (highest median throughput with median p95 under the target and no failure in any repeat), the figure
        session1/open/r*/     open_loop.csv (every run), open_loop_summary.csv
        session2/lb/r*/vm*/   lb_results.csv, lb_summary.csv, lb_capacity.csv, and each VM's share of the requests (lb_share.csv)
        session2/failover/    failover.csv (one row per run), failover_timeline.csv (requests, failures and p95 for each second)

Requires: pandas, matplotlib
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))   # the project's plot style and colours
from analysis_helpers import AQUA, BLUE, INK_SECONDARY, ORANGE, get_pyplot   # noqa: E402

NAME = re.compile(r"^(?P<model>v\d+)_w(?P<workers>\d+)_(?P<kind>single|batch)_u(?P<users>\d+)_stats\.csv$")
TARGETS_MS = (100, 300)                           # the latency target, and the second capacity row of the design
KIND_LABELS = {"single": "one station", "batch": "17 stations"}
COLOURS = {1: BLUE, 2: ORANGE, 4: AQUA, 8: "#eda100"}   # by number of workers


def read_run(path: Path) -> dict:
    """One row for a run, from Locust's *_stats.csv (the Aggregated line)."""
    m = NAME.match(path.name)
    stats = pd.read_csv(path)
    total = stats[stats["Name"] == "Aggregated"].iloc[0]
    users = int(m["users"])
    throughput, mean_ms = float(total["Requests/s"]), float(total["Average Response Time"])
    return {"model": m["model"], "workers": int(m["workers"]), "kind": m["kind"], "users": users,
            "requests": int(total["Request Count"]), "failures": int(total["Failure Count"]),
            "throughput_rps": round(throughput, 1), "mean_ms": round(mean_ms, 2),
            "p50_ms": float(total["50%"]), "p95_ms": float(total["95%"]), "p99_ms": float(total["99%"]),
            "littles_law_ratio": round(throughput * mean_ms / 1000 / users, 3)}


def capacity(results: pd.DataFrame) -> pd.DataFrame:
    """For each model, workers and kind: the best run that meets each latency target with no failure."""
    rows = []
    for key, group in results.groupby(["model", "workers", "kind"]):
        for target in TARGETS_MS:
            good = group[(group["failures"] == 0) & (group["p95_ms"] < target)]
            row = dict(zip(["model", "workers", "kind"], key), p95_target_ms=target)
            if len(good):
                best = good.loc[good["throughput_rps"].idxmax()]
                row.update(throughput_rps=best["throughput_rps"], users=int(best["users"]), p95_ms=best["p95_ms"])
            rows.append(row)
    return pd.DataFrame(rows).astype({"users": "Int64"})


def plot(results: pd.DataFrame, path: Path) -> None:
    """p95 latency and throughput against users for v4: one column per request kind, one line per number of workers."""
    plt = get_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    v4 = results[results["model"] == "v4"]
    users = sorted(v4["users"].unique())
    for column, kind in enumerate(["single", "batch"]):
        for workers, run in v4[v4["kind"] == kind].groupby("workers"):
            run = run.sort_values("users")
            label = f"{workers} worker" + ("s" if workers > 1 else "")
            for row, value in enumerate(["p95_ms", "throughput_rps"]):
                axes[row][column].plot(run["users"], run[value], marker="o", markersize=6, linewidth=2,
                                       color=COLOURS[workers], label=label)
                if f"{value}_min" in run:   # repeated runs: the band from the lowest to the highest repeat
                    axes[row][column].fill_between(run["users"], run[f"{value}_min"], run[f"{value}_max"],
                                                   color=COLOURS[workers], alpha=0.2, linewidth=0)
        axes[0][column].axhline(TARGETS_MS[0], color=INK_SECONDARY, linewidth=1, linestyle="--")
        axes[0][column].annotate("target 100 ms", (users[0], TARGETS_MS[0]), xytext=(0, 4), textcoords="offset points",
                                 color=INK_SECONDARY, fontsize=9)
        axes[0][column].set_title(f"{KIND_LABELS[kind]}: p95 latency (ms, log scale)")
        axes[0][column].set_yscale("log")
        axes[0][column].yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200, 500, 1000]))
        axes[0][column].yaxis.set_major_formatter(lambda value, _: f"{value:g}")   # plain milliseconds, not powers of ten
        axes[0][column].yaxis.set_minor_formatter(NullFormatter())
        axes[1][column].set_title(f"{KIND_LABELS[kind]}: throughput (requests/s)")
        axes[1][column].set_ylim(0, v4[v4["kind"] == kind]["throughput_rps"].max() * 1.1)   # room for the top marker
        axes[1][column].set_xlabel("concurrent users (log scale)")
        axes[1][column].set_xscale("log", base=2)
        axes[1][column].set_xticks(users, [str(u) for u in users])
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def read_runs(folder: Path, part: str) -> pd.DataFrame:
    """Every Locust run under folder/r<repeat>/[vm<n>/], with its repeat (and number of VMs) as columns."""
    rows = []
    for path in sorted(folder.rglob("*_stats.csv")):
        if not NAME.match(path.name):
            continue
        row = read_run(path)
        parts = path.relative_to(folder).parts
        row["repeat"] = int(parts[0].lstrip("r"))
        if part == "lb":
            row["vms"] = int(parts[1].lstrip("vm"))
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_repeats(results: pd.DataFrame, group: list) -> pd.DataFrame:
    """Median, lowest and highest over the repeats of each run. The median goes in the plain column name."""
    g = results.groupby(group)
    out = g.agg(repeats=("repeat", "count"), requests=("requests", "sum"), failures=("failures", "sum"),
                throughput_rps=("throughput_rps", "median"), throughput_rps_min=("throughput_rps", "min"),
                throughput_rps_max=("throughput_rps", "max"), p50_ms=("p50_ms", "median"), p95_ms=("p95_ms", "median"),
                p95_ms_min=("p95_ms", "min"), p95_ms_max=("p95_ms", "max"), p99_ms=("p99_ms", "median"),
                littles_law_ratio=("littles_law_ratio", "median"))
    return out.reset_index()


def read_open(folder: Path) -> pd.DataFrame:
    """One row for each open-loop (k6) run; the figures are of the measured phase only."""
    rows = []
    for path in sorted(folder.rglob("v4_w*_p*.json")):
        m = re.match(r"v4_w(\d+)_(single|batch)_p(\d+)\.json$", path.name)
        record = json.loads(path.read_text(encoding="utf-8"))
        data = record["metrics"]
        duration = data["http_req_duration{phase:measured}"]["values"]
        count = data["http_reqs{phase:measured}"]["values"]["count"]
        failed = data["http_req_failed{phase:measured}"]["values"]["passes"]   # k6 counts a failed request as a "pass" of this rate
        seconds = record["measure_s"]
        rows.append({"repeat": int(path.parent.name.lstrip("r")), "workers": int(m[1]), "kind": m[2], "percent_of_capacity": int(m[3]),
                     "requests": int(count), "throughput_rps": round(count / seconds, 1), "failures": int(failed),
                     "not_sent": int(data.get("dropped_iterations", {}).get("values", {}).get("count", 0)),
                     "p50_ms": round(duration["med"], 2), "p95_ms": round(duration["p(95)"], 2), "p99_ms": round(duration["p(99)"], 2)})
    return pd.DataFrame(rows)


def read_failover(folder: Path) -> tuple:
    """For each failover run: a summary row, and requests, failures and p95 for each second of the measured phase."""
    events = pd.read_csv(folder / "events.csv", parse_dates=["utc"])
    rows, timelines = [], []
    for path in sorted((folder / "failover").rglob("*.csv.gz")):
        repeat, case = int(path.parent.name.lstrip("r")), path.name.split(".")[0]
        data = pd.read_csv(path, usecols=["metric_name", "timestamp", "metric_value", "status", "extra_tags"], low_memory=False)
        data = data[(data["metric_name"] == "http_req_duration") & data["extra_tags"].fillna("").str.contains("phase=measured")]
        # a sample's time is when the request finished; requests are placed by when they were SENT, so that one which waited through an
        # outage before giving up is counted where the outage was (metric_value is the time the request took, in ms)
        finished = pd.to_datetime(data["timestamp"], unit="ms", utc=True)
        data = data.assign(utc=finished - pd.to_timedelta(data["metric_value"], unit="ms"), failed=data["status"].fillna(0) != 200)
        event = events[(events["repeat"] == repeat) & (events["case"] == case)].set_index("event")["utc"]
        stop, restore = event["stop_begin"], event["restore_begin"]
        start = data["utc"].min()
        kind, connections = case.split("_")   # e.g. kill_keep, swap_new
        record = json.loads((path.parent / f"{case}.json").read_text(encoding="utf-8"))["metrics"]
        row = {"repeat": repeat, "case": kind, "connections": connections, "requests": len(data), "failures": int(data["failed"].sum()),
               # requests k6 could not start because every client was still waiting (whole run, warm-up included)
               "not_sent": int(record.get("dropped_iterations", {}).get("values", {}).get("count", 0))}
        for name, begin, end in (("stop", stop, restore), ("restore", restore, data["utc"].max())):
            window = data[(data["utc"] >= begin) & (data["utc"] <= end) & data["failed"]]
            row[f"failures_after_{name}"] = len(window)
            row[f"seconds_to_last_failure_after_{name}"] = round((window["utc"].max() - begin).total_seconds(), 2) if len(window) else 0.0
        first = event.get("vm2_first_request")
        row["seconds_until_vm2_served_again"] = round((first - restore).total_seconds(), 2) if pd.notna(first) else None
        second = ((data["utc"] - start).dt.total_seconds()).astype(int)
        line = data.groupby(second).agg(requests=("failed", "size"), failures=("failed", "sum"),
                                        p95_ms=("metric_value", lambda v: round(v.quantile(0.95), 2)))
        row["highest_1s_p95_ms"] = float(line["p95_ms"].max())
        rows.append(row)
        timelines.append(line.rename_axis("second").reset_index().assign(repeat=repeat, case=kind, connections=connections,
                                                                          stop_at_s=round((stop - start).total_seconds(), 1),
                                                                          restore_at_s=round((restore - start).total_seconds(), 1)))
    return pd.DataFrame(rows), pd.concat(timelines, ignore_index=True) if timelines else pd.DataFrame()


def repeats(raw: Path, out: Path, figure: Path) -> None:
    """The tables (and the figure) of the repeated runs; each part is done if its raw files are there."""
    out.mkdir(parents=True, exist_ok=True)
    wrote = []

    def save(table: pd.DataFrame, name: str) -> None:
        table.to_csv(out / name, index=False)
        wrote.append(f"{name} ({len(table)} rows)")

    closed = raw / "session1" / "closed"
    if closed.exists():
        results = read_runs(closed, "closed").sort_values(["model", "workers", "kind", "users", "repeat"])
        save(results, "results.csv")
        summary = summarise_repeats(results, ["model", "workers", "kind", "users"])
        save(summary, "summary.csv")
        # capacity() takes the best run that has no failure; here a "run" is the median, with the failures of all repeats
        best = capacity(summary)
        save(best, "capacity.csv")
        plot(summary, figure)
        print(best.to_string(index=False))
    opened = raw / "session1" / "open"
    if opened.exists():
        results = read_open(opened).sort_values(["kind", "percent_of_capacity", "repeat"])
        save(results, "open_loop.csv")
        g = results.groupby(["workers", "kind", "percent_of_capacity"])
        save(g.agg(repeats=("repeat", "count"), throughput_rps=("throughput_rps", "median"), failures=("failures", "sum"),
                   not_sent=("not_sent", "sum"), p50_ms=("p50_ms", "median"), p95_ms=("p95_ms", "median"),
                   p95_ms_min=("p95_ms", "min"), p95_ms_max=("p95_ms", "max"), p99_ms=("p99_ms", "median")).reset_index(),
             "open_loop_summary.csv")
    balanced = raw / "session2" / "lb"
    if balanced.exists():
        results = read_runs(balanced, "lb").sort_values(["vms", "workers", "kind", "users", "repeat"])
        save(results, "lb_results.csv")
        summary = summarise_repeats(results, ["model", "vms", "workers", "kind", "users"])
        save(summary, "lb_summary.csv")
        parts = [capacity(part).assign(vms=vms) for vms, part in summary.groupby("vms")]
        save(pd.concat(parts, ignore_index=True), "lb_capacity.csv")
        share = raw / "session2" / "share.csv"
        if share.exists():
            save(pd.read_csv(share), "lb_share.csv")
    if (raw / "session2" / "failover").exists():
        rows, timeline = read_failover(raw / "session2")
        save(rows, "failover.csv")
        save(timeline, "failover_timeline.csv")
    if not wrote:
        raise SystemExit(f"STOPPED: nothing to summarise in {raw}")
    print("Wrote " + ", ".join(wrote))


def main():
    """Read every run, write the two tables and the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", nargs="?", default=None)
    parser.add_argument("--repeats", action="store_true", help="summarise the repeated runs of run_tests.sh")
    parser.add_argument("--out", default=None)
    parser.add_argument("--figure", default=None)
    args = parser.parse_args()
    folder = "loadtest_repeat" if args.repeats else "loadtest"
    args.raw = args.raw or str(REPO_ROOT / "processed_data" / "m4" / folder)
    args.out = args.out or str(REPO_ROOT / "reports" / "m4" / folder)
    # separate names, so a single-run summary cannot overwrite the figure of the repeated runs, which the documents show
    name = "m4_loadtest_latency_throughput.png" if args.repeats else "m4_loadtest_single_run.png"
    args.figure = args.figure or str(REPO_ROOT / "docs" / "images" / name)
    if args.repeats:
        repeats(Path(args.raw), Path(args.out), Path(args.figure))
        return
    files = sorted(p for p in Path(args.raw).rglob("*_stats.csv") if NAME.match(p.name))
    if not files:
        raise SystemExit(f"STOPPED: no Locust result files in {args.raw}")
    results = pd.DataFrame([read_run(p) for p in files]).sort_values(["model", "workers", "kind", "users"]).reset_index(drop=True)
    change = results.groupby(["model", "workers", "kind"])["throughput_rps"].pct_change() * 100
    results["throughput_change_pct"] = change.round(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "results.csv", index=False)
    best = capacity(results)
    best.to_csv(out / "capacity.csv", index=False)
    plot(results, Path(args.figure))
    print(results.to_string(index=False))
    print(best.to_string(index=False))
    print(f"Wrote {len(results)} runs to results.csv and capacity.csv, and the figure.")


if __name__ == "__main__":
    main()
