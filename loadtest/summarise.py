"""
Combine the Locust output of the load test into the tables and the figure for the report.

USAGE:  python loadtest/summarise.py [raw_folder] [--out reports/m4/loadtest] [--figure docs/images/m4_loadtest_latency_throughput.png]
        raw_folder (default processed_data/m4/loadtest) holds one <model>_w<workers>_<kind>_u<users>_stats.csv per run.

OUTPUT: results.csv    one row per run: requests, failures, throughput, latency percentiles, the Little's law ratio
                       (throughput x mean latency / users; near 1 in a closed loop) and the throughput change from the level before
        capacity.csv   per model, workers and request kind: the highest throughput with p95 under 100 ms (and under 300 ms)
                       among the runs with no failure
        the figure     p95 latency and throughput against users, v4 only

Requires: pandas, matplotlib
"""
import argparse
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
COLOURS = {1: BLUE, 2: ORANGE, 4: AQUA}           # by number of workers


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


def main():
    """Read every run, write the two tables and the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", nargs="?", default=str(REPO_ROOT / "processed_data" / "m4" / "loadtest"))
    parser.add_argument("--out", default=str(REPO_ROOT / "reports" / "m4" / "loadtest"))
    parser.add_argument("--figure", default=str(REPO_ROOT / "docs" / "images" / "m4_loadtest_latency_throughput.png"))
    args = parser.parse_args()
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
