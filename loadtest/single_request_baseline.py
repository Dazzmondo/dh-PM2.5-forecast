"""
Single-request latency baseline for the forecast service: one client, one request at a time, no concurrency.

USAGE:  python loadtest/single_request_baseline.py [base_url] [output.json] [note]   (default http://localhost:8000, no file written)
It sends WARMUP + N requests of two kinds with made-up (seeded) PM2.5 values and reports, for each kind, the time the client saw
(p50 / p95 / p99 / max, ms) and the service's own X-Process-Time-ms, plus the number of failed requests. The two kinds are one
station (/predict) and a batch of all 17 stations (/predict/batch).

Not a load test: it shows the cost of one request when nothing else is running. Run it from a client on the same network as the service
(not through a port published by Docker Desktop on a laptop, which adds about 45 ms per keep-alive request); the deployment test
(locust, from a second machine) is the measurement that counts.

Requires: pip install requests numpy
"""
import json
import platform
import sys
import time

import numpy as np
import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else None
NOTE = sys.argv[3] if len(sys.argv) > 3 else "one client, sequential requests, no concurrency"
WARMUP, N = 50, 500
STATIONS = ["DK0034A", "ES0118A", "ES1525A", "FR04002", "FR04058", "GB0566A", "GB0567A", "GB0620A", "GB1060A",
            "GR0003A", "GR0039A", "IE0028A", "IE004BP", "IE005AP", "IE005CP", "IE007CP", "IE009GY"]


def request_body(station: str, rng) -> dict:
    """A valid request for one station: eight consecutive blocks ending at 2026-06-15 12:00 UTC."""
    starts = [f"2026-06-{14 + (15 + 3 * i) // 24:02d}T{(15 + 3 * i) % 24:02d}:00:00Z" for i in range(8)]
    return {"station_id": station, "blocks": [{"block_start_utc": s, "pm25_mean": float(v)}
                                              for s, v in zip(starts, rng.gamma(3, 3, 8))]}


def percentile(values, q):
    """The q-th percentile of a list."""
    return float(np.percentile(values, q))


def measure(session, url, make_body, label):
    """Send WARMUP + N requests one after another; return the timing summary."""
    rng = np.random.default_rng(0)
    seen, served, failures = [], [], 0
    for i in range(WARMUP + N):
        body = make_body(rng)
        start = time.perf_counter()
        r = session.post(url, json=body)
        elapsed = (time.perf_counter() - start) * 1000
        if r.status_code != 200:
            failures += 1
        if i >= WARMUP:
            seen.append(elapsed)
            served.append(float(r.headers.get("x-process-time-ms", "nan")))
    return {"kind": label, "requests": N, "failures": failures,
            "client_ms": {"p50": percentile(seen, 50), "p95": percentile(seen, 95), "p99": percentile(seen, 99), "max": max(seen)},
            "service_ms": {"p50": percentile(served, 50), "p95": percentile(served, 95), "p99": percentile(served, 99), "max": max(served)}}


def main():
    """Measure both kinds, print a table and optionally save the record."""
    with requests.Session() as s:
        info = s.get(f"{BASE}/model").json()
        results = [measure(s, f"{BASE}/predict", lambda rng: request_body("IE0028A", rng), "one station (/predict)"),
                   measure(s, f"{BASE}/predict/batch", lambda rng: {"requests": [request_body(st, rng) for st in STATIONS]},
                           "17 stations (/predict/batch)")]
    record = {"model_version": info["model_version"], "bundle_sha256": info["bundle_sha256"], "client_platform": platform.system(),
              "note": NOTE, "results": results}
    for r in results:
        print(f"{r['kind']}: {r['failures']} failures; client p50 {r['client_ms']['p50']:.2f} p95 {r['client_ms']['p95']:.2f} "
              f"p99 {r['client_ms']['p99']:.2f} max {r['client_ms']['max']:.2f} ms; service p95 {r['service_ms']['p95']:.2f} ms")
    if OUT:
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
