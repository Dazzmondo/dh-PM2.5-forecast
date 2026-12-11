"""
Single-request latency baseline for the forecast service: one client, one request at a time, no concurrency.

USAGE:  python loadtest/single_request_baseline.py [base_url] [output.json] [note] [--json]
        (default http://localhost:8000; --json prints the record to the standard output instead of the table)
It sends WARMUP + N requests of two kinds with made-up (seeded) PM2.5 values and reports, for each kind, the time the client saw
(p50 / p95 / p99 / max, ms) and the service's own X-Process-Time-ms, plus the number of failed requests. The two kinds are one
station (/predict) and a batch of all 17 stations (/predict/batch).

Not a load test: it shows the cost of one request when nothing else is running. Run it from a client on the same network as the service
(not through a port published by Docker Desktop on a laptop, which adds about 45 ms per keep-alive request); the deployment test
(locust, from a second machine) is the measurement that counts.

Requires: numpy only (the standard library does the HTTP, so the script also runs inside the serving image)
"""
import http.client
import json
import platform
import sys
import time
from urllib.parse import urlparse

import numpy as np

JSON_STDOUT = "--json" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--json"]
BASE = ARGS[0] if len(ARGS) > 0 else "http://localhost:8000"
OUT = ARGS[1] if len(ARGS) > 1 else None
NOTE = ARGS[2] if len(ARGS) > 2 else "one client, sequential requests, no concurrency"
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


class Session:
    """One keep-alive connection to the service (the client of the test)."""

    def __init__(self, base):
        parts = urlparse(base)
        self.conn = http.client.HTTPConnection(parts.hostname, parts.port)

    def call(self, method, path, body=None):
        """Send one request; returns (status, headers dict, parsed JSON)."""
        data = json.dumps(body).encode() if body is not None else None
        self.conn.request(method, path, data, {"content-type": "application/json"})
        r = self.conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, json.loads(r.read())


def measure(session, path, make_body, label):
    """Send WARMUP + N requests one after another; return the timing summary."""
    rng = np.random.default_rng(0)
    seen, served, failures = [], [], 0
    for i in range(WARMUP + N):
        body = make_body(rng)
        start = time.perf_counter()
        status, headers, _ = session.call("POST", path, body)
        elapsed = (time.perf_counter() - start) * 1000
        if status != 200:
            failures += 1
        if i >= WARMUP:
            seen.append(elapsed)
            served.append(float(headers.get("x-process-time-ms", "nan")))
    return {"kind": label, "requests": N, "failures": failures,
            "client_ms": {"p50": percentile(seen, 50), "p95": percentile(seen, 95), "p99": percentile(seen, 99), "max": max(seen)},
            "service_ms": {"p50": percentile(served, 50), "p95": percentile(served, 95), "p99": percentile(served, 99), "max": max(served)}}


def main():
    """Measure both kinds, print a table and optionally save the record."""
    s = Session(BASE)
    info = s.call("GET", "/model")[2]
    results = [measure(s, "/predict", lambda rng: request_body("IE0028A", rng), "one station (/predict)"),
               measure(s, "/predict/batch", lambda rng: {"requests": [request_body(st, rng) for st in STATIONS]},
                       "17 stations (/predict/batch)")]
    record = {"model_version": info["model_version"], "bundle_sha256": info["bundle_sha256"], "client_platform": platform.system(),
              "note": NOTE, "results": results}
    if JSON_STDOUT:
        print(json.dumps(record))
        return
    for r in results:
        print(f"{r['kind']}: {r['failures']} failures; client p50 {r['client_ms']['p50']:.2f} p95 {r['client_ms']['p95']:.2f} "
              f"p99 {r['client_ms']['p99']:.2f} max {r['client_ms']['max']:.2f} ms; service p95 {r['service_ms']['p95']:.2f} ms")
    if OUT:
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
