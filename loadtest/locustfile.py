"""
Load generator for the forecast service (Locust, closed loop): every simulated user sends its next request as soon as the last one returns.

USAGE (one level: USERS users, one request kind; run from the repository root on the load-generator VM, inside its Python container):
  REQUEST_KIND=single locust -f loadtest/locustfile.py --headless --processes 4 --users USERS --spawn-rate USERS --run-time 70s \
      --host http://SERVICE_ADDRESS:8000 --csv OUTPUT_PREFIX --only-summary

REQUEST_KIND is `single` (POST /predict for IE0028A, as in single_request_baseline.py) or `batch` (POST /predict/batch for all 17
stations). The bodies are the baseline's: made-up, seeded PM2.5 values on eight valid consecutive blocks, new values for each request.
The statistics are reset WARMUP_S seconds after the start, so a 70 s run reports the last 60 s. A response that is not a success counts
as a failure.

Requires: locust, numpy (both in requirements.txt)
"""
import os

import gevent
import numpy as np
from locust import FastHttpUser, constant, events, task
from locust.runners import MasterRunner

from single_request_baseline import STATIONS, request_body

KIND = os.environ.get("REQUEST_KIND", "single")
if KIND not in ("single", "batch"):
    raise SystemExit(f"REQUEST_KIND must be 'single' or 'batch', not {KIND!r}")
WARMUP_S = 10
SINGLE_STATION = "IE0028A"
# with --processes the master only adds up what the workers report; it resets just after them, so that nothing they sent during the
# warm-up is left in its totals
MASTER_DELAY_S = 0.5


@events.test_start.add_listener
def reset_after_warmup(environment, **kwargs):
    """Discard the warm-up: clear this process's statistics WARMUP_S seconds after the start."""
    master = isinstance(environment.runner, MasterRunner)

    def reset():
        environment.stats.reset_all()
        if master:   # the counts start when the workers cleared theirs, so the throughput window has to start there too
            environment.stats.total.start_time -= MASTER_DELAY_S

    gevent.spawn_later(WARMUP_S + (MASTER_DELAY_S if master else 0), reset)


class ForecastUser(FastHttpUser):
    """One client with its own keep-alive connection; no think time."""
    wait_time = constant(0)

    def on_start(self):
        """A random generator of its own for the made-up values."""
        self.rng = np.random.default_rng(0)

    @task
    def forecast(self):
        """Send one request of the chosen kind."""
        if KIND == "single":
            self.client.post("/predict", json=request_body(SINGLE_STATION, self.rng))
        else:
            self.client.post("/predict/batch", json={"requests": [request_body(s, self.rng) for s in STATIONS]})
