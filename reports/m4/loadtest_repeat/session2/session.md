# Repeated load tests, session 2: load balancer and failover

| VM | Role | Machine type | Zone | Created (UTC) | Deleted by (UTC) |
|---|---|---|---|---|---|
| `pm25-service` | service 1 | n1-standard-8 | europe-west2-c | 2026-12-14 16:40:00 | 2026-12-14 23:45:22 |
| `pm25-service2` | service 2 | n1-standard-8 | europe-west2-c | 2026-12-14 16:40:30 | 2026-12-14 23:45:22 |
| `pm25-loadgen` | load generator | n1-standard-8 | europe-west2-c | 2026-12-14 16:40:50 | 2026-12-14 23:45:22 |

Session 1 ran in `europe-west2-b`; that zone had no `n1-standard-8` available on 14 December, so this session used `europe-west2-c`. Commit
used on all three: `f2918744f12e7ea5d8ee32597d0cde274b981cd9`, as in session 1.

**Balancer.** A Google internal passthrough Network Load Balancer: health check `GET /health` every 5 s, 2 failures to remove and 2 successes to
restore, no session affinity, connection draining off. Its configuration is in `balancer_config.txt`. It was deleted with the VMs; the listing
afterwards is in `teardown_check.txt` (the deletion time above is the time of that listing).

**Runs.** `loadtest/run_tests.sh session2` ran from 2026-12-14 17:02:41 to 23:03:56 UTC: 180 closed-loop runs (1 and 2 VMs behind the balancer,
5 repeats) and 20 failover runs with `grafana/k6:2.4.0` (a killed service and a model swap, with connections kept open and with a new connection
per request, 5 repeats), none with a non-zero exit. The tables are in the folder above.

**Balancer health records.** `balancer_health_log.txt` was written from a laptop, one query about every 8 seconds from 18:52 to 23:29 UTC (it
starts after the first load balancer runs had begun): each line has the query's start and end and what the balancer reported for each VM, with
no failed query. The laptop's clock was 0.05 to 0.07 s behind `time.google.com`. A state that began and ended between two samples would not
appear. `balancer_health_after.txt` is the status after the tests.

The raw Locust and k6 files and the two saved service images are not in git; each image's SHA-256 is in `service*/image_tar_sha256.txt` and
matched the copy on the laptop. In the copied records internal addresses are written as `<SERVICE1_IP>`, `<SERVICE2_IP>`, `<LOADGEN_IP>` and
`<BALANCER_IP>`, and the home folder path is left out.
