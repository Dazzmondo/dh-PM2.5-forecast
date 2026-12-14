# Repeated load tests, session 1: the two VMs

| VM | Role | Machine type | Zone | Created (UTC) | Deleted by (UTC) |
|---|---|---|---|---|---|
| `pm25-service` | service | n1-standard-8 | europe-west2-b | 2026-12-13 19:00:11 | 2026-12-14 03:28:38 |
| `pm25-loadgen` | load generator | n1-standard-8 | europe-west2-b | 2026-12-13 19:00:29 | 2026-12-14 03:28:38 |

The deletion time is the time of the check that listed no instances, disks or addresses, made just after both were deleted. Commit used on
both: `f2918744f12e7ea5d8ee32597d0cde274b981cd9`.

`loadtest/run_tests.sh session1` ran from 2026-12-13 19:12:34 to 2026-12-14 03:11:25 UTC: 330 closed-loop runs (66 in each of 5 repeats) and
60 open-loop runs with `grafana/k6:2.4.0`, none with a non-zero exit. It chose 8 workers for the open-loop runs. The summary tables are in the
folder above. The raw Locust and k6 files and the saved service image are not in git; the image's SHA-256 is in `service/image_tar_sha256.txt`
and matched the copy on the laptop. In the copied records the home folder path is left out.
