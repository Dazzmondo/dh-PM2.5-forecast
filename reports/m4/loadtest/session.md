# Load test session: the two VMs

| VM | Role | Machine type | Zone | Created (UTC) | Deleted by (UTC) |
|---|---|---|---|---|---|
| `pm25-service` | service | n1-standard-8 | europe-west2-b | 2026-12-12 23:49:20 | 2026-12-13 01:40:50 |
| `pm25-loadgen` | load generator | n1-standard-8 | europe-west2-b | 2026-12-12 23:50:12 | 2026-12-13 01:40:50 |

The deletion time is the time of the check that listed no instances, made just after both were deleted with their disks. Commit used on both:
`cb4b770f64a2b15a1fecb907e8414fdf4bae0f60`. In the copied records the service VM's internal address is written as `<SERVICE_IP>` and the home
folder path is left out. The raw Locust files and the saved service image are not in git.
