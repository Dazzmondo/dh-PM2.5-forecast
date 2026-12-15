# Runbook: the compute comparison on two Google Cloud VMs (and the laptop)

This is the exact sequence for running the Milestone 3 compute benchmark (`src/benchmark.py`, experiment E11), the GRU profile
(`src/profile_gru.py`) and the reproduction check (`src/train.py`) on two virtual machines, and for stopping everything afterwards. The
two VMs have the same machine type, image and operating system; the only difference is the GPU, so any difference between them is the GPU.
The laptop is the third environment.

| Environment (`RUN_ENVIRONMENT`) | Machine | GPU |
|---|---|---|
| `laptop` | the development laptop (4 physical cores, 8 threads, 15.8 GB) | none |
| `gcp-cpu-vm` | `pm25-bench-cpu`: n1-standard-8 | none |
| `gcp-gpu-vm` | `pm25-bench-gpu`: n1-standard-8 plus one NVIDIA T4 | T4 |

What runs where (the same configuration files everywhere; the tuned XGBoost and the tuned GRU of `docs/M3.md` sections 3.6 and 3.7):

| Test | laptop | CPU VM | GPU VM |
|---|---|---|---|
| `xgb_threads`: fit time on 1, 2, 4, 8 CPU threads (speed-up, efficiency, Amdahl's law) | yes | yes | no (the CPU is the same as the CPU VM's) |
| `xgb_device`: XGBoost on the CPU and on the GPU (`device="cuda"`) | CPU only | CPU only | CPU (a same-machine control) and GPU |
| `gru_device`: the GRU for a fixed number of epochs on the CPU and on the GPU | CPU only | CPU only | CPU and GPU |
| GRU profile (`profile_gru.py`) | `--device cpu` | `--device cpu` | `--device cuda` |
| Reproduction of the tuned XGBoost (`train.py`) | in the container | yes | CPU config and GPU config |

Everything below that needs a project, zone, bucket or price is written as a `<PLACEHOLDER>`. Nothing in this runbook contains a
credential, a project ID or a bucket name; none belongs in the repository.

## 0. Values to fill in

| Placeholder | Meaning |
|---|---|
| `<PROJECT_ID>` | the GCP project that holds the bucket and the credits |
| `<BUCKET>` | the bucket with the processed data (`GCS_BUCKET_NAME`) |
| `<REGION>` / `<ZONE>` | an EU region and a zone in it that offers T4 GPUs (step 2); both VMs use the same zone |
| `<COMMIT>` | the pushed commit to run (every run records it) |
| `<DATASET_RUN_ID>` | the dataset run to link to; currently `20261019T213934Z` |
| `<RATE_CPU>`, `<RATE_GPU>` | the price per hour of the CPU VM and of the GPU VM (machine plus T4), from the current price list (note the date) |

## 1. Before creating anything

1. **Quota.** Console → IAM & Admin → Quotas. For the GPU VM, filter for **GPUs (all regions)** and for **NVIDIA T4 GPUs** in
   `<REGION>`; if either limit is 0, request an increase to 1. Both VMs also need enough N1 vCPUs in the region (8 each). A new project often
   starts with a GPU limit of 0 and approval can take time, so request it first.
2. **Credits.** Console → Billing → Credits: check the expiry date and the remaining balance, so the session happens before they run out
   and fits inside the balance.
3. **Budget alert.** Console → Billing → Budgets & alerts → Create budget, scoped to this project, with alerts at 50%, 90% and 100% of a small
   amount (and a forecast alert). Choose **alerts only**: a spend cap pauses services and could stop a run part-way. Untick every credit under
   Savings, so that the budget tracks the cost before credits (otherwise credits cancel the spend and the alert never fires). This is the safety net
   if a VM is left running; it sends e-mails and stops nothing, so the VMs are still deleted as soon as the results are copied back (step 11).
4. **Code.** Commit and push everything the runs need. The VMs clone the repository, so only pushed code reaches them; `<COMMIT>` is the
   commit you pushed.
5. **A quiet machine.** Nothing else may run on a VM during a timed test. Start a VM only when ready, and delete it as soon as its results are
   copied back (step 11). The CPU VM and the GPU VM may run at the same time (they are separate machines); never run two timed tests on one VM.

## 2. Find a zone with T4 GPUs

```
gcloud compute accelerator-types list --filter="name=nvidia-tesla-t4 AND zone~europe" --project=<PROJECT_ID>
```

Pick a zone from the list and use it for both VMs. If creating the GPU VM later fails with a resource-availability error, try another zone in
the list (and create the CPU VM in the same one).

## 3. A read-only identity for the VMs (least privilege)

The runs only read the processed data, so the VMs get their own service account that can read the bucket and nothing else:

```
gcloud iam service-accounts create pm25-benchmark --display-name="PM2.5 benchmark (read-only)" --project=<PROJECT_ID>
gcloud storage buckets add-iam-policy-binding gs://<BUCKET> --member="serviceAccount:pm25-benchmark@<PROJECT_ID>.iam.gserviceaccount.com" --role="roles/storage.objectViewer"
```

## 4. Create the VMs

The CPU VM:

```
gcloud compute instances create pm25-bench-cpu --project=<PROJECT_ID> --zone=<ZONE> --machine-type=n1-standard-8 --min-cpu-platform="Intel Skylake" --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --boot-disk-size=50GB --boot-disk-type=pd-balanced --service-account=pm25-benchmark@<PROJECT_ID>.iam.gserviceaccount.com --scopes=storage-ro --labels=project=pm25-m3,purpose=benchmark
```

The GPU VM:

```
gcloud compute instances create pm25-bench-gpu --project=<PROJECT_ID> --zone=<ZONE> --machine-type=n1-standard-8 --accelerator=type=nvidia-tesla-t4,count=1 --maintenance-policy=TERMINATE --min-cpu-platform="Intel Skylake" --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --boot-disk-size=100GB --boot-disk-type=pd-balanced --service-account=pm25-benchmark@<PROJECT_ID>.iam.gserviceaccount.com --scopes=storage-ro --labels=project=pm25-m3,purpose=benchmark
```

- A GPU VM must use `TERMINATE` on host maintenance. If `gcloud` reports the flag as deprecated, `--on-host-maintenance=TERMINATE` is the newer spelling.
- `n1-standard-8` has 8 vCPUs; on Google Cloud a vCPU is a hyperthread, so these are 4 physical cores, the same thread count as the
  laptop. The GPU VM's disk is larger because the GPU image holds the CUDA build of PyTorch.
- Both are on-demand VMs, not Spot VMs: a timing run must not be pre-empted. The labels let the charge be found in Billing reports.

`--min-cpu-platform` fixes the processor generation of both VMs (an N1 VM can otherwise land on different generations); if `gcloud` rejects it, drop that one flag and record the processor with `lscpu` (step 10). The same settings are chosen in the console form: Secure Boot off, no backups or snapshot schedule, the Ops Agent not installed, no HTTP/HTTPS firewall rules, an ephemeral external address, Google-managed encryption, deletion protection off, the boot disk deleted with the VM, and the service account `pm25-benchmark` with only the read-only Storage access scope.

### Why these settings

| Setting | Choice | Reason |
|---|---|---|
| Compute service | Compute Engine virtual machines, created with `gcloud` | Each test needs one machine whose hardware is known and which is started and stopped on demand, so that a timed run is not disturbed. Kubernetes Engine would put a scheduling layer and a more involved GPU set-up between the code and the hardware, and its overhead would enter the measurements; it is relevant to serving (Milestone 4), not to this benchmark |
| Region and zone | the CPU VM in `europe-west2-b` (London), the GPU VM in `europe-west4-b` (Netherlands) | The T4 is offered in a small number of European zones, and the project's T4 quota allowed one GPU in each. The plan was one zone for both VMs. London (`europe-west2-a` and `-b`) had no free `n1-standard-8` with a T4, and over about four hours (19:28 to 23:36 UTC on 2026-11-23) requests in London, Frankfurt, Belgium and the Netherlands were refused with `ZONE_RESOURCE_POOL_EXHAUSTED` until `europe-west4-b` accepted one. A zone cannot be changed after creation, so each is named and not left to "any". Region does not enter the timings (all timed work runs on the VM from local disk); the two regions price the machines slightly differently, which the cost estimates ignore |
| Machine type | `n1-standard-8` (8 vCPUs, 30 GB) on both VMs | The T4 attaches to N1 machine types, so the GPU VM has to be N1. Giving the CPU VM the same type makes the GPU the only difference between the two. Eight vCPUs are 4 physical cores with 2 threads each, the same thread count as the laptop, so the thread-scaling results can be compared across the three machines |
| Minimum CPU platform | Intel Skylake or later on the CPU VM; none on the GPU VM | An N1 VM can be placed on different generations of Intel processor, and a minimum fixes the generation. The GPU VM was created from the command line without a minimum, to widen what Google could offer while capacity was short; both VMs report the same processor model (Intel Xeon at 2.0 GHz), and the model actually used is recorded with `lscpu` and in `machine.json`. The two VMs' CPU timings still differ (section 6.3), so the CPU run on the GPU VM is the like-for-like control for the GPU |
| Threads per core | the default (2) | Gives the 4 cores with 2 threads each that the benchmark records (`--physical-cores 4`); all cores are visible to the VM |
| Provisioning model | Standard (on demand), not Spot | A Spot VM can be pre-empted, which would stop a timed run |
| GPU VM only | one NVIDIA T4; host maintenance set to terminate | The T4 is the GPU the project's quota allows, and the CUDA build of PyTorch used in the image includes support for it (compute capability 7.5). A VM with a GPU cannot be live-migrated, so terminate is the only maintenance setting it accepts |
| GPU software | NVIDIA driver 620.70.06 (CUDA 13.5) from Google's installer; the NVIDIA container toolkit; the GPU image with PyTorch 2.15.0 (built for CUDA 13.2) and XGBoost 3.4.1 (built for CUDA 13.3) | The driver must support a CUDA version at least as new as the newest in the image (13.3), which it does. The benchmark and `train.py` ask XGBoost and PyTorch which device they really used and stop if a `cuda` run fell back to the CPU, so a CPU run cannot be recorded as a GPU run |
| Operating system | Ubuntu 22.04 LTS (x86-64) | A free image with long-term support, and one that Google's NVIDIA driver installer and Docker's installation script list as supported. The software environment of every run is the Docker image (Python 3.14.2 and pinned libraries), so the host operating system affects only the installation of Docker and of the GPU driver; its version is recorded with the results |
| Boot disk | balanced persistent disk; 50 GB (CPU VM) and 100 GB (GPU VM); deleted together with the VM | Balanced is the general-purpose disk type. A run reads a few hundred megabytes once and is limited by the processor, so disk speed does not enter the timings. The sizes hold the operating system, Docker, the image and the data; the GPU image is larger because it contains the CUDA build of PyTorch, and the GPU VM also holds the driver. Deleting the disk with the VM avoids a charge for a disk left behind |
| Software and data | a Docker image built on the VM from the pushed commit; the data copied from the bucket and checked against the dataset's SHA-256 hashes | The same code, the same pinned libraries and the same dataset on every machine, with the check showing that it is the dataset the experiments used |
| Identity and access | a dedicated service account (`pm25-benchmark`) with the Storage Object Viewer role on the bucket only, and only the read-only Storage access scope | The runs only read the processed data. With the least privilege that works, the VM cannot write to or delete anything in the bucket, and cannot call any other Google Cloud API |
| Network | the default network; a temporary external IP address; no HTTP, HTTPS or health-check firewall rules | The VM needs outbound access to install Docker, to fetch the image's layers and to read the bucket, and inbound SSH (already allowed by the default network). It runs no service, so no web ports are opened |
| Monitoring agent | the Ops Agent is not installed | A background agent would use processor time during the timed tests; the benchmark records its own timings and memory |
| Backups and replication | none | Everything on the VM can be recreated from the repository and the bucket, and the results are copied off the VM before it is deleted. Snapshots are not deleted with the VM and would keep a storage charge |
| Secure Boot | off, on both VMs | Secure Boot only loads signed kernel modules, which can stop the NVIDIA driver module from loading on the GPU VM; the same setting on both keeps the VMs alike |
| Encryption | Google-managed keys (the default) | The data are derived from public sources and nothing on the VM is secret, so customer-managed keys would add key management without a benefit |
| Deletion protection | off | So that the VM can be deleted as soon as the results have been copied back |
| Labels | `project=pm25-m3`, `purpose=benchmark` | The charge for the session can be found in the billing reports |
| Cost control | a budget with e-mail alerts at 50%, 90% and 100% of the amount (and a forecast alert), alerts only, tracking the cost before credits | A budget only sends e-mails; a spend cap would pause the services and could stop a run part-way. Tracking the cost before credits stops credits from cancelling the spend and silencing the alert. The hourly rates used for the cost figures are the on-demand prices of the machine and the GPU without the monthly sustained-use discount, which applies only to machines that run for much of a month |

Connect to a VM (the rest of the steps run on it unless a step says "from the laptop"):

```
gcloud compute ssh pm25-bench-cpu --zone=<ZONE> --project=<PROJECT_ID>
gcloud compute ssh pm25-bench-gpu --zone=<ZONE> --project=<PROJECT_ID>
```

On both VMs install the basics and Docker:

```
sudo apt-get update && sudo apt-get install -y git python3 curl ca-certificates
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
```

Log out and back in so the group change applies.

## 5. GPU VM only: install the NVIDIA driver

```
curl -L https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz --output cuda_installer.pyz
sudo python3 cuda_installer.pyz install_driver
```

The installation usually restarts the VM. If your SSH session drops, reconnect and run the same `install_driver` command again until it
finishes. Then check:

```
nvidia-smi
```

It must show a Tesla T4. Note the driver and CUDA versions for the report. (Google's installer replaces the older
`install_gpu_driver.py` script, which is deprecated.)

**Check that the driver is new enough for the image.** The GPU image holds PyTorch `2.15.0+cu132` (built for CUDA 13.2) and an XGBoost
wheel built for CUDA 13.3, so the driver must support CUDA 13.x. Read the `CUDA Version` shown at the top right of the `nvidia-smi` table (it is
the highest CUDA version the driver supports) and compare it with the versions the image reports:

```
docker run --rm --entrypoint python pm25-m3:gpu -c "import torch, xgboost; print(torch.version.cuda, xgboost.build_info()['CUDA_VERSION'])"
```

(run this after step 8, on the GPU image). If the driver's `CUDA Version` is lower than the image's CUDA version, the `cuda` tests will fail
or report no GPU: install a newer driver (rerun `install_driver`, or follow Google's driver page for a newer branch) before any timed test.
The T4 itself is supported: the PyTorch build includes `sm_75`.

## 6. GPU VM only: the NVIDIA Container Toolkit

Install the NVIDIA Container Toolkit with the apt steps in NVIDIA's installation guide (the repository setup and package versions change
over time, so follow the guide, not a copied list), and connect it to Docker:

```
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi
```

The last command must print the same T4 table from inside a container.

## 7. Get the code and the data (both VMs)

```
git clone https://github.com/Dazzmondo/dh-PM2.5-forecast.git
cd dh-PM2.5-forecast
git checkout <COMMIT>
git rev-parse HEAD
gcloud --version        # the Google Cloud CLI must be present on the VM image; if not, install it from Google's instructions first
mkdir -p processed_data/features processed_data/scalers
gcloud storage cp gs://<BUCKET>/processed/features/pm25_features.parquet processed_data/features/pm25_features_with_splits.parquet
gcloud storage cp gs://<BUCKET>/processed/three_hour/three_hour_aggregated.parquet processed_data/three_hour_aggregated.parquet
gcloud storage cp gs://<BUCKET>/processed/scalers/scalers.json processed_data/scalers/scalers.json
```

The features object in the bucket has a different name from the local file; the bytes are identical. Check all three against the dataset
record (`20261019T213934Z`):

```
sha256sum processed_data/features/pm25_features_with_splits.parquet processed_data/three_hour_aggregated.parquet processed_data/scalers/scalers.json
```

| File | Expected SHA-256 |
|---|---|
| `pm25_features_with_splits.parquet` | `b2cd1f6ecfdb5d313688538dc415c3768aa987e0002f2b559b4d05895695ffc4` |
| `three_hour_aggregated.parquet` | `f3d9209ded925b93c10c60ae9ea740cd031e3ea56c868abd465e607d8e9d45a3` |
| `scalers.json` | `0bde1d04c253300c27ea9d47f136fae00f6c098a3231181bf93ad9830f7588c8` |

If a hash differs, stop: the data is not the dataset the experiments used.

## 8. Build the image

On the CPU VM (the default build uses the CPU build of PyTorch):

```
docker build -t pm25-m3:cpu --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
IMAGE_ID=$(docker image inspect pm25-m3:cpu --format '{{.Id}}')
echo $IMAGE_ID
```

On the GPU VM (the `TORCH_INDEX` build argument selects the CUDA build of PyTorch):

```
docker build -t pm25-m3:gpu --build-arg GIT_COMMIT=$(git rev-parse HEAD) --build-arg TORCH_INDEX=https://pypi.org/simple .
IMAGE_ID=$(docker image inspect pm25-m3:gpu --format '{{.Id}}')
echo $IMAGE_ID
```

- Expect a long build and, for the GPU image, a large image. Build before the timed tests, and note how long the VM has been running.
- The image ID is recorded on every run as `image_digest`. A registry digest exists only after pushing to a registry (for example
  Artifact Registry); the image ID is what this build can record.
- The Linux XGBoost wheel is expected to include CUDA support. The benchmark and `train.py` verify it: each asks XGBoost which device it
  really used and stops if a `cuda` run silently fell back to the CPU, so a CPU run can never be recorded as a GPU run.

## 9. Check first, then run

Define the run command once in the shell. On the CPU VM:

```
RUN="docker run --rm -v $PWD/processed_data:/app/processed_data:ro -v $PWD/mlruns:/app/mlruns -v $PWD/reports:/app/reports -e DATASET_RUN_ID=<DATASET_RUN_ID> -e IMAGE_DIGEST=$IMAGE_ID -e RUN_ENVIRONMENT=gcp-cpu-vm pm25-m3:cpu"
```

On the GPU VM:

```
RUN="docker run --rm --gpus all -v $PWD/processed_data:/app/processed_data:ro -v $PWD/mlruns:/app/mlruns -v $PWD/reports:/app/reports -e DATASET_RUN_ID=<DATASET_RUN_ID> -e IMAGE_DIGEST=$IMAGE_ID -e RUN_ENVIRONMENT=gcp-gpu-vm pm25-m3:gpu"
```

If you reconnect to a VM (for example after the GPU driver restart), define `IMAGE_ID` (`docker image inspect ... --format '{{.Id}}'`, step 8) and `RUN` again: shell variables do not survive a new session.

**9a. A few-minute check (its own experiment, not a result), on both VMs:**

```
$RUN src/benchmark.py --config configs/compute_benchmark_check.yaml --machine-type n1-standard-8 --region <REGION> --physical-cores 4
```

On the GPU VM use `--machine-type n1-standard-8-t4`. On the GPU VM it must finish without a SKIPPED line for `cuda`, and the summary must list
`cuda` rows for `xgb_device` and `gru_device`; if a `cuda` test is skipped, the GPU is not visible to the container, so go back to step 6. On
the CPU VM two SKIPPED lines for `cuda` are expected. Delete the check's folder afterwards
(`sudo rm -r reports/m3/m3_benchmark_check`: the container runs as root, so the files it writes into the mounted folders belong to root) so it is not copied back as a result.

**9b. The CPU VM tests** (nothing else running on the VM):

```
$RUN src/benchmark.py --config configs/compute_benchmark.yaml --machine-type n1-standard-8 --region <REGION> --physical-cores 4 --hourly-rate <RATE_CPU>
```

This runs all three tests on the CPU (the `cuda` rows are skipped and said so). The tuned XGBoost needs about 3,700 rounds per fit, and the
thread-scaling test fits it 6 times (a discarded warm-up and 5 repeats) at each of 4 thread counts, so this is the longest step: on the idle laptop the same
benchmark took 33 minutes (the tuned 8-thread fit took 43 s there), so expect roughly half an hour to an hour (an estimate, not measured on a VM).

**9c. The GPU VM tests** (the rates: the GPU machine, and the same machine without the GPU for the CPU rows):

```
$RUN src/benchmark.py --config configs/compute_benchmark.yaml --only xgb_device gru_device --machine-type n1-standard-8-t4 --region <REGION> --physical-cores 4 --hourly-rate <RATE_GPU> --cpu-only-rate <RATE_CPU>
```

**9d. The GRU profile:**

```
$RUN src/profile_gru.py --config configs/profile_gru.yaml --device cpu     # CPU VM
$RUN src/profile_gru.py --config configs/profile_gru.yaml --device cuda    # GPU VM
```

**9e. The reproduction check** (the tuned XGBoost; accepted when the selection-fold MAE is within 0.005 and the 2024 MAE within 0.003 of
3.3393 and 3.1466, `docs/MODEL_CARD.md` section 11):

```
$RUN src/train.py --config configs/reproduce_xgboost_tuned_cpu.yaml                       # both VMs
$RUN src/train.py --config configs/reproduce_xgboost_tuned_gpu.yaml                       # GPU VM only
```

A GPU build differs numerically from a CPU build: report any difference. The CPU model stays the frozen model.

## 10. Record what the report needs

Run these on each VM and copy the output into your notes:

```
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv      # GPU VM only
git rev-parse HEAD
echo $IMAGE_ID
```

| Item | From |
|---|---|
| Machine type, zone, region, date | step 4 |
| CPU model, logical and physical cores | `lscpu` |
| GPU model, driver and CUDA versions | `nvidia-smi` |
| Commit and image ID | steps 7 and 8 |
| Hourly rates (and the date of the price list) | the pricing page for the machine type and the T4 |
| Time each VM was running, and the approximate cost | VM start and stop times × the rate |

The results are written as plain files: `reports/m3/m3_benchmark/<environment>/` (repeats, summary and `machine.json`), `reports/m3/profiling/<device>/`
and the logged reproduction runs. Each profile folder also holds a large Chrome trace (`trace.json`, tens of MB; larger on the GPU VM), which is listed in `.gitignore` and must not be committed. Export the run tables on each VM, then copy the results back **from the laptop** into the repository's
`reports/` folder, where `plot_results.py` finds them:

```
$RUN src/export_runs.py
```

```
gcloud compute scp --recurse pm25-bench-cpu:~/dh-PM2.5-forecast/reports/m3/m3_benchmark/gcp-cpu-vm ./reports/m3/m3_benchmark/ --zone=<ZONE> --project=<PROJECT_ID>
gcloud compute scp --recurse pm25-bench-gpu:~/dh-PM2.5-forecast/reports/m3/m3_benchmark/gcp-gpu-vm ./reports/m3/m3_benchmark/ --zone=<ZONE> --project=<PROJECT_ID>
gcloud compute scp --recurse pm25-bench-cpu:~/dh-PM2.5-forecast/reports/m3/profiling/cpu ./reports/m3/profiling/cpu_vm --zone=<ZONE> --project=<PROJECT_ID>
gcloud compute scp --recurse pm25-bench-gpu:~/dh-PM2.5-forecast/reports/m3/profiling/cuda ./reports/m3/profiling/cuda --zone=<ZONE> --project=<PROJECT_ID>
gcloud compute scp --recurse pm25-bench-cpu:~/dh-PM2.5-forecast/reports/m3/run_summary.csv ./reports/m3_gcp/cpu_vm_run_summary.csv --zone=<ZONE> --project=<PROJECT_ID>
gcloud compute scp --recurse pm25-bench-gpu:~/dh-PM2.5-forecast/reports/m3/run_summary.csv ./reports/m3_gcp/gpu_vm_run_summary.csv --zone=<ZONE> --project=<PROJECT_ID>
```

(Create `reports/m3_gcp` first.) The VMs' MLflow databases record their container paths, so view the results from these files, not by opening a
VM's database on the laptop. The laptop leg was run natively in the project's virtual environment with `RUN_ENVIRONMENT=laptop` (the pinned versions and Python 3.14.2 are the same as in the image, and the MLflow artefact paths of the laptop runs stay valid on the laptop; a container run would record container paths in the laptop's store), so `reports/m3/m3_benchmark/laptop/` is already in the repository. The VM runs use a later commit than the laptop run (`16a05c6`), which differs from it only in documentation and in a docstring. Then draw the comparison:

```
python src/plot_results.py --figure benchmark
```

## 11. Stop and delete everything

As soon as the results are on the laptop, from the laptop:

```
gcloud compute instances delete pm25-bench-cpu pm25-bench-gpu --zone=<ZONE> --project=<PROJECT_ID> --delete-disks=all
gcloud compute instances list --project=<PROJECT_ID>
gcloud compute disks list --project=<PROJECT_ID>
```

Both lists must be empty of benchmark resources. A stopped VM still pays for its disk, so delete rather than stop unless a rerun is
certain. Then check Billing → Reports the next day for the actual charge (filter by the labels), and write it in the report beside the estimate.

## Troubleshooting

| Symptom | Likely cause and action |
|---|---|
| `gcloud` reports quota exceeded for `NVIDIA_T4_GPUS` or `GPUS_ALL_REGIONS` | Step 1: the limit is still 0; wait for the increase |
| Creating a VM fails with a resource-availability or "zone does not have enough resources" error | The zone has no free capacity right now; try another zone from step 2, for both VMs |
| `nvidia-smi` not found after step 5 | The installer was interrupted by the restart; reconnect and run `install_driver` again |
| `nvidia-smi` works but PyTorch or XGBoost reports no CUDA device in the container | The driver's `CUDA Version` is lower than the image's CUDA 13.x (step 5, driver check); install a newer driver |
| `docker: Error response ... could not select device driver "nvidia"` | The container toolkit is not connected to Docker; repeat the `nvidia-ctk runtime configure` step and restart Docker |
| A run stops with "XGBoost was asked for device='cuda' but ran on 'cpu'" | XGBoost cannot see the GPU in the container; check `docker run --gpus all ... nvidia-smi` and that the image was built with the GPU `TORCH_INDEX` |
| A hash in step 7 does not match | The files are not the dataset the experiments used; stop and check the bucket's `manifests/dataset_versions.jsonl` |
| `permission denied` reading the bucket | The VM's service account lacks `roles/storage.objectViewer` on the bucket (step 3) |
| `reports/m3/m3_benchmark/<environment>` is missing after a run | `RUN_ENVIRONMENT` was not passed to the container (`-e RUN_ENVIRONMENT=...`); the folder is then named after `--machine-type` |

## Sources

- [Install GPU drivers (Compute Engine)](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu)
- [Create an N1 VM that has attached GPUs](https://docs.cloud.google.com/compute/docs/gpus/create-gpu-vm-general-purpose)
- [Installing the NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

---

# Milestone 4: the 2026 data and the retrained model in the bucket

This part covers storage only: getting or rebuilding the 2026 snapshot, storing the 2026 data and the retrained model (`xgboost/v4`) in the
bucket, checking what was written, and recovering if a run stops half-way. The service, the load test and the deployment have their own parts.
The placeholders are the ones in step 0 (`<PROJECT_ID>`, `<BUCKET>`), plus `<M3_RUN_ID>` = `20261019T213934Z`, the dataset run that the retrained
model's features come from. Nothing here contains a credential, a project ID or a bucket name.

## M4-1. Get or rebuild the 2026 snapshot

The 2026 snapshot (`raw_data_m4/snapshot_2026-12-11/`: 18 data files, `manifest.jsonl` and the three scripts that made it in `_provenance/`) holds
provisional data: EPA values are unvalidated, UK-AIR carries no validation flag, and the EEA files come from the up-to-date feed (Verification flags 1, 2 and 3
depending on the station). The live sources keep changing, so a new download is not byte-identical to the saved one.

**Route A: the exact files (the evidence).** Copy the snapshot from the bucket; `m4_prepare_2026.py` checks every file against `manifest.jsonl` before it
reads anything and stops if one differs.

```bash
mkdir -p raw_data_m4
gcloud storage cp -r "gs://<BUCKET>/m4/snapshot_2026-12-11" raw_data_m4/
```

**Route B: rebuild from the sources.** The download scripts take options for this; without options they download the 2018-2025 dataset into `raw_data/` as
before, and they refuse to write 2026 data or the EEA up-to-date feed under `raw_data/` (that folder is mirrored into the bucket as the 2018-2025 raw data).

```bash
python src/download_ukair.py --years 2026 --exclude-held-out --out raw_data_m4/snapshot_2026-12-11
python src/download_epa.py --start 2026-01-01 --end 2026-11-30 --exclude-held-out --out raw_data_m4/snapshot_2026-12-11
python src/download_eea.py --dataset up-to-date --exclude-held-out --out raw_data_m4/snapshot_2026-12-11
python src/m4_prepare_2026.py --write-manifest
```

The last command writes `manifest.jsonl` for a folder that has none (it never overwrites one). Hashes and row counts from a rebuild are the rebuild's own and
differ from the stored record.

**From the snapshot to the 2026 feature rows and the quality tables** (local, no cloud):

```bash
python src/m4_prepare_2026.py
python src/check_snapshot_2026.py
```

`m4_prepare_2026.py` writes `processed_data/m4/` (the 29,527 feature rows, the validation report, the high-value audit and the run record).
`check_snapshot_2026.py` writes `reports/m4/snapshot_2026_quality.csv` (12 rows) and `snapshot_2026_gaps.csv` (27 rows).

## M4-2. Before the two bucket runs

1. **Tests and commit.** `python -m pytest tests -q`, then commit and push, so the records carry a clean commit (a `-dirty` suffix is allowed but says the
   working tree differed).
2. **Settings.** In the terminal that runs the stores:

   ```bash
   export GCP_PROJECT_ID="<PROJECT_ID>" ; export GCS_BUCKET_NAME="<BUCKET>"
   gcloud auth application-default login
   ```

   PowerShell: `$env:GCP_PROJECT_ID="<PROJECT_ID>"; $env:GCS_BUCKET_NAME="<BUCKET>"`.
3. **The v4 model folder.** `models/xgboost/v4/` is an exact copy of `processed_data/m4/candidate_v4/` (`model.json`, `config.yaml`, `metrics.json`,
   `metadata.json`); `models/` is not in git. Its `model.json` equals the one in `bundles/xgboost_v4/` (SHA-256 `8893efd1…c13cd3`).
4. **Dry runs.** They check the local files and print the plan; they contact nothing.

   ```bash
   python src/store_m4_data.py --dry-run
   python src/store_models.py --model-dir models/xgboost/v4 --dataset-run-id <M3_RUN_ID> --dry-run
   ```

   `store_m4_data.py` plans six uploads (the SHA-256 prefix must match):

   | File | Rows | Bytes | SHA-256 starts |
   |---|---|---|---|
   | `features_2026.parquet` | 29,527 | 1,356,982 | `29610ec23c6c` |
   | `validation_report_2026.csv` | 12 | 1,325 | `fe0907beef2e` |
   | `high_value_audit_2026.csv` | 2 | 190 | `8e2f9dcf018f` |
   | `run_record_2026.json` | | 1,404 | `288f9407cd72` |
   | `snapshot_2026_quality.csv` | 12 | 1,733 | `937b4e2e4395` |
   | `snapshot_2026_gaps.csv` | 27 | 2,172 | `1e3488083036` |

   `store_models.py` plans four files (`config.yaml`, `metadata.json`, `metrics.json`, `model.json` of 22,679,302 bytes) and one manifest line.
5. **Read-only check of the bucket** (nothing may exist yet at the targets; save the two manifests so the runs can be compared afterwards):

   ```bash
   gcloud storage ls "gs://<BUCKET>/m4/processed/2026/"
   gcloud storage ls "gs://<BUCKET>/manifests/raw_files_2026.jsonl"
   gcloud storage ls "gs://<BUCKET>/models/xgboost/v4/"
   ```

   Each of these three must answer "matched no objects". Then keep copies of the manifests as they are now (outside the repository):

   ```bash
   SAVE=$(mktemp -d)
   gcloud storage cat "gs://<BUCKET>/manifests/dataset_versions.jsonl" > "$SAVE/dataset_versions_before.jsonl"
   gcloud storage cat "gs://<BUCKET>/manifests/model_versions.jsonl" > "$SAVE/model_versions_before.jsonl"
   wc -l "$SAVE"/*.jsonl
   ```

## M4-3. The runs (in this order)

Both runs write only new objects and append one line to a manifest. The manifest is rewritten whole; the previous generation stays for 7 days (object
versioning with a lifecycle rule). Each run needs the settings from M4-2.

```bash
python src/store_m4_data.py
```

The script checks the bucket first and writes nothing if anything already exists at its targets. It downloads the 18 snapshot objects and compares their
SHA-256 with the local files, then uploads the six files, then writes `manifests/raw_files_2026.jsonl` and appends the dataset record. It prints:

```
Snapshot check passed: 18 files match manifest.jsonl.
2026 data: 29527 feature rows, 18 snapshot files, commit <commit>
Uploaded m4/processed/2026/features_2026.parquet (29527 rows)
Uploaded m4/processed/2026/validation_report_2026.csv (12 rows)
Uploaded m4/processed/2026/high_value_audit_2026.csv (2 rows)
Uploaded m4/processed/2026/run_record_2026.json
Uploaded m4/processed/2026/snapshot_2026_quality.csv (12 rows)
Uploaded m4/processed/2026/snapshot_2026_gaps.csv (27 rows)
Wrote manifests/raw_files_2026.jsonl (18 lines)
Manifest entry <dataset run id> appended to manifests/dataset_versions.jsonl
```

```bash
python src/store_models.py --model-dir models/xgboost/v4 --dataset-run-id <M3_RUN_ID>
```

The dataset run ID must be passed: `manifests/dataset_versions.jsonl` now ends with the 2026 record, so the default `latest` would name that record, and v4's
features come from `<M3_RUN_ID>`. A model version is immutable, so the script stops if `models/xgboost/v4/` has any object. It prints:

```
Model xgboost/v4: 4 files, MLflow run <run id>, commit <commit>
Uploaded models/xgboost/v4/config.yaml
Uploaded models/xgboost/v4/metadata.json
Uploaded models/xgboost/v4/metrics.json
Uploaded models/xgboost/v4/model.json
Manifest entry appended to manifests/model_versions.jsonl. Model stored under gs://<BUCKET>/models/xgboost/v4/
```

## M4-4. Check what was written

```bash
gcloud storage ls -r "gs://<BUCKET>/m4/processed/2026/"            # six objects
gcloud storage ls -r "gs://<BUCKET>/models/xgboost/"               # v3 (unchanged) and v4
gcloud storage cat "gs://<BUCKET>/manifests/raw_files_2026.jsonl" | wc -l        # 18
gcloud storage cat "gs://<BUCKET>/manifests/dataset_versions.jsonl" | tail -n 1  # the 2026 record
gcloud storage cat "gs://<BUCKET>/manifests/model_versions.jsonl" | tail -n 1    # the v4 record
```

The stored files must hash to what the records say, and the earlier manifest lines must be unchanged:

```bash
gcloud storage cat "gs://<BUCKET>/m4/processed/2026/features_2026.parquet" | sha256sum         # 29610ec23c6c8266e5e7fb65cf69cca65052684ce0c2630f1fde373bf12a1c71
gcloud storage cat "gs://<BUCKET>/models/xgboost/v4/model.json" | sha256sum                    # 8893efd11f33fd608f0fe199f37136438ef94d83ca531e484af391c741c13cd3
N=$(wc -l < "$SAVE/dataset_versions_before.jsonl")
gcloud storage cat "gs://<BUCKET>/manifests/dataset_versions.jsonl" | head -n "$N" | cmp - "$SAVE/dataset_versions_before.jsonl" && echo "M3 dataset lines unchanged"
N=$(wc -l < "$SAVE/model_versions_before.jsonl")
gcloud storage cat "gs://<BUCKET>/manifests/model_versions.jsonl" | head -n "$N" | cmp - "$SAVE/model_versions_before.jsonl" && echo "M3 model lines unchanged"
```

The 2026 dataset record has `dataset_kind` `m4_promotion_check_2026`, `row_counts` `{"promotion_check_2026": 29527}`, a `raw_data_version` that equals
the SHA-256 of `manifests/raw_files_2026.jsonl`, and six entries under `outputs`. The v4 model record has the experiment `m4_retraining`, the dataset run
`<M3_RUN_ID>` and an empty `metrics` (the M3 scores do not apply: 2024 is training data for v4; its 2026 and 2025 results are in `reports/m4/`).

## M4-5. If a run stops

Nothing is overwritten by a rerun: both scripts refuse to start when their targets exist. Find where the run stopped, remove only what it wrote (list first,
then delete) and run it again.

| The run stopped | What exists | Recovery |
|---|---|---|
| With `STOPPED:` before any upload (missing local file, snapshot object missing or different, target already exists) | nothing new | Fix the cause named in the message; run again. |
| During the uploads of `store_m4_data.py` | some of the six objects under `m4/processed/2026/`; no manifest lines | `gcloud storage ls -r "gs://<BUCKET>/m4/processed/2026/"`, check that `manifests/raw_files_2026.jsonl` does not exist, then `gcloud storage rm -r "gs://<BUCKET>/m4/processed/2026/"` and run again. |
| After `raw_files_2026.jsonl` was written, before the dataset record (or the append reported that the manifest changed meanwhile) | the six objects and `raw_files_2026.jsonl`; no 2026 line in `dataset_versions.jsonl` | Check with `gcloud storage cat "gs://<BUCKET>/manifests/dataset_versions.jsonl" \| tail -n 1`; remove the six objects and `manifests/raw_files_2026.jsonl`; run again. |
| During the uploads of `store_models.py` | some objects under `models/xgboost/v4/`; no line in `model_versions.jsonl` | Remove `models/xgboost/v4/` the same way; run again. |
| A manifest line is wrong after the run | the line | Do not edit a manifest by hand. Within 7 days the earlier generation is still there: `gcloud storage ls -a "gs://<BUCKET>/manifests/dataset_versions.jsonl"` lists the generations; copy the one you want back with `gcloud storage cp "gs://<BUCKET>/manifests/dataset_versions.jsonl#<GENERATION>" "gs://<BUCKET>/manifests/dataset_versions.jsonl"`. The `$SAVE` copies from M4-2 are the other way back. |

A deleted object is only a non-current version for 7 days (versioning on, a lifecycle rule deletes non-current versions at age 7 days), so the 7-day window
applies to every deletion above.

## M4-6. What the bucket holds

| Prefix | Contents | Recorded in |
|---|---|---|
| `raw/` | the 86 original files of the 2018-2025 dataset | `manifests/raw_files.jsonl` |
| `processed/` | the M3 stages: canonical hourly, 3-hour blocks, features, the splits and `scalers/scalers.json` | `manifests/dataset_versions.jsonl` |
| `metadata/` | `station_reference.csv` | `manifests/dataset_versions.jsonl` |
| `models/xgboost/v3/` | the M3 champion; `v4/` is added by M4-3 | `manifests/model_versions.jsonl` |
| `m4/snapshot_2026-12-11/` | the 2026 snapshot: 18 data files, `manifest.jsonl`, `_provenance/` (22 objects) | `manifests/raw_files_2026.jsonl` (the 18 data files) |
| `m4/processed/2026/` | the six files of M4-3 | `manifests/dataset_versions.jsonl` |
| `m4/coverage_check_2026-12-11/` | a first check of how far the 2026 data of the 12 stations reached (20 objects); not used by M4 | its own `manifest.jsonl` |
| `frozen/m3-20261019T213934Z/` | a copy of the M3 raw files, processed stages, manifests and metadata as they were when M3 was finished (98 objects), so a later rerun of an M3 store script cannot lose them | its own contents |
| `m4/loadtest_2026-12-13/` | the load test: the 200 raw Locust files (`raw/`) and the service image used on the VM, saved with `docker save` | `reports/m4/storage_checks.md` |
| `mlflow-backup/m3/`, `mlflow-backup/m4/` | the MLflow stores of M3, and of M4 just after the promotion decision | none (backup copies) |
| `mlflow-backup/m4-final/`, `mlflow-backup/m4-release3/` | the M4 store again after the rollback drill, and after the v4 error analysis; `m4-release3/` is the newest | `reports/m4/storage_checks.md` |

Two temporary holds protect `frozen/m3-…/` and `m4/snapshot_2026-12-11/`; they are released before the bucket is deleted at the end of the project, for example
`gcloud storage objects update -r "gs://<BUCKET>/frozen/m3-20261019T213934Z/" --no-temporary-hold` and the same for `m4/snapshot_2026-12-11/`.

---

# Milestone 4: the load test on two VMs

A **service VM** runs the forecast service in its container. A **load-generator VM** runs Locust in a container and calls the service VM's internal
address. Both are created as the Milestone 3 CPU VM was (section 4), with no GPU and no service account, because neither reads the bucket. Commands
marked **laptop** run in Git Bash from the repository root; the others run in an SSH session on the named VM.

| Name | Value |
|---|---|
| `<PROJECT_ID>` | the Google Cloud project |
| `<ZONE>` | `europe-west2-b` |
| `<COMMIT>` | the pushed commit both VMs check out |
| `<SERVICE_IP>` | the service VM's internal address (step L4) |
| `<VM_USER>` | your user name on the VMs (the part before `@` in the SSH prompt) |
| v4 bundle | `57899fe652a3858b70b0ce69d1d06ec416b84a264d4c681556cb78f0059c4beb` |
| v3 bundle | `748e6c5fd9c070d87404b842e4cb9e143d8dcdbc297956cc656baa222525b3e6` |

## L1. Before creating anything

1. **laptop:** commit and push. `git rev-parse HEAD` gives `<COMMIT>`.
2. Check that the budget alert of section 1 is still in place.

## L2. Create the VMs (laptop)

```bash
gcloud compute instances create pm25-service --project=<PROJECT_ID> --zone=<ZONE> --machine-type=n1-standard-8 --min-cpu-platform="Intel Skylake" --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --boot-disk-size=50GB --boot-disk-type=pd-balanced --no-service-account --no-scopes --labels=project=pm25-m4,purpose=loadtest
```

```bash
gcloud compute instances create pm25-loadgen --project=<PROJECT_ID> --zone=<ZONE> --machine-type=n1-standard-8 --min-cpu-platform="Intel Skylake" --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --boot-disk-size=50GB --boot-disk-type=pd-balanced --no-service-account --no-scopes --labels=project=pm25-m4,purpose=loadtest
```

Note the creation times:

```bash
gcloud compute instances list --filter="labels.project=pm25-m4" --format="table(name,creationTimestamp)"
```

## L3. Set up both VMs

Connect (one terminal for each):

```bash
gcloud compute ssh pm25-service --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute ssh pm25-loadgen --zone=<ZONE> --project=<PROJECT_ID>
```

On **both**:

```bash
sudo apt-get update && sudo apt-get install -y git python3 curl ca-certificates
```

```bash
curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $USER
```

Log out (`exit`) and connect again, then check that Docker works without `sudo`:

```bash
docker ps
```

It must print a header line. If it says `permission denied`, the new group has not taken effect: run the line below and try `docker ps` again.

```bash
sudo usermod -aG docker $USER && newgrp docker
```

Then:

```bash
git clone https://github.com/Dazzmondo/dh-PM2.5-forecast.git && cd dh-PM2.5-forecast && git checkout <COMMIT>
```

```bash
mkdir -p ~/records && { lscpu; python3 --version; docker --version; grep PRETTY_NAME /etc/os-release; git rev-parse HEAD; } > ~/records/machine.txt && cat ~/records/machine.txt
```

## L4. Build and start

On the **service VM**:

```bash
docker build -f Dockerfile.serving -t pm25-service --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
```

```bash
export SERVICE_IP=$(hostname -I | awk '{print $1}'); echo $SERVICE_IP
```

```bash
python3 src/m4_deploy.py up --bundle-sha256 57899fe652a3858b70b0ce69d1d06ec416b84a264d4c681556cb78f0059c4beb --host $SERVICE_IP --workers 1 --reports reports/m4/loadtest/vm/v4_w1
```

Start the resource records (`vmstat` once a second; `docker stats` about every 7 s, as the command itself takes about 2 s):

```bash
nohup vmstat -t -n 1 > ~/records/vmstat.log 2>&1 & echo $! > ~/records/vmstat.pid
```

```bash
nohup sh -c 'while true; do date -u +%FT%TZ; docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}}" pm25-service; sleep 5; done' > ~/records/dockerstats.log 2>&1 & echo $! > ~/records/dockerstats.pid
```

On the **load-generator VM** (the container uses the VM's network directly, so no Docker network layer sits on the client side):

```bash
docker run -d --name loadgen --network host -v "$PWD:/work" -w /work python:3.14.2-slim sleep infinity
```

```bash
docker exec loadgen pip install --no-cache-dir -c requirements.txt locust numpy
```

```bash
export SERVICE_IP=<SERVICE_IP>; docker exec loadgen python -c "import urllib.request as u; print(u.urlopen('http://$SERVICE_IP:8000/model').read()[:120])"
```

```bash
nohup vmstat -t -n 1 > ~/records/vmstat.log 2>&1 & echo $! > ~/records/vmstat.pid
```

Define the sweep (one run of 70 s for each request kind and number of users; the first 10 s are discarded):

```bash
sweep() { MODEL=$1; W=$2; shift 2; mkdir -p processed_data/m4/loadtest; for KIND in single batch; do for U in "$@"; do RUN=${MODEL}_w${W}_${KIND}_u${U}; echo "$(date -u +%FT%TZ) start $RUN" | tee -a ~/records/runs.log; docker exec -e REQUEST_KIND=$KIND loadgen locust -f loadtest/locustfile.py --headless --processes 4 --users $U --spawn-rate $U --run-time 70s --host http://$SERVICE_IP:8000 --csv processed_data/m4/loadtest/$RUN --only-summary; RC=$?; echo "$(date -u +%FT%TZ) end $RUN exit=$RC" | tee -a ~/records/runs.log; done; done; }
```

## L5. The runs

Each configuration is started on the service VM and then measured from the load generator. Before replacing the container, keep its start-up and
error lines (every successful request is also logged, so those lines are left out):

| Step | Service VM | Load generator |
|---|---|---|
| 1 | (already running: v4, 1 worker) | `sweep v4 1 1 2 4 8 16 32 64` |
| 2 | save the log `v4_w1`; start v4 with 2 workers | `sweep v4 2 1 2 4 8 16 32 64` |
| 3 | save the log `v4_w2`; start v4 with 4 workers | `sweep v4 4 1 2 4 8 16 32 64` |
| 4 | save the log `v4_w4`; start v3 with 1 worker | `sweep v3 1 1 4 16 64` |

Save the log (change the name each time):

```bash
docker logs pm25-service 2>&1 | grep -v '" 200 ' > ~/records/service_log_v4_w1.txt
```

Start the next configuration (change `--workers`, the bundle hash and the `--reports` folder each time):

```bash
python3 src/m4_deploy.py up --bundle-sha256 57899fe652a3858b70b0ce69d1d06ec416b84a264d4c681556cb78f0059c4beb --host $SERVICE_IP --workers 2 --reports reports/m4/loadtest/vm/v4_w2
```

Each sweep of seven levels takes about 17 minutes, and the v3 pass about 10. After the v3 sweep, save its log as `service_log_v3_w1.txt`, before L6 replaces the container. Screenshot for `docs/images/m4_loadtest_cpu.png`: run
`docker stats --no-stream` on the service VM while a level with many users is running.

## L6. Rollback by redeployment, and the API page

The VM has no model registry, so this times the replacement of the running model, by bundle hash. It is not the laptop's alias drill. On the
**service VM** (the last line of each output is the wall-clock time of the whole command):

```bash
{ time python3 src/m4_deploy.py up --bundle-sha256 57899fe652a3858b70b0ce69d1d06ec416b84a264d4c681556cb78f0059c4beb --host $SERVICE_IP --reports reports/m4/loadtest/vm/redeploy_start_v4 ; } 2>&1 | tee ~/records/redeploy_start_v4.txt
```

```bash
{ time python3 src/m4_deploy.py up --bundle-sha256 748e6c5fd9c070d87404b842e4cb9e143d8dcdbc297956cc656baa222525b3e6 --host $SERVICE_IP --reports reports/m4/loadtest/vm/redeploy_to_v3 ; } 2>&1 | tee ~/records/redeploy_to_v3.txt
```

```bash
{ time python3 src/m4_deploy.py up --bundle-sha256 57899fe652a3858b70b0ce69d1d06ec416b84a264d4c681556cb78f0059c4beb --host $SERVICE_IP --reports reports/m4/loadtest/vm/redeploy_back_v4 ; } 2>&1 | tee ~/records/redeploy_back_v4.txt
```

Screenshot the three outputs for `docs/images/m4_rollback_drill.png`. Then, on the **laptop**, open a tunnel and visit `http://localhost:8000/docs`
(screenshot `docs/images/m4_service_docs.png`); `exit` closes it:

```bash
gcloud compute ssh pm25-service --zone=<ZONE> --project=<PROJECT_ID> -- -L 8000:<SERVICE_IP>:8000
```

## L7. Save everything, then delete

On the **service VM**:

```bash
kill $(cat ~/records/vmstat.pid) $(cat ~/records/dockerstats.pid)
```

```bash
docker image inspect pm25-service --format '{{.Id}}' > ~/records/image_id.txt && docker run --rm pm25-service cat /app/pip_freeze.txt > ~/records/pip_freeze.txt && docker save pm25-service | gzip > ~/pm25-service-image.tar.gz && sha256sum ~/pm25-service-image.tar.gz | tee ~/records/image_tar_sha256.txt && cp -r ~/records ~/service
```

On the **load-generator VM**:

```bash
kill $(cat ~/records/vmstat.pid); docker exec loadgen pip freeze > ~/records/pip_freeze.txt && cp -r ~/records ~/loadgen
```

On the **laptop** (the copy tool on Windows does not expand `~` on the VM, so the paths are given in full):

```bash
mkdir -p reports/m4/loadtest processed_data/m4/loadtest
```

```bash
gcloud compute scp --recurse pm25-service:/home/<VM_USER>/service ./reports/m4/loadtest/ --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute scp --recurse pm25-loadgen:/home/<VM_USER>/loadgen ./reports/m4/loadtest/ --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute scp --recurse pm25-service:/home/<VM_USER>/dh-PM2.5-forecast/reports/m4/loadtest/vm ./reports/m4/loadtest/ --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute scp --recurse pm25-loadgen:/home/<VM_USER>/dh-PM2.5-forecast/processed_data/m4/loadtest ./processed_data/m4/loadtest/ --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute scp pm25-service:/home/<VM_USER>/pm25-service-image.tar.gz ./processed_data/m4/loadtest/ --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
sha256sum processed_data/m4/loadtest/pm25-service-image.tar.gz; cat reports/m4/loadtest/service/image_tar_sha256.txt
```

The two hashes must match. Then build the tables and the figure (`docs/images/m4_loadtest_single_run.png`):

```bash
python loadtest/summarise.py
```

**Delete only after** the hashes match, the summary lists 50 runs, and the copied folders have been looked at. Deleting removes both disks: the
clones, the Docker images and containers, the full request logs and anything not copied above.

```bash
gcloud compute instances delete pm25-service pm25-loadgen --project=<PROJECT_ID> --zone=<ZONE> --delete-disks=all
```

Note the deletion time (`date -u`), and check Billing, Reports (label `project=pm25-m4`) the next day for the actual charge. The raw Locust files and
the image file stay in `processed_data/m4/loadtest/`, which git ignores; they go into the final backup to the bucket.

---

# Milestone 4: repeated load tests, open-loop test, load balancer and failover

`loadtest/run_tests.sh` runs the tests from the load-generator VM without attention: it restarts the service on the service VM(s) over SSH and
records `vmstat` and `docker stats` there. **Session 1** uses two VMs (5 repeats of the closed-loop sweep with 1, 2, 4 and 8 workers, then
open-loop runs with k6). **Session 2** uses three VMs and an internal load balancer (1 VM against 2 VMs, then failover with the load
generator's connections kept open and with a new connection for every request). Placeholders are those of
the first load test; `<REGION>` is `europe-west2`. A session costs money until the VMs are deleted, including while it sits finished.

## R1. Before creating anything

**laptop:** commit and push; `git rev-parse HEAD` gives `<COMMIT>`. Check that the budget alert is still in place.

## R2. Create and set up the VMs

Create `pm25-service` and `pm25-loadgen` with the two commands of L2. For session 2 also create `pm25-service2` with the `pm25-service` command
under its new name, then tag both service VMs so that the health check can reach them:

```bash
gcloud compute instances add-tags pm25-service --tags=pm25-backend --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute instances add-tags pm25-service2 --tags=pm25-backend --zone=<ZONE> --project=<PROJECT_ID>
```

Set up every VM as in L3, also installing `tmux` on the load generator (`sudo apt-get install -y tmux`). On each **service VM**, build the image
(the first command of L4). On the **load generator**, start the Locust container (the first two commands of L4's load-generator part).

## R3. A temporary key from the load generator to the service VMs

The key exists only on these VMs and is deleted with them. On the **load generator**:

```bash
ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/pm25_run && cat ~/.ssh/pm25_run.pub
```

On each **service VM**, add the line it printed (keep the quotes):

```bash
echo '<PUBLIC_KEY_LINE>' >> ~/.ssh/authorized_keys
```

Check from the **load generator**, once for each service VM's internal address; it must print the VM's name:

```bash
ssh -i ~/.ssh/pm25_run -o StrictHostKeyChecking=accept-new <SERVICE_IP> hostname
```

## R4. The load balancer (session 2 only, laptop)

A regional internal passthrough Network Load Balancer: one address that spreads connections over the VMs that pass the health check.

```bash
gcloud compute firewall-rules create pm25-allow-health --network=default --direction=INGRESS --action=ALLOW --rules=tcp:8000 --source-ranges=35.191.0.0/16,130.211.0.0/22 --target-tags=pm25-backend --project=<PROJECT_ID>
```

```bash
gcloud compute instance-groups unmanaged create pm25-group --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute instance-groups unmanaged add-instances pm25-group --instances=pm25-service,pm25-service2 --zone=<ZONE> --project=<PROJECT_ID>
```

Run the health check command in **PowerShell**, not Git Bash: Git Bash rewrites `/health` into a Windows folder path and the command is
rejected. `gcloud.cmd` is used because PowerShell may block the `gcloud` script form.

```powershell
gcloud.cmd compute health-checks create http pm25-health --region=<REGION> --port=8000 --request-path=/health --check-interval=5s --timeout=5s --unhealthy-threshold=2 --healthy-threshold=2 --project=<PROJECT_ID>
```

```bash
gcloud compute backend-services create pm25-backend --load-balancing-scheme=internal --protocol=TCP --region=<REGION> --health-checks=pm25-health --health-checks-region=<REGION> --project=<PROJECT_ID>
```

```bash
gcloud compute backend-services add-backend pm25-backend --instance-group=pm25-group --instance-group-zone=<ZONE> --region=<REGION> --project=<PROJECT_ID>
```

```bash
gcloud compute forwarding-rules create pm25-lb --load-balancing-scheme=internal --network=default --subnet=default --region=<REGION> --ip-protocol=TCP --ports=8000 --backend-service=pm25-backend --project=<PROJECT_ID>
```

```bash
gcloud compute forwarding-rules describe pm25-lb --region=<REGION> --project=<PROJECT_ID> --format="value(IPAddress)"
```

The last command prints `<BALANCER_IP>`. Once the script has started the services, both VMs should be `HEALTHY`:

```bash
gcloud compute backend-services get-health pm25-backend --region=<REGION> --project=<PROJECT_ID>
```

## R5. Run

**Session 2 only, on the load generator, before starting.** Half of the failover runs open a new connection for every request. A closed
connection keeps its port reserved for about 60 s, which at several hundred requests a second would use up every port. This lets Linux reuse
closed connections sooner and widens the port range; it changes only the test machine and goes when the VM is deleted:

```bash
sudo sysctl -w net.ipv4.tcp_tw_reuse=1 net.ipv4.ip_local_port_range="1024 65535" | tee ~/records/sysctl.txt
```

On the **load generator**, start `tmux` first, so that a lost connection does not stop the run:

```bash
cd ~/dh-PM2.5-forecast && tmux new -s pm25
```

Session 1:

```bash
bash loadtest/run_tests.sh session1 <SERVICE_IP>
```

Session 2 (`<WORKERS>` and `<SINGLE_CAPACITY>` are the first two numbers in session 1's `choose.txt`):

```bash
bash loadtest/run_tests.sh session2 <BALANCER_IP> <SERVICE1_IP> <SERVICE2_IP> <WORKERS> <SINGLE_CAPACITY>
```

`Ctrl+B` then `D` leaves it running; `tmux attach -t pm25` returns to it. It ends with a line starting `DONE`, giving the number of runs and how
many exited with a failure.

## R6. Screenshots (after the runs, before deleting)

A steady load that records nothing, until `Ctrl+C`:

```bash
bash loadtest/run_tests.sh demo <ADDRESS> single 64
```

`<ADDRESS>` is the service VM in session 1 (`docker stats --no-stream` there shows the load) and the balancer in session 2. In session 2, the
balancer's page in the console shows each VM's health; `docker stop pm25-service` on one service VM shows it turn unhealthy while requests
continue, and `docker start pm25-service` brings it back. The console's CPU graph of each VM covers the whole session.

## R7. Save everything, then delete

On each **service VM** (stop nothing by hand: the script has stopped its records):

```bash
docker image inspect pm25-service --format '{{.Id}}' > ~/records/image_id.txt && docker run --rm pm25-service cat /app/pip_freeze.txt > ~/records/pip_freeze.txt && { lscpu; python3 --version; docker --version; grep PRETTY_NAME /etc/os-release; git -C ~/dh-PM2.5-forecast rev-parse HEAD; } > ~/records/machine.txt
```

Also keep the last container's start-up and error lines (the script saves the earlier ones before each restart) and the image:

```bash
docker logs pm25-service 2>&1 | grep -v '" 200 ' > ~/records/service_log_last.txt; docker save pm25-service | gzip > ~/pm25-service-image.tar.gz && sha256sum ~/pm25-service-image.tar.gz | tee ~/records/image_tar_sha256.txt
```

**laptop**, from the repository root; `<N>` is the session number. The image goes to `processed_data/` (git ignores it); compare its hash with
`image_tar_sha256.txt`:

```bash
mkdir -p processed_data/m4/loadtest_repeat/session<N> && gcloud compute scp pm25-service:/home/<VM_USER>/pm25-service-image.tar.gz ./processed_data/m4/loadtest_repeat/session<N>/ --zone=<ZONE> --project=<PROJECT_ID>
```

Then the records and results:

```bash
mkdir -p processed_data/m4 reports/m4/loadtest_repeat/session<N>/vm
```

```bash
gcloud compute scp --recurse pm25-loadgen:/home/<VM_USER>/dh-PM2.5-forecast/processed_data/m4/loadtest_repeat ./processed_data/m4/ --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute scp --recurse pm25-loadgen:/home/<VM_USER>/records ./reports/m4/loadtest_repeat/session<N>/loadgen --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute scp --recurse pm25-service:/home/<VM_USER>/records ./reports/m4/loadtest_repeat/session<N>/service --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute scp --recurse pm25-service:/home/<VM_USER>/dh-PM2.5-forecast/reports/m4/loadtest_repeat/vm ./reports/m4/loadtest_repeat/session<N>/ --zone=<ZONE> --project=<PROJECT_ID>
```

In session 2, repeat the last two for `pm25-service2`, into `session2/service2`. Then build the tables:

```bash
python loadtest/summarise.py --repeats
```

**Delete only after** the run count is right and the copied folders have been looked at. In session 2, delete the balancer first, in this order:

```bash
gcloud compute forwarding-rules delete pm25-lb --region=<REGION> --project=<PROJECT_ID>
```

```bash
gcloud compute backend-services delete pm25-backend --region=<REGION> --project=<PROJECT_ID>
```

```bash
gcloud compute health-checks delete pm25-health --region=<REGION> --project=<PROJECT_ID>
```

```bash
gcloud compute instance-groups unmanaged delete pm25-group --zone=<ZONE> --project=<PROJECT_ID>
```

```bash
gcloud compute firewall-rules delete pm25-allow-health --project=<PROJECT_ID>
```

Then the VMs (add `pm25-service2` in session 2). This removes their disks, with the temporary key:

```bash
gcloud compute instances delete pm25-service pm25-loadgen --project=<PROJECT_ID> --zone=<ZONE> --delete-disks=all
```
