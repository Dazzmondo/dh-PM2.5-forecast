#!/usr/bin/env bash
# Runs the repeated load tests from the load-generator VM, unattended (docs/GCP_RUNBOOK.md, "Repeated load tests").
#
# USAGE (from the repository root on the load-generator VM, inside tmux, with the `loadgen` container running):
#   bash loadtest/run_tests.sh session1 <SERVICE_IP>
#       5 repeats of the closed-loop sweep (v4 with 1, 2, 4, 8 workers, then v3), then the open-loop runs with k6
#   bash loadtest/run_tests.sh session2 <BALANCER_IP> <SERVICE1_IP> <SERVICE2_IP> <WORKERS> <SINGLE_CAPACITY>
#       5 repeats of 1 VM and 2 VMs behind the load balancer, then the failover runs: a killed service and a model swap, each with the
#       load generator keeping its connections open (keep) and opening a new one for every request (new)
#       (WORKERS and SINGLE_CAPACITY are the two values session 1 writes to choose.txt)
#   bash loadtest/run_tests.sh demo <ADDRESS> <single|batch> <USERS>
#       a steady load until Ctrl+C, for screenshots; nothing is recorded
# The script restarts the service on the service VM(s) over SSH with the temporary key in $KEY, and records vmstat and docker stats
# there. It stops if a service cannot be restarted. A run with failed requests is recorded and the script carries on.
# The settings below can be overridden from the environment; this is for rehearsal only, the measured runs use the defaults.
#
# OUTPUT: processed_data/m4/loadtest_repeat/session1|session2/   raw Locust and k6 files, run log, choose.txt, share.csv, events.csv
set -u -o pipefail

REPEATS=${REPEATS:-5}
CONFIGS=${CONFIGS:-"v4:1 v4:2 v4:4 v4:8 v3:1"}          # model:workers, in the order of each repeat
LEVELS=${LEVELS:-"1 2 4 8 16 32 64"}
EXTRA_LEVELS_8=${EXTRA_LEVELS_8:-"128"}                 # added for 8 workers
V3_LEVELS=${V3_LEVELS:-"1 4 16 64"}
LB_LEVELS=${LB_LEVELS:-"1 2 4 8 16 32 64 128 256"}
OPEN_PCTS=${OPEN_PCTS:-"25 50 70 90 100 110"}
WARMUP_S=10                                             # as in locustfile.py
MEASURE_S=${MEASURE_S:-60}
FAILOVER_S=${FAILOVER_S:-180}                           # measured seconds of a failover run
STOP_AT_S=${STOP_AT_S:-60}                              # into the measured window
RESTORE_AT_S=${RESTORE_AT_S:-120}
SETTLE_S=${SETTLE_S:-30}                                # wait for the balancer's health check after a change
K6_IMAGE=${K6_IMAGE:-grafana/k6:2.4.0}
KEY=${KEY:-$HOME/.ssh/pm25_run}
REPO=${REPO:-dh-PM2.5-forecast}                         # the clone's folder in the home folder of each service VM
OUT=${OUT:-processed_data/m4/loadtest_repeat}
SHA_V4=57899fe652a3858b70b0ce69d1d06ec416b84a264d4c681556cb78f0059c4beb
SHA_V3=748e6c5fd9c070d87404b842e4cb9e143d8dcdbc297956cc656baa222525b3e6

now() { date -u +%FT%T.%3NZ; }
log() { echo "$(now) $*" | tee -a "$LOG"; }
die() { log "STOPPED: $*"; exit 1; }
on() { ssh -n -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$1" "$2"; }   # run a command on a service VM

records_start() {   # vmstat and docker stats on one service VM
    on "$1" "mkdir -p ~/records
        nohup vmstat -t -n 1 >> ~/records/vmstat.log 2>&1 < /dev/null & echo \$! > ~/records/vmstat.pid
        nohup sh -c 'while true; do date -u +%FT%TZ; docker stats --no-stream --format \"{{.Name}},{{.CPUPerc}},{{.MemUsage}}\" pm25-service; sleep 5; done' >> ~/records/dockerstats.log 2>&1 < /dev/null & echo \$! > ~/records/dockerstats.pid" \
        || die "cannot start the records on $1"
}
records_stop() { on "$1" 'kill $(cat ~/records/vmstat.pid) $(cat ~/records/dockerstats.pid) 2>/dev/null'; }

deploy() {   # deploy <vm> <v3|v4> <workers> <label> <address the port is published on>
    local sha=$SHA_V4; [ "$2" = v3 ] && sha=$SHA_V3
    log "deploy $1 $2 workers=$3 ($4)"
    # keep the old container's start-up and error lines first (successful requests are left out)
    on "$1" "cd $REPO && mkdir -p ~/records && { docker logs pm25-service 2>&1 | grep -v '\" 200 ' > ~/records/service_log_before_$4.txt; true; } &&
        python3 src/m4_deploy.py up --bundle-sha256 $sha --host $5 --workers $3 --reports reports/m4/loadtest_repeat/vm/$4" \
        2>&1 | tee -a "$LOG" || die "the service on $1 did not restart"
}

locust_run() {   # locust_run <address> <folder> <run name> <single|batch> <users>
    mkdir -p "$2"
    log "start $3 ($2)"
    docker exec -e REQUEST_KIND="$4" loadgen locust -f loadtest/locustfile.py --headless --processes 4 --users "$5" --spawn-rate "$5" \
        --run-time $((WARMUP_S + MEASURE_S))s --host "http://$1:8000" --csv "$2/$3" --only-summary > "$2/$3.log" 2>&1
    log "end $3 exit=$?"
}

k6_run() {   # k6_run <address> <folder> <run name> <single|batch> <rate> <measured seconds> [extra k6 options]
    local address=$1 folder=$2 name=$3 kind=$4 rate=$5 seconds=$6; shift 6
    mkdir -p "$folder"
    log "start $name rate=$rate ($folder)"
    docker run --rm --network host --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
        -e BASE="http://$address:8000" -e KIND="$kind" -e RATE="$rate" -e WARMUP_S=$WARMUP_S -e MEASURE_S="$seconds" \
        -e OUT="$folder/$name.json" -e NEW_CONNECTIONS="${NEW_CONNECTIONS:-0}" -e K6_CSV_TIME_FORMAT=unix_milli "$K6_IMAGE" run --quiet "$@" loadtest/k6.js > "$folder/$name.log" 2>&1
    log "end $name exit=$?"
}

choose() {   # from the closed-loop runs: the worker count for the later tests and its capacities (design rules 5 and 6)
    python3 - "$1" <<'EOF'
import csv, re, statistics, sys
from pathlib import Path
runs = {}
for path in Path(sys.argv[1]).rglob("v4_w*_stats.csv"):
    m = re.match(r"v4_w(\d+)_(single|batch)_u(\d+)_stats\.csv$", path.name)
    if not m:
        continue
    with open(path, newline="") as f:
        total = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    runs.setdefault((int(m[1]), m[2], int(m[3])), []).append(
        (float(total["Requests/s"]), float(total["95%"]), int(total["Failure Count"])))
capacity = {}
for (workers, kind, _), values in runs.items():
    throughput, p95 = statistics.median(v[0] for v in values), statistics.median(v[1] for v in values)
    if p95 < 100 and not any(v[2] for v in values):
        capacity[workers, kind] = max(capacity.get((workers, kind), 0), throughput)
batch = {w: c for (w, kind), c in capacity.items() if kind == "batch"}
if not batch:
    sys.exit("no worker count meets the target for batch requests")
chosen = min(w for w, c in batch.items() if c >= 0.95 * max(batch.values()))
if (chosen, "single") not in capacity:
    sys.exit(f"{chosen} workers never meets the target for single requests")
for key in sorted(capacity):
    print(f"# workers={key[0]} {key[1]} capacity={capacity[key]:.1f}", file=sys.stderr)
print(chosen, round(capacity[chosen, "single"], 1), round(capacity[chosen, "batch"], 1))
EOF
}

percent_of() { python3 -c "print(max(1, round($1 * $2 / 100)))"; }

versions() {   # record what the load generator ran
    { echo "k6 image: $(docker image inspect "$K6_IMAGE" --format '{{index .RepoDigests 0}}')"; docker exec loadgen pip freeze; } > "$1/loadgen_versions.txt"
}

session1() {
    local svc=$1 base=$OUT/session1 r config model workers kind users levels pct chosen single batch
    mkdir -p "$base"; LOG=$base/runs.log
    docker pull -q "$K6_IMAGE" > /dev/null || die "cannot pull $K6_IMAGE"
    versions "$base"
    records_start "$svc"
    vmstat -t -n 1 >> "$base/loadgen_vmstat.log" & local vmstat_pid=$!
    trap "records_stop $svc; kill $vmstat_pid 2>/dev/null" EXIT
    for r in $(seq 1 "$REPEATS"); do
        for config in $CONFIGS; do
            model=${config%:*}; workers=${config#*:}
            deploy "$svc" "$model" "$workers" "r${r}_${model}_w${workers}" "$svc"
            levels=$LEVELS
            [ "$workers" = 8 ] && levels="$LEVELS $EXTRA_LEVELS_8"
            [ "$model" = v3 ] && levels=$V3_LEVELS
            for kind in single batch; do
                for users in $levels; do
                    locust_run "$svc" "$base/closed/r$r" "${model}_w${workers}_${kind}_u${users}" "$kind" "$users"
                done
            done
        done
    done
    read -r chosen single batch <<< "$(choose "$base/closed" 2> >(tee -a "$LOG" >&2))"
    [ -n "${batch:-}" ] || die "no worker count could be chosen"
    echo "$chosen $single $batch" > "$base/choose.txt"
    log "chosen: workers=$chosen single capacity=$single batch capacity=$batch"
    deploy "$svc" v4 "$chosen" "open_v4_w$chosen" "$svc"
    for r in $(seq 1 "$REPEATS"); do
        for kind in single batch; do
            local capacity=$single; [ $kind = batch ] && capacity=$batch
            for pct in $OPEN_PCTS; do
                k6_run "$svc" "$base/open/r$r" "v4_w${chosen}_${kind}_p${pct}" "$kind" "$(percent_of "$capacity" "$pct")" "$MEASURE_S"
            done
        done
    done
    log "DONE session1: $(grep -c ' end ' "$LOG") runs, $(grep ' end ' "$LOG" | grep -vc 'exit=0') with a non-zero exit"
}

served() { on "$1" "docker logs --since $2 pm25-service 2>&1 | grep -c '\"POST /predict'; true"; }   # requests a VM served since a time

session2() {
    local lb=$1 svc1=$2 svc2=$3 workers=$4 single=$5 base=$OUT/session2 r vms kind users t case rate conn run new
    mkdir -p "$base"; LOG=$base/runs.log
    docker pull -q "$K6_IMAGE" > /dev/null || die "cannot pull $K6_IMAGE"
    versions "$base"
    records_start "$svc1"; records_start "$svc2"
    vmstat -t -n 1 >> "$base/loadgen_vmstat.log" & local vmstat_pid=$!
    trap "records_stop $svc1; records_stop $svc2; kill $vmstat_pid 2>/dev/null" EXIT
    deploy "$svc1" v4 "$workers" lb_vm1 0.0.0.0
    deploy "$svc2" v4 "$workers" lb_vm2 0.0.0.0
    [ -f "$base/share.csv" ] || echo "repeat,vms,run,served_vm1,served_vm2" > "$base/share.csv"
    for r in $(seq 1 "$REPEATS"); do
        for vms in 1 2; do
            # one VM behind the balancer = the second service stopped, so that the health check takes it out
            if [ $vms = 1 ]; then on "$svc2" "docker stop pm25-service" > /dev/null; else on "$svc2" "docker start pm25-service" > /dev/null; fi
            sleep "$SETTLE_S"
            for kind in single batch; do
                for users in $LB_LEVELS; do
                    t=$(now)
                    locust_run "$lb" "$base/lb/r$r/vm$vms" "v4_w${workers}_${kind}_u${users}" "$kind" "$users"
                    echo "$r,$vms,v4_w${workers}_${kind}_u${users},$(served "$svc1" "$t"),$(served "$svc2" "$t")" >> "$base/share.csv"
                done
            done
        done
    done
    rate=$(percent_of "$single" 50)
    [ -f "$base/events.csv" ] || echo "repeat,case,event,utc" > "$base/events.csv"
    for r in $(seq 1 "$REPEATS"); do
        for run in kill_keep swap_keep kill_new swap_new; do
            case=${run%_*}; conn=${run#*_}; new=0; [ $conn = new ] && new=1
            deploy "$svc1" v4 "$workers" "failover_r${r}_${run}_vm1" 0.0.0.0
            deploy "$svc2" v4 "$workers" "failover_r${r}_${run}_vm2" 0.0.0.0
            sleep "$SETTLE_S"
            local folder=$base/failover/r$r; mkdir -p "$folder"
            t=$(now); echo "$r,$run,load_start,$t" >> "$base/events.csv"
            NEW_CONNECTIONS=$new k6_run "$lb" "$folder" "$run" single "$rate" "$FAILOVER_S" --out "csv=$folder/$run.csv.gz" &
            local k6_pid=$! started=$SECONDS   # the stop and the restore are timed from here, however long each command takes
            sleep $((WARMUP_S + STOP_AT_S))
            echo "$r,$run,stop_begin,$(now)" >> "$base/events.csv"
            if [ $case = kill ]; then on "$svc2" "docker kill pm25-service" > /dev/null
            else deploy "$svc2" v3 "$workers" "failover_r${r}_${run}_to_v3" 0.0.0.0; fi
            echo "$r,$run,stop_done,$(now)" >> "$base/events.csv"
            local wait_s=$((started + WARMUP_S + RESTORE_AT_S - SECONDS)); [ $wait_s -gt 0 ] && sleep $wait_s
            local restored; restored=$(now); echo "$r,$run,restore_begin,$restored" >> "$base/events.csv"
            if [ $case = kill ]; then on "$svc2" "docker start pm25-service" > /dev/null
            else deploy "$svc2" v4 "$workers" "failover_r${r}_${run}_to_v4" 0.0.0.0; fi
            echo "$r,$run,restore_done,$(now)" >> "$base/events.csv"
            wait $k6_pid
            # the first request the restored VM served: how long the balancer took to send it traffic again
            echo "$r,$run,vm2_first_request,$(on "$svc2" "docker logs -t --since $restored pm25-service 2>&1 | grep -m1 '\"POST /predict' | cut -d' ' -f1")" >> "$base/events.csv"
        done
    done
    log "DONE session2: $(grep -c ' end ' "$LOG") runs, $(grep ' end ' "$LOG" | grep -vc 'exit=0') with a non-zero exit"
}

case "${1:-}" in
    session1) [ $# = 2 ] || { echo "usage: run_tests.sh session1 <SERVICE_IP>"; exit 2; }; session1 "$2" ;;
    session2) [ $# = 6 ] || { echo "usage: run_tests.sh session2 <BALANCER_IP> <SERVICE1_IP> <SERVICE2_IP> <WORKERS> <SINGLE_CAPACITY>"; exit 2; }
              session2 "$2" "$3" "$4" "$5" "$6" ;;
    demo)     [ $# = 4 ] || { echo "usage: run_tests.sh demo <ADDRESS> <single|batch> <USERS>"; exit 2; }
              echo "Steady load on $2 ($3, $4 users). Ctrl+C stops it."
              docker exec -it -e REQUEST_KIND="$3" loadgen locust -f loadtest/locustfile.py --headless --processes 4 --users "$4" \
                  --spawn-rate "$4" --host "http://$2:8000" ;;
    *)        echo "usage: run_tests.sh session1|session2|demo ..."; exit 2 ;;
esac
