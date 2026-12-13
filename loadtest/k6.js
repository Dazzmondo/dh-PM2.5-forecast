// Open-loop load generator for the forecast service (k6): requests start at a fixed rate, whether or not earlier ones have returned.
//
// Run by loadtest/run_tests.sh inside the grafana/k6 image. Settings come from environment variables:
//   BASE       service or load balancer address, e.g. http://10.0.0.2:8000
//   KIND       `single` (POST /predict for IE0028A) or `batch` (POST /predict/batch for all 17 stations)
//   RATE       requests per second
//   WARMUP_S   seconds sent but not counted (tag phase=warmup)        MEASURE_S  seconds counted (tag phase=measured)
//   OUT        file for the JSON summary
//   NEW_CONNECTIONS  `1` = a new connection for every request (a load balancer then chooses a machine for each one); otherwise the
//              clients keep their connections open
// The bodies are those of locustfile.py and single_request_baseline.py: made-up, gamma(3, 3) PM2.5 values on eight consecutive
// blocks, new values for each request. Up to 500 simulated clients; a request that could not be started because all were busy is
// counted in `dropped_iterations`.
import http from 'k6/http';
import { randomSeed } from 'k6';
import exec from 'k6/execution';

const STATIONS = ['DK0034A', 'ES0118A', 'ES1525A', 'FR04002', 'FR04058', 'GB0566A', 'GB0567A', 'GB0620A', 'GB1060A',
  'GR0003A', 'GR0039A', 'IE0028A', 'IE004BP', 'IE005AP', 'IE005CP', 'IE007CP', 'IE009GY'];
const SINGLE_STATION = 'IE0028A';
// eight 3-hour blocks ending at 2026-06-15 12:00 UTC
const STARTS = [...Array(8).keys()].map((i) =>
  new Date(Date.UTC(2026, 5, 14, 15 + 3 * i)).toISOString().replace('.000Z', 'Z'));

const KIND = __ENV.KIND || 'single';
const WARMUP_S = Number(__ENV.WARMUP_S || 10);
const MEASURE_S = Number(__ENV.MEASURE_S || 60);
const CLIENTS = 500;

export const options = {
  discardResponseBodies: true,
  noConnectionReuse: __ENV.NEW_CONNECTIONS === '1',
  scenarios: {
    fixed_rate: {
      executor: 'constant-arrival-rate', rate: Number(__ENV.RATE), timeUnit: '1s',
      duration: `${WARMUP_S + MEASURE_S}s`, preAllocatedVUs: CLIENTS, maxVUs: CLIENTS,
    },
  },
  summaryTrendStats: ['count', 'avg', 'med', 'p(95)', 'p(99)', 'max'],
  // always-true thresholds: they only make k6 report the measured phase separately
  thresholds: {
    'http_req_duration{phase:measured}': ['max>=0'],
    'http_reqs{phase:measured}': ['count>=0'],
    'http_req_failed{phase:measured}': ['rate>=0'],
  },
};

let seeded = false;

// a gamma(3, 3) value: the sum of three exponentials with scale 3
function pm25() {
  return -3 * Math.log((1 - Math.random()) * (1 - Math.random()) * (1 - Math.random()));
}

function body(station) {
  return { station_id: station, blocks: STARTS.map((s) => ({ block_start_utc: s, pm25_mean: pm25() })) };
}

export default function () {
  if (!seeded) {
    randomSeed(exec.vu.idInTest);
    seeded = true;
  }
  const phase = Date.now() - exec.scenario.startTime < WARMUP_S * 1000 ? 'warmup' : 'measured';
  const path = KIND === 'single' ? '/predict' : '/predict/batch';
  const payload = KIND === 'single' ? body(SINGLE_STATION) : { requests: STATIONS.map(body) };
  http.post(`${__ENV.BASE}${path}`, JSON.stringify(payload),
    { headers: { 'Content-Type': 'application/json' }, tags: { phase } });
}

export function handleSummary(data) {
  return { [__ENV.OUT]: JSON.stringify({ measure_s: MEASURE_S, ...data }, null, 1) };
}
