# Compliance Planner Load Test Report

| Scenario | Description | n | Capacity (RPM / Calls) | Status Codes | Latency p50/p95/max (ms) | Retrieve p50/p95 (ms) | Rerank Shed | Violations | Reserved | Failed Checks |
|---|---|---:|---|---|---|---:|---:|---:|---|---|
| A | 25 concurrent, no chaos | 25 | 108/108 rpm / ~100 | 200:25 | 63865 / 64300 / 64302 | 3336.4 / 7760.0 | 21 | 0 | `0` | 0 |
| B | 50 concurrent, no chaos | 50 | 108/108 rpm / ~200 | 200:33, 429:17 | 64202 / 66941 / 66992 | 6147.8 / 12505.0 | 44 | 0 | `0` | 0 |
| C | 25 concurrent, mock-strong 30% 500 | 25 | 108/108 rpm / ~100 | 200:24, 429:1 | 64810 / 65022 / 65795 | 3277.8 / 7579.0 | 21 | 0 | `0` | 0 |
| D | 25 concurrent, mock-strong 100% 500 | 25 | 81/108 rpm / ~100 | 200:21, 429:4 | 64203 / 64734 / 64749 | 3277.4 / 6165.9 | 21 | 0 | `0` | 0 |
| E | 25 concurrent, mock-strong hangs 120s | 25 | 81/108 rpm / ~100 | 200:20, 429:5 | 69102 / 69298 / 69301 | 3254.4 / 7788.6 | 21 | 0 | `0` | 0 |
| F | 25 concurrent, tiny budget (~5 answers) | 25 | 108/108 rpm / ~100 | 200:5, 402:20 | 3895 / 8353 / 8874 | 3196.2 / 3232.3 | 21 | 0 | `0` | 0 |
| G | 40 concurrent, max_in_flight=10 | 40 | 108/108 rpm / ~160 | 200:10, 429:30 | 603 / 7738 / 63608 | 3246.8 / 4655.0 | 8 | 0 | `0` | 0 |

## Scenario Evidence & Failed Assertions

### Scenario A: 25 concurrent, no chaos
- Capacity: `available_rpm=108`, `healthy_after_chaos=108`, `calls_needed~=100`
- Fallbacks / non-ok attempts in logs: `15` (`{'mock-fast:ok': 30, 'mock-strong:ok': 15, 'mock-claude:ok': 30, 'mock-strong:RateLimitedError': 10, 'mock-claude:RateLimitedError': 5}`)
- Rerank shed count: `21`
- Usage delta: spent=`0.06378405`, in=`108422`, out=`4897` | ALL headers sum: cost=`0.06378405`, in=`108422`, out=`4897` | 200 body sum: cost=`0.063785`, in=`108422`, out=`4897`
- All assertions passed.

### Scenario B: 50 concurrent, no chaos
- Capacity: `available_rpm=108`, `healthy_after_chaos=108`, `calls_needed~=200`
- Fallbacks / non-ok attempts in logs: `29` (`{'mock-fast:ok': 46, 'mock-strong:ok': 17, 'mock-claude:ok': 36, 'mock-strong:RateLimitedError': 16, 'mock-claude:RateLimitedError': 13}`)
- Rerank shed count: `44`
- Usage delta: spent=`0.07725980`, in=`146179`, out=`7608` | ALL headers sum: cost=`0.07725980`, in=`146179`, out=`7608` | 200 body sum: cost=`0.076343`, in=`142449`, out=`6418`
- All assertions passed.

### Scenario C: 25 concurrent, mock-strong 30% 500
- Capacity: `available_rpm=108`, `healthy_after_chaos=108`, `calls_needed~=100`
- Fallbacks / non-ok attempts in logs: `29` (`{'mock-fast:ok': 35, 'mock-strong:ok': 10, 'mock-claude:ok': 27, 'mock-strong:ProviderServerError': 4, 'mock-strong:RateLimitedError': 14, 'mock-claude:RateLimitedError': 11}`)
- Rerank shed count: `21`
- Usage delta: spent=`0.05485295`, in=`104618`, out=`4735` | ALL headers sum: cost=`0.05485295`, in=`104618`, out=`4735` | 200 body sum: cost=`0.054802`, in=`104400`, out=`4665`
- All assertions passed.

### Scenario D: 25 concurrent, mock-strong 100% 500
- Capacity: `available_rpm=108`, `healthy_after_chaos=81`, `calls_needed~=100`
- Fallbacks / non-ok attempts in logs: `37` (`{'mock-fast:ok': 32, 'mock-strong:breaker_open': 21, 'mock-claude:ok': 31, 'mock-strong:ProviderServerError': 5, 'mock-claude:RateLimitedError': 11}`)
- Rerank shed count: `21`
- Usage delta: spent=`0.06996815`, in=`93303`, out=`4377` | ALL headers sum: cost=`0.06996815`, in=`93303`, out=`4377` | 200 body sum: cost=`0.069754`, in=`92425`, out=`4097`
- All assertions passed.

### Scenario E: 25 concurrent, mock-strong hangs 120s
- Capacity: `available_rpm=108`, `healthy_after_chaos=81`, `calls_needed~=100`
- Fallbacks / non-ok attempts in logs: `36` (`{'mock-fast:ok': 31, 'mock-strong:ProviderTimeoutError': 5, 'mock-strong:breaker_open': 10, 'mock-claude:ok': 29, 'mock-strong:RateLimitedError': 10, 'mock-claude:RateLimitedError': 11}`)
- Rerank shed count: `21`
- Usage delta: spent=`0.08000820`, in=`118592`, out=`4247` | ALL headers sum: cost=`0.08000820`, in=`118592`, out=`4247` | 200 body sum: cost=`0.077020`, in=`112051`, out=`3897`
- All assertions passed.

### Scenario F: 25 concurrent, tiny budget (~5 answers)
- Capacity: `available_rpm=108`, `healthy_after_chaos=108`, `calls_needed~=100`
- Fallbacks / non-ok attempts in logs: `0` (`{'mock-fast:ok': 5, 'mock-strong:ok': 5, 'mock-claude:ok': 5}`)
- Rerank shed count: `21`
- Usage delta: spent=`0.01378950`, in=`27121`, out=`2379` | ALL headers sum: cost=`0.01378950`, in=`27121`, out=`2379` | 200 body sum: cost=`0.012711`, in=`22737`, out=`979`
- All assertions passed.

### Scenario G: 40 concurrent, max_in_flight=10
- Capacity: `available_rpm=108`, `healthy_after_chaos=108`, `calls_needed~=160`
- Fallbacks / non-ok attempts in logs: `0` (`{'mock-fast:ok': 10, 'mock-strong:ok': 10, 'mock-claude:ok': 10}`)
- Rerank shed count: `8`
- Usage delta: spent=`0.02485845`, in=`44391`, out=`1944` | ALL headers sum: cost=`0.02485845`, in=`44391`, out=`1944` | 200 body sum: cost=`0.024859`, in=`44391`, out=`1944`
- All assertions passed.

## What Broke / Observed Behaviour

- Zero assertion failures across all scenarios A-G.
- **Scenario C chaos injection (30% 500 on `mock-strong`)**: mock injected `4` HTTP 500 errors; planner logs recorded `29` non-ok/fallback attempts; status counts `{'200': 24, '429': 1}`.
- **Scenario D total outage (100% 500 on `mock-strong`)**: `mock-strong` breaker transitioned to `OPEN`; status counts `{'200': 21, '429': 4}` (fallback to `mock-claude` and `mock-fast`).
- **Scenario E slow hang (`120s` on `mock-strong`)**: requests timed out at model `timeout_s=5s` and fell back to healthy models; status counts `{'200': 20, '429': 5}`, max latency `69301ms`.
- **Scenario F tiny global budget**: `5` succeeded and `20` stopped cleanly with `402 budget_exhausted`; `/v1/usage` spent `0.01378950` <= total `0.018`.
- **Scenario G admission cap (`max_in_flight=10`, 40 concurrent)**: `30` rejected cleanly with `429 overloaded` and 0 `5xx`.
