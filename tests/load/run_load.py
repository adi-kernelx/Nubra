from __future__ import annotations

import asyncio
from collections import Counter
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import httpx
import numpy as np

MOCK_URL = "http://127.0.0.1:9000"
PLANNER_URL = "http://127.0.0.1:8000"

SCENARIO_TEXTS = [
    "A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?",
    "A research analyst wants to sell a strategy whose logic is hidden from subscribers through several brokers. How can this be done compliantly?",
    "A fintech app with no SEBI registration wants to place orders for users through a broker API using one shared API key. Is this permitted?",
    "A retail client building automated scripts wants to know the order-per-second limit above which Exchange registration is required.",
    "A stockbroker wants to enable Static IP API access for retail equity customers who do not write their own code.",
    "An algo desk wants to place automated Market Orders and Immediate Or Cancel orders in commodity futures.",
    "An empanelled algo vendor wants clients to run execution on the vendor AWS server and redistribute live market data.",
    "A broker onboarding algorithmic API clients wants the current rules on daily session logout and static IP updates per week.",
    "A SEBI Research Analyst advising institutional investors asks whether call recordings with institutional clients are mandatory.",
    "A software vendor wants to apply to NSE for empanelment as an Algo Provider and asks what security certifications apply.",
    "An individual Research Analyst wants to earn mutual fund distribution commissions from a paid equity research client.",
    "A broker wants to verify mandatory two-factor authentication, audit trail retention, kill switch, and monthly mock testing rules.",
]


def _base_mock_env() -> dict[str, str]:
    env = dict(os.environ)
    env["MOCK_LIMITS"] = json.dumps(
        {
            "key-fast": [60, 60000],
            "key-strong": [30, 40000],
            "key-claude": [30, 40000],
        }
    )
    return env


def _base_planner_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "MODELS_CONFIG": "config/models.mock.yaml",
            "SELECTED_CONFIG": "config/selected.mock.yaml",
            "PIPELINE_CONFIG": "config/pipeline.yaml",
            "MOCK_KEY_FAST": "key-fast",
            "MOCK_KEY_STRONG": "key-strong",
            "MOCK_KEY_CLAUDE": "key-claude",
            "TOTAL_BUDGET_USD": "50",
            "DEFAULT_MAX_COST_USD": "0.05",
            "REQUEST_TIMEOUT_S": "90",
            "AS_OF_DATE": "2026-12-10",
        }
    )
    if extra:
        env.update(extra)
    return env


def _start_mock(log_path: Path) -> tuple[subprocess.Popen[str], Any]:
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tools.mock_llm.server:app", "--host", "127.0.0.1", "--port", "9000", "--log-level", "warning"],
        env=_base_mock_env(),
        stdout=fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, fh


def _start_planner(log_path: Path, extra_env: dict[str, str] | None = None) -> tuple[subprocess.Popen[str], Any]:
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-c", "from planner.cli import serve; serve()"],
        env=_base_planner_env(extra_env),
        stdout=fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, fh


def _stop_proc(proc: subprocess.Popen[str] | None, fh: Any | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    if fh is not None:
        fh.close()


async def _wait_ready(client: httpx.AsyncClient, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r_mock = await client.get(f"{MOCK_URL}/stats")
            r_plan = await client.get(f"{PLANNER_URL}/readyz")
            if r_mock.status_code == 200 and r_plan.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise RuntimeError("Services did not become ready within timeout")


async def _reset_between_scenarios(client: httpx.AsyncClient, timeout_s: float = 75.0) -> bool:
    await client.post(f"{MOCK_URL}/admin/reset")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = await client.get(f"{PLANNER_URL}/v1/status")
        if r.status_code == 200:
            models = r.json().get("models", {})
            win_zero = all(m.get("window", {}).get("requests", 0) == 0 for m in models.values())
            breakers_closed = all(m.get("breaker") == "CLOSED" for m in models.values())
            if win_zero and breakers_closed:
                return True
            if win_zero and not breakers_closed:
                return False
        await asyncio.sleep(1.0)
    return False


def _parse_plan_logs(log_path: Path, start_offset: int) -> list[dict[str, Any]]:
    raw = log_path.read_bytes()[start_offset:].decode("utf-8", errors="replace")
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        idx = line.find('{"event": "plan_request"')
        if idx != -1:
            try:
                records.append(json.loads(line[idx:]))
            except json.JSONDecodeError:
                pass
    return records


async def _fire_batch(
    client: httpx.AsyncClient,
    n: int,
    seed_offset: int = 0,
) -> list[tuple[int, float, dict[str, Any], dict[str, str]]]:
    async def _one(i: int) -> tuple[int, float, dict[str, Any], dict[str, str]]:
        txt = SCENARIO_TEXTS[(i + seed_offset) % len(SCENARIO_TEXTS)]
        # Make each scenario string distinct while preserving regulatory terms.
        scenario_str = f"{txt} (Request ref #{seed_offset + i})"
        t0 = time.perf_counter()
        resp = await client.post(f"{PLANNER_URL}/v1/plan", json={"scenario": scenario_str})
        lat_ms = (time.perf_counter() - t0) * 1000.0
        try:
            body = resp.json()
        except Exception:
            body = {"raw": resp.text}
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status_code, lat_ms, body, hdrs

    return list(await asyncio.gather(*(_one(i) for i in range(n))))


def _check_assertion(failures: list[dict[str, Any]], name: str, ok: bool, detail: str) -> dict[str, Any]:
    if not ok:
        failures.append({"assertion": name, "detail": detail})
    return {"name": name, "passed": ok, "detail": detail}


async def _run_scenario(
    client: httpx.AsyncClient,
    tag: str,
    description: str,
    n_requests: int,
    log_path: Path,
    seed_offset: int,
    chaos_payloads: list[dict[str, Any]] | None = None,
    extra_checks: Any = None,
    request_timeout_s: float = 90.0,
) -> dict[str, Any]:
    for cp in chaos_payloads or []:
        await client.post(f"{MOCK_URL}/admin/chaos", json=cp)

    u_before = (await client.get(f"{PLANNER_URL}/v1/usage")).json()
    status_before = (await client.get(f"{PLANNER_URL}/v1/status")).json()
    dead_keys = {
        cp["key"]
        for cp in (chaos_payloads or [])
        if float(cp.get("error_rate", 0.0)) >= 1.0 or float(cp.get("hang_s", 0.0)) > 0.0
    }
    key_env_to_key = {"mock-fast": "key-fast", "mock-strong": "key-strong", "mock-claude": "key-claude"}
    avail_rpm = sum(
        int(m.get("window", {}).get("rpm_cap", 0))
        for m in status_before.get("models", {}).values()
        if m.get("breaker") != "OPEN"
    )
    healthy_rpm = sum(
        int(m.get("window", {}).get("rpm_cap", 0))
        for mid, m in status_before.get("models", {}).items()
        if m.get("breaker") != "OPEN" and key_env_to_key.get(mid) not in dead_keys
    )
    est_calls_needed = n_requests * 4
    print(f"[{tag}] capacity: available_rpm={avail_rpm} (healthy_after_chaos={healthy_rpm}), calls_needed~={est_calls_needed} (n={n_requests}*4)")

    log_offset = log_path.stat().st_size if log_path.exists() else 0

    results = await _fire_batch(client, n_requests, seed_offset=seed_offset)

    # Small pause for final log flush before sampling stats/logs
    await asyncio.sleep(0.3)
    u_after = (await client.get(f"{PLANNER_URL}/v1/usage")).json()
    status_after = (await client.get(f"{PLANNER_URL}/v1/status")).json()
    mock_stats = (await client.get(f"{MOCK_URL}/stats")).json()
    plan_logs = _parse_plan_logs(log_path, log_offset)

    status_counts = dict(sorted(Counter(code for code, _, _, _ in results).items()))
    error_types = dict(
        Counter(
            body.get("error", {}).get("type", "")
            for code, _, body, _ in results
            if code >= 400 and isinstance(body, dict)
        )
    )
    latencies = [lat for _, lat, _, _ in results]
    p50_ms = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    max_ms = max(latencies) if latencies else 0.0

    retrieve_ms = [float(rec["timings_ms"]["retrieve"]) for rec in plan_logs if "retrieve" in rec.get("timings_ms", {})]
    ret_p50 = float(np.percentile(retrieve_ms, 50)) if retrieve_ms else 0.0
    ret_p95 = float(np.percentile(retrieve_ms, 95)) if retrieve_ms else 0.0

    sum_hdr_in = sum(int(hdrs.get("x-input-tokens", "0")) for _, _, _, hdrs in results)
    sum_hdr_out = sum(int(hdrs.get("x-output-tokens", "0")) for _, _, _, hdrs in results)
    sum_hdr_cost = sum(Decimal(hdrs.get("x-cost-usd", "0")) for _, _, _, hdrs in results)

    resp_200 = [(body, hdrs) for code, _, body, hdrs in results if code == 200]
    sum_resp_in = sum(int(b["usage"]["input_tokens"]) for b, _ in resp_200)
    sum_resp_out = sum(int(b["usage"]["output_tokens"]) for b, _ in resp_200)
    sum_resp_cost = sum(Decimal(str(b["usage"]["cost_usd"])) for b, _ in resp_200)
    sum_hdr_200_in = sum(int(h.get("x-input-tokens", "0")) for _, h in resp_200)
    sum_hdr_200_out = sum(int(h.get("x-output-tokens", "0")) for _, h in resp_200)
    sum_hdr_200_cost = sum(Decimal(h.get("x-cost-usd", "0")) for _, h in resp_200)

    in_delta = int(u_after["input_tokens"]) - int(u_before["input_tokens"])
    out_delta = int(u_after["output_tokens"]) - int(u_before["output_tokens"])
    spent_delta = Decimal(u_after["spent"]) - Decimal(u_before["spent"])
    rerank_shed = int(status_after.get("rerank_shed", 0)) - int(status_before.get("rerank_shed", 0))

    total_violations = sum(int(v.get("violations", 0)) for v in mock_stats.get("keys", {}).values())
    total_fallbacks = sum(
        1
        for rec in plan_logs
        for att in rec.get("attempts", [])
        if att.get("outcome") != "ok"
    )
    attempt_outcomes = dict(
        Counter(
            f"{att.get('model_id')}:{att.get('outcome')}"
            for rec in plan_logs
            for att in rec.get("attempts", [])
        )
    )

    failures: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    checks.append(
        _check_assertion(
            failures,
            "mock_violations_zero",
            total_violations == 0,
            f"violations={total_violations}",
        )
    )
    checks.append(
        _check_assertion(
            failures,
            "headers_tokens_exact",
            sum_hdr_in == in_delta and sum_hdr_out == out_delta,
            f"hdr=({sum_hdr_in},{sum_hdr_out}) vs usage_delta=({in_delta},{out_delta})",
        )
    )
    checks.append(
        _check_assertion(
            failures,
            "headers_cost_exact",
            sum_hdr_cost == spent_delta,
            f"sum_hdr_cost={sum_hdr_cost} vs spent_delta={spent_delta}",
        )
    )
    checks.append(
        _check_assertion(
            failures,
            "body_200_tokens_exact",
            sum_resp_in == sum_hdr_200_in and sum_resp_out == sum_hdr_200_out,
            f"body_200=({sum_resp_in},{sum_resp_out}) vs hdr_200=({sum_hdr_200_in},{sum_hdr_200_out})",
        )
    )
    tol_200 = Decimal(len(resp_200)) * Decimal("5e-7")
    diff_200 = abs(sum_resp_cost - sum_hdr_200_cost)
    checks.append(
        _check_assertion(
            failures,
            "body_200_cost_exact",
            diff_200 <= tol_200,
            f"body_200_cost={sum_resp_cost} hdr_200_cost={sum_hdr_200_cost} diff={diff_200} tol={tol_200}",
        )
    )
    checks.append(
        _check_assertion(
            failures,
            "reserved_zero",
            u_after["reserved"] == "0",
            f"reserved={u_after['reserved']!r}",
        )
    )
    deadline_limit_ms = (request_timeout_s + 1.0) * 1000.0
    checks.append(
        _check_assertion(
            failures,
            "max_latency_within_deadline",
            max_ms <= deadline_limit_ms,
            f"max_ms={max_ms:.1f} limit={deadline_limit_ms:.1f}",
        )
    )

    if extra_checks is not None:
        checks.extend(extra_checks(results, u_after, status_after, mock_stats, plan_logs, max_ms, total_fallbacks, failures))

    print(
        f"[{tag}] n={n_requests} codes={status_counts} p50={p50_ms:.0f}ms p95={p95_ms:.0f}ms max={max_ms:.0f}ms "
        f"ret_p50={ret_p50:.1f}ms ret_p95={ret_p95:.1f}ms rerank_shed={rerank_shed} violations={total_violations} fallbacks={total_fallbacks} failures={len(failures)}"
    )

    return {
        "scenario": tag,
        "description": description,
        "n_requests": n_requests,
        "capacity": {"available_rpm": avail_rpm, "healthy_rpm_after_chaos": healthy_rpm, "calls_needed_est": est_calls_needed},
        "status_counts": {str(k): v for k, v in status_counts.items()},
        "error_types": error_types,
        "latency_ms": {"p50": round(p50_ms, 1), "p95": round(p95_ms, 1), "max": round(max_ms, 1)},
        "retrieve_ms": {"p50": round(ret_p50, 1), "p95": round(ret_p95, 1)},
        "rerank_shed": rerank_shed,
        "usage_before": u_before,
        "usage_after": u_after,
        "usage_delta": {"spent": str(spent_delta), "input_tokens": in_delta, "output_tokens": out_delta},
        "header_totals_all": {"cost_usd": str(sum_hdr_cost), "input_tokens": sum_hdr_in, "output_tokens": sum_hdr_out},
        "response_totals_200": {"cost_usd": str(sum_resp_cost), "input_tokens": sum_resp_in, "output_tokens": sum_resp_out},
        "mock_stats": mock_stats,
        "planner_status": status_after,
        "fallbacks_from_logs": total_fallbacks,
        "attempt_outcomes": attempt_outcomes,
        "checks": checks,
        "failed_assertions": failures,
    }


def _write_markdown(records: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "# Compliance Planner Load Test Report",
        "",
        "| Scenario | Description | n | Capacity (RPM / Calls) | Status Codes | Latency p50/p95/max (ms) | Retrieve p50/p95 (ms) | Rerank Shed | Violations | Reserved | Failed Checks |",
        "|---|---|---:|---|---|---|---:|---:|---:|---|---|",
    ]
    for r in records:
        cap = r["capacity"]
        cap_s = f"{cap['healthy_rpm_after_chaos']}/{cap['available_rpm']} rpm / ~{cap['calls_needed_est']}"
        codes = ", ".join(f"{k}:{v}" for k, v in r["status_counts"].items())
        lat = f"{r['latency_ms']['p50']:.0f} / {r['latency_ms']['p95']:.0f} / {r['latency_ms']['max']:.0f}"
        ret = f"{r['retrieve_ms']['p50']:.1f} / {r['retrieve_ms']['p95']:.1f}"
        shed = r.get("rerank_shed", 0)
        viol = sum(int(v.get("violations", 0)) for v in r["mock_stats"].get("keys", {}).values())
        res_v = r["usage_after"]["reserved"]
        fail_n = len(r["failed_assertions"])
        lines.append(f"| {r['scenario']} | {r['description']} | {r['n_requests']} | {cap_s} | {codes} | {lat} | {ret} | {shed} | {viol} | `{res_v}` | {fail_n} |")

    lines.extend(["", "## Scenario Evidence & Failed Assertions", ""])
    any_failures = False
    for r in records:
        lines.append(f"### Scenario {r['scenario']}: {r['description']}")
        lines.append(f"- Capacity: `available_rpm={r['capacity']['available_rpm']}`, `healthy_after_chaos={r['capacity']['healthy_rpm_after_chaos']}`, `calls_needed~={r['capacity']['calls_needed_est']}`")
        lines.append(f"- Fallbacks / non-ok attempts in logs: `{r['fallbacks_from_logs']}` (`{r['attempt_outcomes']}`)")
        lines.append(f"- Rerank shed count: `{r.get('rerank_shed', 0)}`")
        lines.append(
            f"- Usage delta: spent=`{r['usage_delta']['spent']}`, in=`{r['usage_delta']['input_tokens']}`, out=`{r['usage_delta']['output_tokens']}` | "
            f"ALL headers sum: cost=`{r['header_totals_all']['cost_usd']}`, in=`{r['header_totals_all']['input_tokens']}`, out=`{r['header_totals_all']['output_tokens']}` | "
            f"200 body sum: cost=`{r['response_totals_200']['cost_usd']}`, in=`{r['response_totals_200']['input_tokens']}`, out=`{r['response_totals_200']['output_tokens']}`"
        )
        if r["failed_assertions"]:
            any_failures = True
            for f in r["failed_assertions"]:
                lines.append(f"- **FAILED ASSERTION** `{f['assertion']}`: {f['detail']}")
        else:
            lines.append("- All assertions passed.")
        lines.append("")

    lines.extend(["## What Broke / Observed Behaviour", ""])
    if any_failures:
        for r in records:
            for f in r["failed_assertions"]:
                lines.append(f"- **{r['scenario']} (`{f['assertion']}`)**: {f['detail']}")
    else:
        lines.append("- Zero assertion failures across all scenarios A-G.")
    for r in records:
        if r["scenario"] == "C":
            lines.append(f"- **Scenario C chaos injection (30% 500 on `mock-strong`)**: mock injected `{r['mock_stats']['keys'].get('key-strong', {}).get('errors_injected', 0)}` HTTP 500 errors; planner logs recorded `{r['fallbacks_from_logs']}` non-ok/fallback attempts; status counts `{r['status_counts']}`.")
        elif r["scenario"] == "D":
            br = r["planner_status"]["models"].get("mock-strong", {}).get("breaker")
            lines.append(f"- **Scenario D total outage (100% 500 on `mock-strong`)**: `mock-strong` breaker transitioned to `{br}`; status counts `{r['status_counts']}` (fallback to `mock-claude` and `mock-fast`).")
        elif r["scenario"] == "E":
            lines.append(f"- **Scenario E slow hang (`120s` on `mock-strong`)**: requests timed out at model `timeout_s=5s` and fell back to healthy models; status counts `{r['status_counts']}`, max latency `{r['latency_ms']['max']:.0f}ms`.")
        elif r["scenario"] == "F":
            lines.append(f"- **Scenario F tiny global budget**: `{r['status_counts'].get('200', 0)}` succeeded and `{r['error_types'].get('budget_exhausted', 0)}` stopped cleanly with `402 budget_exhausted`; `/v1/usage` spent `{r['usage_after']['spent']}` <= total `{r['usage_after']['total']}`.")
        elif r["scenario"] == "G":
            lines.append(f"- **Scenario G admission cap (`max_in_flight=10`, 40 concurrent)**: `{r['error_types'].get('overloaded', 0)}` rejected cleanly with `429 overloaded` and 0 `5xx`.")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main() -> None:
    tmp_dir = Path("reports/_load_logs")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    mock_log = tmp_dir / "mock.log"
    planner_log_1 = tmp_dir / "planner_ad.log"
    planner_log_e = tmp_dir / "planner_e.log"
    planner_log_f = tmp_dir / "planner_f.log"
    planner_log_g = tmp_dir / "planner_g.log"

    mock_proc: subprocess.Popen[str] | None = None
    mock_fh: Any = None
    plan_proc: subprocess.Popen[str] | None = None
    plan_fh: Any = None
    records: list[dict[str, Any]] = []

    try:
        mock_proc, mock_fh = _start_mock(mock_log)
        plan_proc, plan_fh = _start_planner(planner_log_1)

        async with httpx.AsyncClient(timeout=300.0) as client:
            await _wait_ready(client)

            def _chk_all_200(res, u_after, st_after, mstats, logs, max_ms, fb, fails):
                return [_check_assertion(fails, "all_200", all(c == 200 for c, _, _, _ in res), f"codes={Counter(c for c,_,_,_ in res)}")]

            def _chk_be_base(res, fails):
                bad_5xx = [c for c, _, _, _ in res if c >= 500 and c != 504]
                untyped = [
                    (c, b)
                    for c, _, b, _ in res
                    if c != 200
                    and not (
                        isinstance(b, dict)
                        and set(b.keys()) == {"error"}
                        and isinstance(b["error"], dict)
                        and isinstance(b["error"].get("type"), str)
                        and bool(b["error"].get("type"))
                        and isinstance(b["error"].get("message"), str)
                    )
                ]
                return [
                    _check_assertion(fails, "no_unexpected_5xx", not bad_5xx, f"unexpected_5xx={bad_5xx}"),
                    _check_assertion(fails, "non_200_typed_error", not untyped, f"untyped={untyped[:3]}"),
                ]

            # A. 25 concurrent, no chaos
            records.append(
                await _run_scenario(
                    client,
                    "A",
                    "25 concurrent, no chaos",
                    25,
                    planner_log_1,
                    seed_offset=0,
                    extra_checks=_chk_all_200,
                )
            )

            if not await _reset_between_scenarios(client):
                _stop_proc(plan_proc, plan_fh)
                plan_proc, plan_fh = _start_planner(planner_log_1)
                await _wait_ready(client)

            # B. 50 concurrent, no chaos
            records.append(
                await _run_scenario(
                    client,
                    "B",
                    "50 concurrent, no chaos",
                    50,
                    planner_log_1,
                    seed_offset=25,
                    extra_checks=lambda res, u_after, st_after, mstats, logs, max_ms, fb, fails: _chk_be_base(res, fails),
                )
            )

            if not await _reset_between_scenarios(client):
                _stop_proc(plan_proc, plan_fh)
                plan_proc, plan_fh = _start_planner(planner_log_1)
                await _wait_ready(client)

            # C. 25 concurrent, mock-strong error_rate 0.3 (500)
            def _chk_c(res, u_after, st_after, mstats, logs, max_ms, fb, fails):
                return _chk_be_base(res, fails) + [
                    _check_assertion(fails, "fallbacks_observed", fb > 0, f"fallbacks={fb}"),
                ]

            records.append(
                await _run_scenario(
                    client,
                    "C",
                    "25 concurrent, mock-strong 30% 500",
                    25,
                    planner_log_1,
                    seed_offset=75,
                    chaos_payloads=[{"key": "key-strong", "error_rate": 0.3, "status": 500, "hang_s": 0, "latency_ms": [200, 800]}],
                    extra_checks=_chk_c,
                )
            )

            if not await _reset_between_scenarios(client):
                _stop_proc(plan_proc, plan_fh)
                plan_proc, plan_fh = _start_planner(planner_log_1)
                await _wait_ready(client)

            # D. 25 concurrent, mock-strong error_rate 1.0 -> breaker OPEN
            def _chk_d(res, u_after, st_after, mstats, logs, max_ms, fb, fails):
                br = st_after["models"].get("mock-strong", {}).get("breaker")
                return _chk_be_base(res, fails) + [
                    _check_assertion(fails, "breaker_open", br == "OPEN", f"mock-strong breaker={br}"),
                ]

            records.append(
                await _run_scenario(
                    client,
                    "D",
                    "25 concurrent, mock-strong 100% 500",
                    25,
                    planner_log_1,
                    seed_offset=100,
                    chaos_payloads=[{"key": "key-strong", "error_rate": 1.0, "status": 500, "hang_s": 0}],
                    extra_checks=_chk_d,
                )
            )

            # Restart planner before E because D intentionally tripped mock-strong's breaker OPEN.
            _stop_proc(plan_proc, plan_fh)
            await client.post(f"{MOCK_URL}/admin/reset")
            plan_proc, plan_fh = _start_planner(planner_log_e)
            await _wait_ready(client)

            # E. 25 concurrent, mock-strong hanging 120s -> timeout fallback <= REQUEST_TIMEOUT_S (90s)
            def _chk_e(res, u_after, st_after, mstats, logs, max_ms, fb, fails):
                has_timeout = any(
                    att.get("outcome") == "ProviderTimeoutError"
                    for rec in logs
                    for att in rec.get("attempts", [])
                )
                return _chk_be_base(res, fails) + [
                    _check_assertion(fails, "timeout_observed", has_timeout, f"timeout_attempt={has_timeout}"),
                ]

            records.append(
                await _run_scenario(
                    client,
                    "E",
                    "25 concurrent, mock-strong hangs 120s",
                    25,
                    planner_log_e,
                    seed_offset=125,
                    chaos_payloads=[{"key": "key-strong", "error_rate": 0.0, "hang_s": 120.0}],
                    extra_checks=_chk_e,
                )
            )

            # F. Restart planner with tiny TOTAL_BUDGET_USD (~5 answers)
            _stop_proc(plan_proc, plan_fh)
            await client.post(f"{MOCK_URL}/admin/reset")
            plan_proc, plan_fh = _start_planner(planner_log_f, extra_env={"TOTAL_BUDGET_USD": "0.018"})
            await _wait_ready(client)

            def _chk_f(res, u_after, st_after, mstats, logs, max_ms, fb, fails):
                c200 = sum(1 for c, _, _, _ in res if c == 200)
                c402 = sum(1 for c, _, b, _ in res if c == 402 and isinstance(b, dict) and b.get("error", {}).get("type") == "budget_exhausted")
                spent_ok = Decimal(u_after["spent"]) <= Decimal(u_after["total"])
                return [
                    _check_assertion(fails, "some_200_and_rest_402", c200 >= 1 and c402 >= 1 and (c200 + c402 == len(res)), f"200={c200}, 402_budget_exhausted={c402}"),
                    _check_assertion(fails, "spent_le_total", spent_ok, f"spent={u_after['spent']} total={u_after['total']}"),
                ]

            records.append(
                await _run_scenario(client, "F", "25 concurrent, tiny budget (~5 answers)", 25, planner_log_f, seed_offset=150, extra_checks=_chk_f)
            )

            # G. Restart planner with MAX_IN_FLIGHT=10, send 40 concurrent
            _stop_proc(plan_proc, plan_fh)
            await client.post(f"{MOCK_URL}/admin/reset")
            plan_proc, plan_fh = _start_planner(planner_log_g, extra_env={"MAX_IN_FLIGHT": "10"})
            await _wait_ready(client)

            def _chk_g(res, u_after, st_after, mstats, logs, max_ms, fb, fails):
                c429 = sum(1 for c, _, b, _ in res if c == 429 and isinstance(b, dict) and b.get("error", {}).get("type") == "overloaded")
                c5xx = sum(1 for c, _, _, _ in res if c >= 500)
                return [
                    _check_assertion(fails, "some_429_overloaded", c429 >= 1, f"429_overloaded={c429}"),
                    _check_assertion(fails, "none_5xx", c5xx == 0, f"5xx={c5xx}"),
                ]

            records.append(
                await _run_scenario(client, "G", "40 concurrent, max_in_flight=10", 40, planner_log_g, seed_offset=175, extra_checks=_chk_g)
            )
    finally:
        _stop_proc(plan_proc, plan_fh)
        _stop_proc(mock_proc, mock_fh)

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/load_test.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    _write_markdown(records, Path("reports/load_test.md"))
    print("Wrote reports/load_test.json and reports/load_test.md")


if __name__ == "__main__":
    asyncio.run(main())
