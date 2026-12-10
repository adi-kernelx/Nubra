from __future__ import annotations

import asyncio
from collections import deque
import json
import os
import random
import re
import time
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="Mock LLM Server")

_LOCK = asyncio.Lock()
_WINDOWS: dict[str, deque[tuple[float, int]]] = {}
_STATS: dict[str, dict[str, int]] = {}
_CHAOS: dict[str, dict[str, Any]] = {}


def _load_limits() -> dict[str, tuple[int, int]]:
    raw = os.environ.get("MOCK_LIMITS", "{}")
    parsed = json.loads(raw) if raw.strip() else {}
    return {str(k): (int(v[0]), int(v[1])) for k, v in parsed.items()}


_LIMITS: dict[str, tuple[int, int]] = _load_limits()


class ChaosRequest(BaseModel):
    key: str
    error_rate: float = 0.0
    status: int = 500
    hang_s: float = 0.0
    latency_ms: list[int] | None = None


def _ensure_key(key: str) -> None:
    _WINDOWS.setdefault(key, deque())
    _STATS.setdefault(key, {"requests": 0, "tokens": 0, "violations": 0, "errors_injected": 0})


def _extract_prompt_text(body: dict[str, Any]) -> str:
    parts: list[str] = []
    sys_msg = body.get("system")
    if isinstance(sys_msg, str) and sys_msg:
        parts.append(sys_msg)
    for msg in body.get("messages", []):
        if isinstance(msg, dict):
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "text":
                        parts.append(str(blk.get("text", "")))
    return "\n".join(parts)


def _extract_context_blocks(prompt: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    pattern = re.compile(r"\[(C\d+)\][^\n]*\n(.*?)(?=\n\n\[C\d+\]|\n\n<scenario>|\Z)", re.DOTALL)
    for cid, body in pattern.findall(prompt):
        blocks[cid] = " ".join(body.split())
    return blocks


def _generate_step_json(prompt: str) -> str:
    lower = prompt.lower()
    if "previous output failed json schema validation" in lower:
        if "queries" in lower:
            return json.dumps({"actor": "broker", "activities": ["api trading"], "queries": ["retail algo API"]})
        if "not_allowed" in lower:
            return json.dumps({"plan": [], "not_allowed": [], "open_questions": []})
        return json.dumps({"results": [{"n": 1, "supported": True}]})

    if "objective compliance evaluation judge" in lower:
        kp_count = max(1, len(re.findall(r"^\d+\.", prompt.split("key_points:")[-1].split("expected_not_allowed:")[0], re.M)))
        claims_sec = prompt.split("Claims to verify for quote support:")[-1]
        cl_count = len(re.findall(r"^\d+\.\s+Claim:", claims_sec, re.M))
        return json.dumps(
            {
                "key_points": [{"i": i, "covered": True} for i in range(1, kp_count + 1)],
                "not_allowed_found": [],
                "open_questions_found": [],
                "claims": [{"n": i, "supported": True} for i in range(1, cl_count + 1)],
            }
        )

    if "previously open compliance questions" in lower or "[q1-p1]" in lower:
        return json.dumps({"results": []})

    if "extract the primary actor" in lower:
        return json.dumps(
            {
                "actor": "stockbroker",
                "activities": ["retail API trading", "algorithm registration"],
                "queries": [
                    "retail algorithmic trading API static IP",
                    "threshold 10 orders per second registration",
                    "Tech-savvy retail investor undertaking",
                    "OAuth two-factor authentication daily logout",
                ],
            }
        )

    if "claim:" in lower and "quote:" in lower:
        nums = re.findall(r"^(\d+)\.\s+Claim:", prompt, re.M)
        results = [{"n": int(n), "supported": True} for n in nums] or [{"n": 1, "supported": True}]
        return json.dumps({"results": results})

    # Default: draft step
    blocks = _extract_context_blocks(prompt)
    plan_items: list[dict[str, Any]] = []
    for cid, step_title in (("C1", "Enforce API access controls"), ("C2", "Comply with exchange registration and RMS")):
        if cid in blocks:
            quote12 = " ".join(blocks[cid].split()[:12])
            plan_items.append(
                {
                    "step": step_title,
                    "why": f"Mandated by {cid}",
                    "citations": [{"id": cid, "quote": quote12}],
                }
            )
    if not plan_items:
        plan_items.append(
            {
                "step": "Verify broker API compliance",
                "why": "Required under SEBI/NSE framework",
                "citations": [],
            }
        )
    return json.dumps({"plan": plan_items, "not_allowed": [], "open_questions": []})


async def _handle_completion(api_key: str, prompt_text: str) -> tuple[int, dict[str, str], dict[str, Any] | str]:
    response_text = _generate_step_json(prompt_text)
    in_tok = len(prompt_text) // 4
    out_tok = len(response_text) // 4
    tot_tok = in_tok + out_tok

    async with _LOCK:
        _ensure_key(api_key)
        chaos = dict(_CHAOS.get(api_key, {}))
        win = _WINDOWS[api_key]
        now = time.monotonic()
        while win and (now - win[0][0]) >= 60.0:
            win.popleft()

        limits = _LIMITS.get(api_key)
        if limits is not None:
            rpm, tpm = limits
            cur_reqs = len(win)
            cur_toks = sum(t for _, t in win)
            if cur_reqs + 1 > rpm or cur_toks + tot_tok > tpm:
                _STATS[api_key]["violations"] += 1
                retry_after = max(1, int(round(60.0 - (now - win[0][0])))) if win else 1
                return 429, {"Retry-After": str(retry_after)}, {"error": "rate_limit_exceeded"}

        win.append((now, tot_tok))
        _STATS[api_key]["requests"] += 1
        _STATS[api_key]["tokens"] += tot_tok

    hang_s = float(chaos.get("hang_s", 0.0) or 0.0)
    if hang_s > 0.0:
        await asyncio.sleep(hang_s)
    else:
        lat = chaos.get("latency_ms")
        if isinstance(lat, list) and len(lat) == 2:
            lo, hi = float(lat[0]) / 1000.0, float(lat[1]) / 1000.0
            await asyncio.sleep(random.uniform(lo, hi))

    err_rate = float(chaos.get("error_rate", 0.0) or 0.0)
    if err_rate > 0.0 and random.random() < err_rate:
        status = int(chaos.get("status", 500) or 500)
        async with _LOCK:
            _STATS[api_key]["errors_injected"] += 1
        return status, {}, {"error": f"mock_injected_{status}"}

    return 200, {}, response_text


@app.post("/v1/chat/completions")
async def openai_chat(request: Request, authorization: str | None = Header(default=None)) -> JSONResponse:
    key = ""
    if authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    body = await request.json()
    prompt_text = _extract_prompt_text(body)
    status, headers, payload = await _handle_completion(key, prompt_text)
    if status != 200:
        return JSONResponse(status_code=status, headers=headers, content=payload)
    assert isinstance(payload, str)
    in_tok = len(prompt_text) // 4
    out_tok = len(payload) // 4
    return JSONResponse(
        status_code=200,
        content={
            "id": "mock-cmpl",
            "object": "chat.completion",
            "model": body.get("model", "mock"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": payload}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok, "total_tokens": in_tok + out_tok},
        },
    )


@app.post("/v1/messages")
async def anthropic_messages(request: Request, x_api_key: str | None = Header(default=None)) -> JSONResponse:
    key = (x_api_key or "").strip()
    body = await request.json()
    prompt_text = _extract_prompt_text(body)
    status, headers, payload = await _handle_completion(key, prompt_text)
    if status != 200:
        return JSONResponse(status_code=status, headers=headers, content=payload)
    assert isinstance(payload, str)
    in_tok = len(prompt_text) // 4
    out_tok = len(payload) // 4
    return JSONResponse(
        status_code=200,
        content={
            "id": "mock-msg",
            "type": "message",
            "role": "assistant",
            "model": body.get("model", "mock-claude"),
            "content": [{"type": "text", "text": payload}],
            "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
        },
    )


@app.post("/admin/chaos")
async def set_chaos(req: ChaosRequest) -> dict[str, Any]:
    async with _LOCK:
        _ensure_key(req.key)
        _CHAOS[req.key] = req.model_dump()
    return {"status": "ok", "chaos": _CHAOS[req.key]}


@app.post("/admin/reset")
async def reset_admin() -> dict[str, str]:
    global _LIMITS
    async with _LOCK:
        _LIMITS = _load_limits()
        _CHAOS.clear()
        _WINDOWS.clear()
        _STATS.clear()
    return {"status": "reset"}


@app.get("/stats")
async def get_stats() -> dict[str, Any]:
    async with _LOCK:
        return {"keys": {k: dict(v) for k, v in _STATS.items()}}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9000, log_level="warning")
