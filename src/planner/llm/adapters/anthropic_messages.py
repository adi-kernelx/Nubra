from __future__ import annotations

import math
import time

import httpx

from planner.config import ModelConfig, get_api_key
from planner.llm.adapters.openai_chat import _estimate_tokens, _parse_retry_after
from planner.llm.types import (
    Completion,
    Message,
    ProviderClientError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitedError,
)


class AnthropicMessagesAdapter:
    def __init__(
        self,
        cfg: ModelConfig,
        client: httpx.AsyncClient,
        api_key: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.client = client
        self._api_key = api_key

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int,
        json_mode: bool,
        timeout_s: float,
    ) -> Completion:
        _ = json_mode
        key = self._api_key if self._api_key is not None else get_api_key(self.cfg)
        url = f"{str(self.cfg.base_url).rstrip('/')}/messages"
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_msgs = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        body: dict[str, object] = {
            "model": self.cfg.model,
            "messages": chat_msgs,
            "max_tokens": max_tokens,
        }
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        if self.cfg.reasoning_effort is not None:
            body["output_config"] = {"effort": self.cfg.reasoning_effort}
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if self.cfg.extra_body:
            body.update(self.cfg.extra_body)

        t0 = time.perf_counter()
        try:
            resp = await self.client.post(
                url,
                headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                json=body,
                timeout=timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(self.cfg.id, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise ProviderServerError(self.cfg.id, 503, str(exc)) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 429:
            raise RateLimitedError(self.cfg.id, _parse_retry_after(resp.headers.get("retry-after")))
        if resp.status_code in (408, 529) or 500 <= resp.status_code < 600:
            raise ProviderServerError(self.cfg.id, resp.status_code, resp.text[:300])
        if 400 <= resp.status_code < 500:
            raise ProviderClientError(self.cfg.id, resp.status_code, resp.text[:300])

        data = resp.json()
        if data.get("stop_reason") == "refusal":
            raise ProviderClientError(self.cfg.id, 200, "model declined the request (stop_reason=refusal)")
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        if in_tok is not None and out_tok is not None:
            return Completion(
                text=text,
                input_tokens=int(in_tok),
                output_tokens=int(out_tok),
                model_id=self.cfg.id,
                latency_ms=latency_ms,
                usage_estimated=False,
            )
        est_in = sum(math.ceil(len(m.content) / 3) + 8 for m in messages)
        return Completion(
            text=text,
            input_tokens=est_in,
            output_tokens=_estimate_tokens(text),
            model_id=self.cfg.id,
            latency_ms=latency_ms,
            usage_estimated=True,
        )
