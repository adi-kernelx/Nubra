from __future__ import annotations

import math
import time

import httpx

from planner.config import ModelConfig, get_api_key
from planner.llm.types import (
    Completion,
    Message,
    ProviderClientError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitedError,
)


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
        return max(0.0, parsed)
    except ValueError:
        return None


def _estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 3) if text else 0


class OpenAIChatAdapter:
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
        key = self._api_key if self._api_key is not None else get_api_key(self.cfg)
        url = f"{str(self.cfg.base_url).rstrip('/')}/chat/completions"
        body: dict[str, object] = {
            "model": self.cfg.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            self.cfg.max_tokens_param: max_tokens,
        }
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        if json_mode and self.cfg.supports_json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.cfg.reasoning_effort is not None:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        if self.cfg.extra_body:
            body.update(self.cfg.extra_body)

        t0 = time.perf_counter()
        try:
            resp = await self.client.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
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
        text = (data["choices"][0]["message"].get("content") or "")
        usage = data.get("usage") or {}
        p_tok = usage.get("prompt_tokens")
        c_tok = usage.get("completion_tokens")
        if p_tok is not None and c_tok is not None:
            return Completion(
                text=text,
                input_tokens=int(p_tok),
                output_tokens=int(c_tok),
                model_id=self.cfg.id,
                latency_ms=latency_ms,
                usage_estimated=False,
            )
        est_in = sum(math.ceil(len(m.content) / 3) + 8 for m in messages)
        est_out = _estimate_tokens(text)
        return Completion(
            text=text,
            input_tokens=est_in,
            output_tokens=est_out,
            model_id=self.cfg.id,
            latency_ms=latency_ms,
            usage_estimated=True,
        )
