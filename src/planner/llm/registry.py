from __future__ import annotations

import httpx

from planner.config import ModelConfig
from planner.llm.adapters.anthropic_messages import AnthropicMessagesAdapter
from planner.llm.adapters.openai_chat import OpenAIChatAdapter
from planner.llm.types import LLMAdapter


class ClientPool:
    """Owns one shared httpx.AsyncClient per base_url."""

    def __init__(self) -> None:
        self._clients: dict[str, httpx.AsyncClient] = {}

    def get(self, base_url: str) -> httpx.AsyncClient:
        key = base_url.rstrip("/")
        if key not in self._clients:
            self._clients[key] = httpx.AsyncClient()
        return self._clients[key]

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()


def build_adapter(cfg: ModelConfig, client: httpx.AsyncClient) -> LLMAdapter:
    if cfg.api == "openai":
        return OpenAIChatAdapter(cfg, client)
    if cfg.api == "anthropic":
        return AnthropicMessagesAdapter(cfg, client)
    raise ValueError(f"Unsupported API kind: {cfg.api}")


def build_adapters(
    models: list[ModelConfig],
    pool: ClientPool,
) -> dict[str, LLMAdapter]:
    return {cfg.id: build_adapter(cfg, pool.get(str(cfg.base_url))) for cfg in models}
