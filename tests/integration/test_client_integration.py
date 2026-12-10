from __future__ import annotations

import asyncio
from decimal import Decimal
import importlib.util
from pathlib import Path
import threading

import httpx
import pytest

from planner.api.app import create_app
from planner.api.state import build_app_state
from planner.config import Settings
from planner_client import PlannerClient

_MOCK_PATH = Path(__file__).resolve().parents[2] / "tools" / "mock_llm" / "server.py"
_SPEC = importlib.util.spec_from_file_location("mock_llm_server", _MOCK_PATH)
assert _SPEC and _SPEC.loader
_MOCK_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOCK_MOD)
mock_app = _MOCK_MOD.app


class _AsyncToSyncTransport(httpx.BaseTransport):
    """Bridges synchronous httpx.Client calls onto an async ASGI transport loop."""

    def __init__(self, async_transport: httpx.AsyncBaseTransport, loop: asyncio.AbstractEventLoop) -> None:
        self._transport = async_transport
        self._loop = loop

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def _send() -> httpx.Response:
            resp = await self._transport.handle_async_request(request)
            body = await resp.aread()
            return httpx.Response(
                status_code=resp.status_code,
                headers=resp.headers,
                content=body,
                extensions=resp.extensions,
            )

        return asyncio.run_coroutine_threadsafe(_send(), self._loop).result(timeout=120.0)


def test_planner_client_inprocess_with_mock_models_and_asgi_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODELS_CONFIG", "config/models.mock.yaml")
    monkeypatch.setenv("SELECTED_CONFIG", "config/selected.mock.yaml")
    monkeypatch.setenv("PIPELINE_CONFIG", "config/pipeline.yaml")
    monkeypatch.setenv("MOCK_KEY_FAST", "key-fast")
    monkeypatch.setenv("MOCK_KEY_STRONG", "key-strong")
    monkeypatch.setenv("MOCK_KEY_CLAUDE", "key-claude")

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def _setup():
        mock_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
        await mock_http.post("http://mock.local/admin/reset")
        st = build_app_state(settings=Settings(), warm_retriever=False)
        for adapter in st.gateway.adapters.values():
            adapter.client = mock_http  # type: ignore[attr-defined]
        await st.pool.aclose()
        return st, mock_http

    state, mock_http = asyncio.run_coroutine_threadsafe(_setup(), loop).result(timeout=30.0)
    app = create_app(state)
    asgi_transport = httpx.ASGITransport(app=app)
    bridge = _AsyncToSyncTransport(asgi_transport, loop)

    try:
        with PlannerClient("http://testserver", transport=bridge) as client:
            res = client.plan(
                "A stockbroker wants to let retail clients run their own Python strategies through its trading API."
            )
            assert res.response.plan
            assert res.meta.cost_usd > 0
            assert round(float(res.meta.cost_usd), 6) == res.response.usage.cost_usd
            assert abs(res.meta.cost_usd - Decimal(str(res.response.usage.cost_usd))) <= Decimal("5e-7")
            usage = client.usage()
            assert res.meta.cost_usd == usage.spent
            assert usage.reserved == Decimal("0")
    finally:
        async def _teardown() -> None:
            await asgi_transport.aclose()
            await mock_http.aclose()

        asyncio.run_coroutine_threadsafe(_teardown(), loop).result(timeout=10.0)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()
