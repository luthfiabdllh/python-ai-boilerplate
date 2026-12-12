"""Metrics in-process; tracing and Sentry in a fresh interpreter (process-wide state)."""

import json
import subprocess
import sys

import pytest

from app.core import metrics
from tests.conftest import make_settings, running_app
from tests.fakes import NotesModule
from tests.modules.chat.conftest import chat_app, user

pytestmark = pytest.mark.anyio


def counter(name: str, labels: dict[str, str]) -> float:
    return metrics.value(name, labels) or 0.0


async def test_http_metrics_use_route_templates() -> None:
    labels = {"method": "GET", "route": "/v1/notes/{note_id}", "status": "404"}
    before = counter("http_requests_total", labels)
    unmatched_before = counter(
        "http_requests_total", {"method": "GET", "route": "<unmatched>", "status": "404"}
    )
    async with running_app(make_settings(modules=["notes"]), {"notes": NotesModule}) as (_a, c):
        await c.get("/v1/notes/n1")
        await c.get("/v1/notes/n2")
        await c.get("/nowhere")
    assert counter("http_requests_total", labels) == before + 2  # ids do not explode labels
    unmatched = {"method": "GET", "route": "<unmatched>", "status": "404"}
    assert counter("http_requests_total", unmatched) == unmatched_before + 1


async def test_llm_tokens_are_counted_per_module_and_model() -> None:
    labels = {"module": "chat", "model": "default", "kind": "output"}
    before = counter("llm_tokens_total", labels)
    async with chat_app() as (_a, client):
        await client.post("/v1/chat", json={"messages": [user("count my tokens")]})
    assert counter("llm_tokens_total", labels) > before


def run_script(script: str) -> dict[str, object]:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=60
    )
    return json.loads(result.stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]


TRACING = """
import asyncio, io, json, logging
import httpx
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from app.core.config import Settings
from app.main import create_app

settings = Settings(_env_file=None, app_env="test", modules=["chat"], metrics_port=0,
                    otel_exporter_otlp_endpoint="http://127.0.0.1:9", log_format="json")
app = create_app(settings)
spans = InMemorySpanExporter()
trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(spans))
logs = io.StringIO()
logging.getLogger().handlers[0].stream = logs

async def main():
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        await client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
        await client.get("/health/live")

asyncio.run(main())
request_log = [json.loads(l) for l in logs.getvalue().splitlines() if '"request"' in l][0]
print(json.dumps({"spans": sorted({s.name for s in spans.get_finished_spans()}),
                  "trace_id": request_log.get("trace_id")}), flush=True)
import os; os._exit(0)  # skip the exit-time export to the fake collector
"""


def test_otlp_tracing_covers_http_and_llm_and_correlates_logs() -> None:
    result = run_script(TRACING)
    spans = result["spans"]
    assert isinstance(spans, list)
    assert "POST /v1/chat" in spans
    assert any(name.startswith(("chat ", "invoke_agent", "agent run")) for name in spans)
    assert not any("/health" in name for name in spans)
    assert isinstance(result["trace_id"], str)
    assert len(result["trace_id"]) == 32


SENTRY = """
import asyncio, json
import httpx
import sentry_sdk
from sentry_sdk.transport import Transport

events = []

class Capture(Transport):
    def capture_envelope(self, envelope):
        for item in envelope.items:
            if item.type == "event":
                events.append(item.payload.json)

original = sentry_sdk.init
sentry_sdk.init = lambda **kw: original(transport=Capture, **kw)

from app.core.config import Settings
from app.main import create_app
from tests.fakes import NotesModule

settings = Settings(_env_file=None, app_env="test", modules=["notes"], metrics_port=0,
                    sentry_dsn="https://public@sentry.invalid/1")
app = create_app(settings, available_modules={"notes": NotesModule})

async def main():
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://t",
    ) as c:
        await c.get("/v1/notes/boom/crash", headers={"X-Request-Id": "req-s"})
        await c.get("/v1/notes/n1")  # 404: expected failures are not reported

asyncio.run(main())
sentry_sdk.flush()
exceptions = [v["type"] for e in events for v in e.get("exception", {}).get("values", [])]
print(json.dumps({"events": len(events), "exceptions": exceptions}))
"""


def test_sentry_reports_unhandled_errors_only() -> None:
    result = run_script(SENTRY)
    assert result == {"events": 1, "exceptions": ["RuntimeError"]}


LOGFIRE = """
import asyncio, json, os
import httpx
from app.core import telemetry
from app.core.config import Settings
from app.main import create_app

settings = Settings(_env_file=None, app_env="test", modules=["chat"], metrics_port=0,
                    logfire_token="pylf_v1_us_fake")
app = create_app(settings)

async def main():
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        response = await client.post(
            "/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
        return response.status_code

status = asyncio.run(main())
print(json.dumps({"tracing": telemetry.setup_telemetry(settings).tracing, "status": status}),
      flush=True)
os._exit(0)
"""


def test_logfire_takes_over_tracing_when_a_token_is_set() -> None:
    assert run_script(LOGFIRE) == {"tracing": "logfire", "status": 200}


def test_metrics_are_served_on_their_own_port() -> None:
    import socket
    import urllib.request

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    served = metrics.start_metrics_server(port)
    url = f"http://127.0.0.1:{served}/metrics"
    body = urllib.request.urlopen(url, timeout=5).read().decode()
    assert "http_requests_total" in body
    assert metrics.start_metrics_server(port + 1) == served  # once per process
