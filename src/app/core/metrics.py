"""Prometheus metrics (extra `observability`), served on METRICS_PORT.

Without `prometheus_client` every recorder is a no-op, so callers never check.
Business metrics: add them here, next to the built-in ones, and record them
from infrastructure/presentation code.

- `http_requests_total{method,route,status}` / `http_request_duration_seconds`
- `llm_tokens_total{module,model,kind}` — `kind` is `input` or `output`
- `inference_duration_seconds{predictor}`
"""

import threading
from importlib.util import find_spec
from typing import Any

from app.core.logging import get_logger

log = get_logger(__name__)

_ENABLED = find_spec("prometheus_client") is not None
_LOCK = threading.Lock()
_server_port: int | None = None

if _ENABLED:
    from prometheus_client import Counter, Histogram

    _HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests.", ["method", "route", "status"])
    _HTTP_DURATION = Histogram(
        "http_request_duration_seconds",
        "HTTP request duration (until the response starts streaming).",
        ["method", "route"],
        buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
    )
    _LLM_TOKENS = Counter("llm_tokens_total", "LLM tokens used.", ["module", "model", "kind"])
    _INFERENCE = Histogram(
        "inference_duration_seconds",
        "Model inference duration.",
        ["predictor"],
        buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
    )


def record_http(method: str, route: str, status: int, seconds: float) -> None:
    if _ENABLED:
        _HTTP_REQUESTS.labels(method, route, str(status)).inc()
        _HTTP_DURATION.labels(method, route).observe(seconds)


def record_llm_usage(module: str, model: str, input_tokens: int, output_tokens: int) -> None:
    if _ENABLED:
        _LLM_TOKENS.labels(module, model, "input").inc(input_tokens)
        _LLM_TOKENS.labels(module, model, "output").inc(output_tokens)


def record_inference(predictor: str, seconds: float) -> None:
    if _ENABLED:
        _INFERENCE.labels(predictor).observe(seconds)


def start_metrics_server(port: int) -> int | None:
    """Starts the `/metrics` endpoint once per process; returns the port (None = off)."""
    global _server_port
    if not _ENABLED or port == 0:
        return None
    with _LOCK:
        if _server_port is None:
            from prometheus_client import start_http_server

            start_http_server(port)
            _server_port = port
            log.info("metrics_server_started", port=port)
    return _server_port


def value(name: str, labels: dict[str, str]) -> float | None:
    """A metric sample's current value (tests and debugging)."""
    if not _ENABLED:
        return None
    from prometheus_client import REGISTRY

    sample: Any = REGISTRY.get_sample_value(name, labels)
    return float(sample) if sample is not None else None
