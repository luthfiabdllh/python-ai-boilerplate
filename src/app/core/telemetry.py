"""Tracing and error reporting (extra `observability`).

- **Tracing** — `LOGFIRE_TOKEN` set: the Logfire SDK configures OpenTelemetry
  and sends to Logfire (and to OTEL_EXPORTER_OTLP_ENDPOINT too, when set).
  Otherwise, with `OTEL_EXPORTER_OTLP_ENDPOINT`: plain OpenTelemetry SDK →
  OTLP/HTTP collector (Tempo, Jaeger, Honeycomb, Grafana, …). Neither: off.
  Instrumented: FastAPI (no health/metrics), httpx, SQLAlchemy, Pydantic AI
  (model requests, tools, tokens; prompt content only with
  OTEL_INCLUDE_LLM_CONTENT=true). Log lines carry `trace_id` / `span_id`.
- **Sentry** — `SENTRY_DSN` set: unexpected exceptions (unhandled 500s,
  failed streams) are reported through `report_exception`. Expected failures
  (`DomainError`: 4xx, provider outages) are not.

Process-wide providers are configured once (`setup_telemetry`); each app is
instrumented by `instrument_app`.
"""

import threading
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)

_LOCK = threading.Lock()


@dataclass(frozen=True)
class TelemetryState:
    tracing: str | None = None  # "logfire" | "otlp" | None
    sentry: bool = False


_state: TelemetryState | None = None


def _available(*modules: str) -> bool:
    return all(find_spec(m) is not None for m in modules)


def setup_telemetry(settings: Settings) -> TelemetryState:
    """Configures tracing and Sentry once per process (later calls return the first result)."""
    global _state
    with _LOCK:
        if _state is None:
            _state = TelemetryState(
                tracing=_setup_tracing(settings), sentry=_setup_sentry(settings)
            )
            if _state.tracing or _state.sentry:
                log.info("telemetry_configured", tracing=_state.tracing, sentry=_state.sentry)
        return _state


def _sqlalchemy_traceable() -> bool:
    """The OTel SQLAlchemy instrumentation lags SQLAlchemy releases; skip it
    (with a warning) rather than fail when the installed version is not
    supported yet. It turns on by itself once the instrumentation catches up."""
    if not _available("sqlalchemy", "opentelemetry.instrumentation.sqlalchemy"):
        return False
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

    conflict = SQLAlchemyInstrumentor()._check_dependency_conflicts()
    if conflict is not None:
        log.warning("sqlalchemy_tracing_unavailable", reason=str(conflict))
        return False
    return True


def _service_name(settings: Settings) -> str:
    return settings.otel_service_name or settings.app_name


def _otlp_processor(endpoint: str) -> Any:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    return BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces"))


def _setup_tracing(settings: Settings) -> str | None:
    endpoint = settings.otel_exporter_otlp_endpoint
    if not (settings.logfire_token or endpoint):
        return None
    if not _available("opentelemetry.sdk"):
        log.warning("telemetry_unavailable", hint="install the `observability` extra")
        return None

    if settings.logfire_token:
        import logfire

        logfire.configure(
            token=settings.logfire_token.get_secret_value(),
            service_name=_service_name(settings),
            service_version=settings.app_version,
            environment=settings.app_env,
            console=False,
            additional_span_processors=[_otlp_processor(endpoint)] if endpoint else None,
        )
        logfire.instrument_httpx()
        if _sqlalchemy_traceable():
            logfire.instrument_sqlalchemy()
        if _available("pydantic_ai"):
            logfire.instrument_pydantic_ai(include_content=settings.otel_include_llm_content)
        return "logfire"

    from opentelemetry import trace
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": _service_name(settings),
                "service.version": settings.app_version,
                "deployment.environment": settings.app_env,
            }
        )
    )
    provider.add_span_processor(_otlp_processor(endpoint or ""))
    trace.set_tracer_provider(provider)
    HTTPXClientInstrumentor().instrument()
    if _sqlalchemy_traceable():
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        SQLAlchemyInstrumentor().instrument()
    if _available("pydantic_ai"):
        from pydantic_ai import Agent, InstrumentationSettings

        Agent.instrument_all(
            InstrumentationSettings(include_content=settings.otel_include_llm_content)
        )
    return "otlp"


def _setup_sentry(settings: Settings) -> bool:
    if not settings.sentry_dsn:
        return False
    if not _available("sentry_sdk"):
        log.warning("sentry_unavailable", hint="install the `observability` extra")
        return False
    import sentry_sdk

    sentry_sdk.init(
        dsn=settings.sentry_dsn.get_secret_value(),
        environment=settings.app_env,
        release=settings.app_version,
        traces_sample_rate=settings.sentry_traces_sample_rate,
        # Request bodies hold prompts and documents: never send them.
        max_request_body_size="never",
    )
    return True


def report_exception(exc: BaseException) -> None:
    """Sends an unexpected exception to Sentry (no-op when Sentry is off)."""
    if _state is not None and _state.sentry:
        import sentry_sdk

        sentry_sdk.capture_exception(exc)


def instrument_app(app: Any, state: TelemetryState) -> None:
    """Server spans for one FastAPI app (health excluded).

    The OpenTelemetry instrumentor in both modes: Logfire configures the global
    tracer provider, so its spans reach Logfire too (`logfire.instrument_fastapi`
    patches FastAPI internals and lags FastAPI releases).
    """
    if state.tracing is not None:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls="/health")
