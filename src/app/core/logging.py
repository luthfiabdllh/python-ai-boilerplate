"""structlog setup: JSON lines (production) or coloured console (development).

Library logs that go through stdlib `logging` (uvicorn, httpx, SQLAlchemy) are
rendered by the same pipeline, so every line has the same shape and carries
the bound context (`request_id`, …) from `structlog.contextvars`.
"""

import logging
import sys
from importlib.util import find_spec

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger


def _drop_color_message(_logger: WrappedLogger, _name: str, event: EventDict) -> EventDict:
    # uvicorn passes an ANSI-coloured duplicate of the message as `extra`.
    event.pop("color_message", None)
    return event


def _add_trace_ids(_logger: WrappedLogger, _name: str, event: EventDict) -> EventDict:
    from opentelemetry import trace

    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event["trace_id"] = format(context.trace_id, "032x")
        event["span_id"] = format(context.span_id, "016x")
    return event


_SHARED: list[Processor] = [
    structlog.contextvars.merge_contextvars,
    structlog.stdlib.add_log_level,
    structlog.stdlib.add_logger_name,
    structlog.processors.TimeStamper(fmt="iso", utc=True),
    structlog.stdlib.ExtraAdder(),
    _drop_color_message,
    # Correlates logs with traces when OpenTelemetry is installed (extra `observability`).
    *([_add_trace_ids] if find_spec("opentelemetry") else []),
]


def configure_logging(level: str = "INFO", *, json: bool = True) -> None:
    renderer: Processor = (
        structlog.processors.JSONRenderer()
        if json
        else structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())
    )
    structlog.configure(
        processors=[
            *_SHARED,
            structlog.processors.StackInfoRenderer(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=_SHARED,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            *([structlog.processors.dict_tracebacks] if json else []),
            renderer,
        ],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)

    # Requests are logged by RequestContextMiddleware (with request id + duration).
    logging.getLogger("uvicorn.access").disabled = True
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.stdlib.get_logger(name)
    return logger
