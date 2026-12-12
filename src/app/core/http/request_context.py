"""Per-request context: `X-Request-Id`, request log line, last-resort 500.

Pure ASGI middleware (safe with streaming/SSE responses). It reuses the
caller's `X-Request-Id` when well-formed (e.g. forwarded by nest-boilerplate),
otherwise generates a UUID v7, binds it to every log line and echoes it back.
"""

import re
import time

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.context import request_id_var
from app.core.http.errors import error_response
from app.core.logging import get_logger
from app.core.metrics import record_http
from app.core.telemetry import report_exception
from app.shared.errors import ErrorCode
from app.shared.utils.ids import new_id

REQUEST_ID_HEADER = "X-Request-Id"
_SAFE_REQUEST_ID = re.compile(r"^[\w.:-]{1,128}$")

log = get_logger(__name__)


def route_template(scope: Scope) -> str:
    """`/v1/notes/{note_id}` for `/v1/notes/n1`: a bounded label for metrics.

    The matched route of an included router only knows its own part of the
    path (`/notes/{note_id}`); the prefix is taken from the request path.
    """
    route = scope.get("route")
    path_format = getattr(route, "path_format", None)
    if not isinstance(path_format, str):
        return "<unmatched>"
    path: str = scope["path"]
    try:
        rendered = path_format.format(**scope.get("path_params", {}))
    except (KeyError, IndexError, ValueError):
        return path_format
    return path[: -len(rendered)] + path_format if path.endswith(rendered) else path_format


def resolve_request_id(incoming: str | None) -> str:
    return incoming if incoming and _SAFE_REQUEST_ID.fullmatch(incoming) else new_id()


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, *, quiet_paths: tuple[str, ...] = ("/health",)) -> None:
        self.app = app
        self.quiet_paths = quiet_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        header = REQUEST_ID_HEADER.lower().encode()
        incoming = next((v.decode("latin-1") for k, v in scope["headers"] if k == header), None)
        request_id = resolve_request_id(incoming)
        token = request_id_var.set(request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        first_byte = started
        status = 500
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                nonlocal first_byte
                response_started = True
                first_byte = time.perf_counter()
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER.encode(), request_id.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:
            # Caught here, not in an exception handler: Starlette runs the
            # catch-all handler outside user middleware, where the request id
            # is already gone. Re-raised when the response already started.
            log.exception("unhandled_error")
            report_exception(exc)
            if response_started:
                raise
            response = error_response(500, ErrorCode.INTERNAL_ERROR, "Internal server error")
            await response(scope, receive, send_with_id)
        finally:
            record_http(scope["method"], route_template(scope), status, first_byte - started)
            if not scope["path"].startswith(self.quiet_paths):
                log.info(
                    "request",
                    method=scope["method"],
                    path=scope["path"],
                    status=status,
                    duration_ms=round((time.perf_counter() - started) * 1000, 1),
                )
            structlog.contextvars.unbind_contextvars("request_id")
            request_id_var.reset(token)
