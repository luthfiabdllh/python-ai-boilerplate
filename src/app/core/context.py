"""Request-scoped context shared by middleware, error handlers and logs."""

from contextvars import ContextVar

#: Set by RequestContextMiddleware for the duration of an HTTP request.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
