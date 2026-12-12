"""Expected business failures, independent of HTTP.

Raise them from entities, handlers and adapters; the HTTP layer
(`app.core.http.errors`) maps `kind` to a status code, so the domain never
knows about HTTP.
"""

from typing import Literal

from app.shared.errors import ErrorCode

type DomainErrorKind = Literal[
    "validation",  # 422
    "unauthorized",  # 401
    "forbidden",  # 403
    "not_found",  # 404
    "conflict",  # 409
    "payload_too_large",  # 413
    "rate_limited",  # 429
    "unavailable",  # 503
    "timeout",  # 504
]


class DomainError(Exception):
    def __init__(
        self,
        kind: DomainErrorKind,
        code: str,
        message: str,
        details: object = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.code = code
        self.message = message
        self.details = details


class NotFoundError(DomainError):
    def __init__(self, entity: str, id: str | None = None, code: str = ErrorCode.NOT_FOUND) -> None:
        message = f"{entity} {id} not found" if id else f"{entity} not found"
        super().__init__("not_found", code, message)


class ValidationError(DomainError):
    def __init__(self, message: str, details: object = None) -> None:
        super().__init__("validation", ErrorCode.VALIDATION_FAILED, message, details)


class ConcurrencyError(DomainError):
    """The aggregate was changed by someone else since it was read."""

    def __init__(self, entity: str, id: str) -> None:
        super().__init__(
            "conflict",
            ErrorCode.CONFLICT,
            f"{entity} {id} was modified by another request. Reload it and try again.",
        )
