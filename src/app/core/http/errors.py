"""Turns every failure into the standard error envelope
`{ success: false, error: { code, message, details?, requestId } }`.

- `DomainError`            → status from its `kind`, its own code/message/details
- request validation       → 422 `VALIDATION_FAILED`, `details: [{ path, message }]`
- Starlette HTTP errors    → their status, a generic code for that status
- anything else            → 500 `INTERNAL_ERROR` (RequestContextMiddleware), message never leaked
"""

from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.context import request_id_var
from app.core.http.envelope import ApiErrorResponse, ErrorDetail
from app.core.logging import get_logger
from app.shared.domain.errors import DomainError, DomainErrorKind
from app.shared.errors import ErrorCode

log = get_logger(__name__)

STATUS_BY_KIND: dict[DomainErrorKind, int] = {
    "validation": 422,
    "unauthorized": 401,
    "forbidden": 403,
    "not_found": 404,
    "conflict": 409,
    "payload_too_large": 413,
    "rate_limited": 429,
    "unavailable": 503,
    "timeout": 504,
}

CODE_BY_STATUS: dict[int, ErrorCode] = {
    400: ErrorCode.BAD_REQUEST,
    401: ErrorCode.UNAUTHORIZED,
    403: ErrorCode.FORBIDDEN,
    404: ErrorCode.NOT_FOUND,
    405: ErrorCode.METHOD_NOT_ALLOWED,
    409: ErrorCode.CONFLICT,
    413: ErrorCode.PAYLOAD_TOO_LARGE,
    415: ErrorCode.UNSUPPORTED_MEDIA_TYPE,
    422: ErrorCode.VALIDATION_FAILED,
    429: ErrorCode.RATE_LIMITED,
    503: ErrorCode.SERVICE_UNAVAILABLE,
    504: ErrorCode.TIMEOUT,
}


def error_response(
    status: int,
    code: str,
    message: str,
    details: Any = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ApiErrorResponse(
        error=ErrorDetail(
            code=code, message=message, details=details, request_id=request_id_var.get()
        )
    )
    return JSONResponse(status_code=status, content=body.model_dump(mode="json"), headers=headers)


def validation_issues(errors: Sequence[Any]) -> list[dict[str, str]]:
    """Pydantic errors → `[{ path, message }]`, same shape as nest-boilerplate."""
    issues = []
    for error in errors:
        location = [str(part) for part in error.get("loc", ())]
        if location[:1] == ["body"]:
            location = location[1:]
        issues.append({"path": ".".join(location), "message": str(error.get("msg", "Invalid"))})
    return issues


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(DomainError)
    async def _domain(_request: Request, exc: DomainError) -> JSONResponse:
        status = STATUS_BY_KIND[exc.kind]
        if status >= 500:
            log.warning("domain_error", code=exc.code, message=exc.message, details=exc.details)
        return error_response(status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(
            422, ErrorCode.VALIDATION_FAILED, "Validation failed", validation_issues(exc.errors())
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        status = exc.status_code
        if status == 404 and request.scope.get("route") is None:
            code, message = ErrorCode.ROUTE_NOT_FOUND, f"Cannot {request.method} {request.url.path}"
        else:
            code = CODE_BY_STATUS.get(
                status, ErrorCode.INTERNAL_ERROR if status >= 500 else ErrorCode.BAD_REQUEST
            )
            message = "Internal server error" if status >= 500 else str(exc.detail)
        return error_response(status, code, message, headers=exc.headers)
