"""Response envelope, identical to nest-boilerplate `ApiResponse`:
`{ success, data?, error?: { code, message, details?, requestId? }, meta? }`.

Routes declare `-> ApiResponse[T]` and return `ok(data)`, so the OpenAPI schema
shows the real payload. Every schema is camelCase on the wire (like the
Nest/Next templates) and also accepts snake_case input.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    """Base for every request/response schema in `presentation/`."""

    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True
    )


def _is_none(value: object) -> bool:
    return value is None


class PaginationMeta(ApiModel):
    page: int
    page_size: int
    total: int
    total_pages: int


class CursorMeta(ApiModel):
    next_cursor: str | None
    has_more: bool


class ApiResponse[T](ApiModel):
    success: bool = True
    data: T
    meta: PaginationMeta | CursorMeta | dict[str, Any] | None = Field(
        default=None, exclude_if=_is_none
    )


class ErrorDetail(ApiModel):
    code: str
    message: str
    details: Any = Field(default=None, exclude_if=_is_none)
    #: Correlates the response with server logs.
    request_id: str | None = Field(default=None, exclude_if=_is_none)


class ApiErrorResponse(ApiModel):
    success: bool = False
    error: ErrorDetail


def ok[T](
    data: T, meta: PaginationMeta | CursorMeta | dict[str, Any] | None = None
) -> ApiResponse[T]:
    return ApiResponse[T](data=data, meta=meta)
