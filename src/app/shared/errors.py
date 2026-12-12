"""Stable, machine-readable error codes returned in `error.code`.

These are part of the API contract with callers (nest-boilerplate uses the same
generic codes): never rename or reuse a code. Messages are English and may
change; clients should switch on codes. Module-specific codes are added here,
grouped by module, so the full list stays discoverable.
"""

from enum import StrEnum


class ErrorCode(StrEnum):
    # ── Generic (shared with nest-boilerplate) ───────────────────────────────
    INTERNAL_ERROR = "INTERNAL_ERROR"
    BAD_REQUEST = "BAD_REQUEST"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    ROUTE_NOT_FOUND = "ROUTE_NOT_FOUND"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
    CONFLICT = "CONFLICT"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    RATE_LIMITED = "RATE_LIMITED"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"

    # ── Service-to-service auth ──────────────────────────────────────────────
    #: A `/v1` route called without a valid `X-Api-Key`.
    API_KEY_INVALID = "API_KEY_INVALID"
    # generator:error-codes  # noqa: ERA001
