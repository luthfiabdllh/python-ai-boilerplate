"""Maps Pydantic AI / provider failures to `DomainError`s with stable codes.

Adapters wrap model calls in `translate_llm_errors()` so the HTTP layer (and
SSE `error` events) never see provider-specific exceptions or messages.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from pydantic_ai import exceptions as ai

from app.core.logging import get_logger
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

log = get_logger(__name__)


def to_domain_error(exc: Exception, *, model: str) -> DomainError | None:
    """The DomainError for a model failure, or None when `exc` is not one."""
    details = {"model": model}
    match exc:
        case DomainError():
            return exc
        case ai.ModelRateLimitError() | ai.ModelQuotaExceededError():
            return DomainError(
                "rate_limited",
                ErrorCode.LLM_RATE_LIMITED,
                "The model provider is rate limiting requests.",
                details,
            )
        case ai.ModelContextWindowExceededError():
            return DomainError(
                "payload_too_large",
                ErrorCode.LLM_CONTEXT_TOO_LONG,
                "The conversation is too long for the model.",
                details,
            )
        case ai.ModelTimeoutError() | ai.RunTimedOut():
            return DomainError(
                "timeout", ErrorCode.LLM_TIMEOUT, "The model did not answer in time.", details
            )
        case ai.UnexpectedModelBehavior() | ai.UsageLimitExceeded():
            return DomainError(
                "unavailable",
                ErrorCode.LLM_OUTPUT_INVALID,
                "The model returned an unusable answer.",
                details,
            )
        case ai.ModelAPIError() | ai.AgentRunError():
            # Authentication, unknown model, provider outage, connection errors:
            # the caller cannot fix them, the operator can (logged with the cause).
            return DomainError(
                "unavailable",
                ErrorCode.LLM_UNAVAILABLE,
                "The model provider is unavailable.",
                details,
            )
    return None


@contextmanager
def translate_llm_errors(*, model: str) -> Iterator[None]:
    try:
        yield
    except DomainError:
        raise
    except Exception as exc:
        error = to_domain_error(exc, model=model)
        if error is None:
            raise
        log.warning(
            "llm_call_failed", model=model, code=error.code, error=f"{type(exc).__name__}: {exc}"
        )
        raise error from exc
