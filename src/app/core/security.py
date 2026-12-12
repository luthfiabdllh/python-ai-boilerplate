"""Service-to-service auth: `X-Api-Key` must match one of API_KEYS.

Mirrors nest-boilerplate `LeadsApiKeyGuard`: keys are compared as SHA-256
digests in constant time and every key is checked (no early exit), so timing
reveals neither which key matched nor its length. With no key configured the
check is skipped (development/test only: production refuses to start).
"""

import hashlib
import hmac
from typing import Annotated

from fastapi import Header, Request

from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode()).digest()


async def require_api_key(
    request: Request, x_api_key: Annotated[str | None, Header(include_in_schema=False)] = None
) -> None:
    keys = request.app.state.container.settings.api_keys
    if not keys:
        return
    presented = _digest(x_api_key or "")
    valid = False
    for key in keys:
        valid |= hmac.compare_digest(_digest(key.get_secret_value()), presented)
    if not valid or x_api_key is None:
        raise DomainError(
            "unauthorized", ErrorCode.API_KEY_INVALID, "Missing or invalid X-Api-Key."
        )
