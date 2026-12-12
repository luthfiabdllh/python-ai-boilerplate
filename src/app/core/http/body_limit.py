"""Rejects request bodies over MAX_REQUEST_BYTES with 413 `PAYLOAD_TOO_LARGE`.

Pure ASGI, in front of everything: a declared `Content-Length` over the limit
is refused before any byte is read; a chunked body is counted while it
streams and cut off as soon as it crosses the limit. Routes may still set
tighter limits (e.g. INFERENCE_MAX_IMAGE_BYTES).
"""

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.http.errors import error_response
from app.shared.errors import ErrorCode


class _TooLargeError(Exception):
    pass


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = next((v for k, v in scope["headers"] if k == b"content-length"), None)
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            await self._reject(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def counting_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # Frameworks may turn this into their own error (FastAPI: 400
                    # "error parsing the body"); `guarded_send` replaces it with 413.
                    exceeded = True
                    raise _TooLargeError
            return message

        replaced = False

        async def guarded_send(message: Message) -> None:
            nonlocal replaced
            if not exceeded:
                await send(message)
            elif not replaced:
                replaced = True
                await self._reject(scope, receive, send)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except _TooLargeError:
            if not replaced:
                await self._reject(scope, receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = error_response(
            413,
            ErrorCode.PAYLOAD_TOO_LARGE,
            "The request body is too large.",
            {"maxBytes": self.max_bytes},
        )
        await response(scope, receive, send)
