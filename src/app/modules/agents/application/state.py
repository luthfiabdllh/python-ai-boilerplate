"""The conversation `state` handed to callers: compressed, signed, agent-bound.

The service is stateless, so the caller stores the agent's history (messages,
tool calls, tool results) and sends it back. The history decides what the
model believes happened, so it must not be forgeable: the token is
`base64url(version | zlib(history) | HMAC-SHA256(secret, agent | payload))`
and is rejected when the MAC, the agent or the size does not match.
"""

import base64
import binascii
import hashlib
import hmac
import zlib

from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

_VERSION = b"\x01"
_MAC_SIZE = 32


def _invalid(message: str) -> DomainError:
    return DomainError("validation", ErrorCode.AGENT_STATE_INVALID, message)


class StateCodec:
    def __init__(self, secret: str, *, max_bytes: int) -> None:
        self._key = hashlib.sha256(secret.encode()).digest()
        self._max = max_bytes

    def _mac(self, agent: str, payload: bytes) -> bytes:
        return hmac.new(self._key, agent.encode() + b"\x00" + payload, hashlib.sha256).digest()

    def encode(self, agent: str, history: bytes) -> str:
        payload = zlib.compress(history, level=6)
        token = _VERSION + payload + self._mac(agent, payload)
        return base64.urlsafe_b64encode(token).decode().rstrip("=")

    def decode(self, agent: str, state: str) -> bytes:
        if len(state) > self._max:
            raise _invalid("The state is too large.")
        try:
            token = base64.urlsafe_b64decode(state + "=" * (-len(state) % 4))
        except (binascii.Error, ValueError) as exc:
            raise _invalid("The state is malformed.") from exc
        if len(token) <= 1 + _MAC_SIZE or token[:1] != _VERSION:
            raise _invalid("The state is malformed.")
        payload, mac = token[1:-_MAC_SIZE], token[-_MAC_SIZE:]
        if not hmac.compare_digest(mac, self._mac(agent, payload)):
            raise _invalid("The state was not issued for this agent or was modified.")
        try:
            decompressor = zlib.decompressobj()
            history = decompressor.decompress(payload, self._max)
        except zlib.error as exc:
            raise _invalid("The state is malformed.") from exc
        if decompressor.unconsumed_tail:
            raise _invalid("The state is too large.")
        return history
