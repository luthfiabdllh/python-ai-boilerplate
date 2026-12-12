"""A conversation sent by the caller (the service is stateless: the backend
owns the history and sends it with every request)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

type Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class ConversationLimits:
    max_messages: int
    max_input_chars: int


@dataclass(frozen=True)
class Conversation:
    """Oldest message first; the last one is the user's turn to answer."""

    messages: tuple[ChatMessage, ...]

    @classmethod
    def start(cls, messages: Sequence[ChatMessage], limits: ConversationLimits) -> "Conversation":
        if not messages:
            raise _invalid("The conversation has no messages.")
        if messages[-1].role != "user":
            raise _invalid("The last message must be from the user.")
        empty = [i for i, m in enumerate(messages) if not m.content.strip()]
        if empty:
            raise _invalid("Messages must not be empty.", {"indexes": empty})

        chars = sum(len(m.content) for m in messages)
        if len(messages) > limits.max_messages or chars > limits.max_input_chars:
            raise DomainError(
                "payload_too_large",
                ErrorCode.CHAT_INPUT_TOO_LARGE,
                "The conversation is too large.",
                {
                    "messages": len(messages),
                    "maxMessages": limits.max_messages,
                    "chars": chars,
                    "maxChars": limits.max_input_chars,
                },
            )
        return cls(tuple(messages))

    @property
    def history(self) -> tuple[ChatMessage, ...]:
        return self.messages[:-1]

    @property
    def prompt(self) -> str:
        return self.messages[-1].content


def _invalid(message: str, details: object = None) -> DomainError:
    return DomainError("validation", ErrorCode.CHAT_CONVERSATION_INVALID, message, details)
