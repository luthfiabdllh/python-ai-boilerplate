"""What the chat use cases need from a language model, and what they get back.

Implemented by `infrastructure.pydantic_ai_chat_model.PydanticAiChatModel`;
tests use the same adapter with `mock:*` models, or a fake of this Protocol.
"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from app.modules.chat.domain.conversation import ChatMessage, Conversation


@dataclass(frozen=True)
class GenerationOptions:
    max_output_tokens: int
    temperature: float | None = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    requests: int


@dataclass(frozen=True)
class Reply:
    message: ChatMessage
    model: str
    usage: Usage


@dataclass(frozen=True)
class StructuredReply[T]:
    output: T
    model: str
    usage: Usage


@dataclass(frozen=True)
class ModelInfo:
    alias: str
    provider: str
    model: str
    is_default: bool


# ── Stream events: started → delta* → completed (failures raise DomainError) ──
@dataclass(frozen=True)
class StreamStarted:
    model: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class StreamCompleted:
    reply: Reply


type StreamEvent = StreamStarted | TextDelta | StreamCompleted


class ChatModel(Protocol):
    def models(self) -> list[ModelInfo]: ...

    def resolve_alias(self, alias: str | None) -> str:
        """The alias that will be used; raises LLM_MODEL_UNKNOWN for an unknown one."""
        ...

    async def generate(
        self,
        conversation: Conversation,
        *,
        instructions: Sequence[str],
        model: str,
        options: GenerationOptions,
    ) -> Reply: ...

    def stream(
        self,
        conversation: Conversation,
        *,
        instructions: Sequence[str],
        model: str,
        options: GenerationOptions,
    ) -> AsyncIterator[StreamEvent]: ...

    async def generate_structured[T](
        self,
        prompt: str,
        *,
        output_type: type[T],
        instructions: Sequence[str],
        model: str,
        options: GenerationOptions,
    ) -> StructuredReply[T]: ...
