"""HTTP schemas of the chat module (camelCase on the wire)."""

from typing import Any, Literal

from pydantic import Field

from app.core.http.envelope import ApiModel
from app.modules.chat.application.ports import ModelInfo, Reply, Usage
from app.modules.chat.domain.conversation import ChatMessage


class MessageIn(ApiModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

    def to_domain(self) -> ChatMessage:
        return ChatMessage(self.role, self.content)


class GenerationParams(ApiModel):
    model: str | None = Field(
        default=None, description="Model alias (GET /v1/chat/models). Empty = `default`."
    )
    instructions: str | None = Field(
        default=None,
        max_length=20_000,
        description="Extra instructions appended to the system prompt.",
    )
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, ge=1)


class ChatRequest(GenerationParams):
    messages: list[MessageIn] = Field(
        min_length=1, description="Oldest first; the last message must be from the user."
    )

    def domain_messages(self) -> tuple[ChatMessage, ...]:
        return tuple(message.to_domain() for message in self.messages)


class MessageOut(ApiModel):
    role: Literal["user", "assistant"]
    content: str


class UsageOut(ApiModel):
    input_tokens: int
    output_tokens: int
    requests: int

    @classmethod
    def of(cls, usage: Usage) -> "UsageOut":
        return cls(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            requests=usage.requests,
        )


class ChatReply(ApiModel):
    message: MessageOut
    model: str
    usage: UsageOut

    @classmethod
    def of(cls, reply: Reply) -> "ChatReply":
        return cls(
            message=MessageOut(role=reply.message.role, content=reply.message.content),
            model=reply.model,
            usage=UsageOut.of(reply.usage),
        )


class ModelOut(ApiModel):
    alias: str
    provider: str
    model: str
    default: bool

    @classmethod
    def of(cls, info: ModelInfo) -> "ModelOut":
        return cls(
            alias=info.alias, provider=info.provider, model=info.model, default=info.is_default
        )


class TaskInfo(ApiModel):
    name: str
    version: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class TaskResult[T](ApiModel):
    task: str
    version: str
    output: T
    model: str
    usage: UsageOut


# ── SSE events of POST /v1/chat/stream ────────────────────────────────────────
class StreamStartData(ApiModel):
    model: str


class StreamDeltaData(ApiModel):
    text: str


class StreamErrorData(ApiModel):
    code: str
    message: str
    details: Any = None
    request_id: str | None = None
