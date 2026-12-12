"""Chat use cases. Generating text has a cost and no stored state, so the
use cases are commands (actions), not queries (reads)."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.modules.chat.application.ports import ModelInfo, Reply, StreamEvent, StructuredReply
from app.modules.chat.domain.conversation import ChatMessage
from app.shared.application.cqrs import Command, Query


@dataclass(frozen=True, kw_only=True)
class Generation:
    #: Model alias from LLM_MODELS; None = `default`.
    model: str | None = None
    #: Extra instructions from the caller, appended to the system prompt.
    instructions: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None


@dataclass(frozen=True, kw_only=True)
class GenerateReply(Generation, Command[Reply]):
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True, kw_only=True)
class StreamReply(Generation, Command[AsyncIterator[StreamEvent]]):
    """Validated eagerly: the returned iterator only fails with model errors."""

    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True, kw_only=True)
class RunTask(Generation, Command[StructuredReply[Any]]):
    task: str
    input: BaseModel


@dataclass(frozen=True)
class ListModels(Query[list[ModelInfo]]):
    pass
