from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from app.modules.chat.application.commands import (
    GenerateReply,
    Generation,
    ListModels,
    RunTask,
    StreamReply,
)
from app.modules.chat.application.ports import (
    ChatModel,
    GenerationOptions,
    ModelInfo,
    Reply,
    StreamEvent,
    StructuredReply,
)
from app.modules.chat.application.prompts import load_prompt
from app.modules.chat.application.tasks import ChatTask
from app.modules.chat.domain.conversation import Conversation, ConversationLimits
from app.shared.domain.errors import NotFoundError, ValidationError


@dataclass(frozen=True)
class GenerationPolicy:
    limits: ConversationLimits
    default_max_output_tokens: int
    max_output_tokens: int

    def options(self, command: Generation) -> GenerationOptions:
        requested = command.max_output_tokens or self.default_max_output_tokens
        if requested > self.max_output_tokens:
            raise ValidationError(
                f"maxOutputTokens must be at most {self.max_output_tokens}.",
                [{"path": "maxOutputTokens", "message": f"at most {self.max_output_tokens}"}],
            )
        return GenerationOptions(max_output_tokens=requested, temperature=command.temperature)


def _instructions(base: str, extra: str | None) -> list[str]:
    return [base, extra] if extra and extra.strip() else [base]


class GenerateReplyHandler:
    def __init__(self, model: ChatModel, policy: GenerationPolicy) -> None:
        self._model, self._policy = model, policy

    async def handle(self, command: GenerateReply) -> Reply:
        conversation = Conversation.start(command.messages, self._policy.limits)
        return await self._model.generate(
            conversation,
            instructions=_instructions(load_prompt("system"), command.instructions),
            model=self._model.resolve_alias(command.model),
            options=self._policy.options(command),
        )


class StreamReplyHandler:
    def __init__(self, model: ChatModel, policy: GenerationPolicy) -> None:
        self._model, self._policy = model, policy

    async def handle(self, command: StreamReply) -> AsyncIterator[StreamEvent]:
        # Everything that can be rejected is checked here, before the caller
        # starts streaming, so those errors still get a normal JSON response.
        conversation = Conversation.start(command.messages, self._policy.limits)
        alias = self._model.resolve_alias(command.model)
        options = self._policy.options(command)
        return self._model.stream(
            conversation,
            instructions=_instructions(load_prompt("system"), command.instructions),
            model=alias,
            options=options,
        )


class RunTaskHandler:
    def __init__(
        self, model: ChatModel, policy: GenerationPolicy, tasks: dict[str, ChatTask[Any, Any]]
    ) -> None:
        self._model, self._policy, self._tasks = model, policy, tasks

    async def handle(self, command: RunTask) -> StructuredReply[Any]:
        task = self._tasks.get(command.task)
        if task is None:
            raise NotFoundError("Task", command.task)
        reply = await self._model.generate_structured(
            task.render(command.input),
            output_type=task.output_type_of(command.input),
            instructions=_instructions(task.instructions, command.instructions),
            model=self._model.resolve_alias(command.model),
            options=self._policy.options(command),
        )
        task.check_output(command.input, reply.output)
        return reply


class ListModelsHandler:
    def __init__(self, model: ChatModel) -> None:
        self._model = model

    async def handle(self, _query: ListModels) -> list[ModelInfo]:
        return self._model.models()
