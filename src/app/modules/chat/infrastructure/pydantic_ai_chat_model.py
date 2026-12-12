"""`ChatModel` port implemented with Pydantic AI (the only place it is used)."""

from collections.abc import AsyncIterator, Sequence

from pydantic_ai import Agent, AgentRunResultEvent, PartDeltaEvent, PartStartEvent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    TextPartDelta,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage

from app.core.llm.catalog import LlmCatalog
from app.core.llm.errors import translate_llm_errors
from app.core.llm.settings import DEFAULT_ALIAS
from app.core.metrics import record_llm_usage
from app.modules.chat.application.ports import (
    GenerationOptions,
    ModelInfo,
    Reply,
    StreamCompleted,
    StreamEvent,
    StreamStarted,
    StructuredReply,
    TextDelta,
    Usage,
)
from app.modules.chat.domain.conversation import ChatMessage, Conversation


class PydanticAiChatModel:
    def __init__(self, catalog: LlmCatalog) -> None:
        self._catalog = catalog

    def models(self) -> list[ModelInfo]:
        return [
            ModelInfo(spec.alias, spec.provider, spec.model, spec.alias == DEFAULT_ALIAS)
            for spec in self._catalog.specs
        ]

    def resolve_alias(self, alias: str | None) -> str:
        return self._catalog.resolve(alias).spec.alias

    async def generate(
        self,
        conversation: Conversation,
        *,
        instructions: Sequence[str],
        model: str,
        options: GenerationOptions,
    ) -> Reply:
        agent = self._agent(model, instructions, str)
        with translate_llm_errors(model=model):
            result = await agent.run(
                conversation.prompt,
                message_history=_history(conversation),
                model_settings=_settings(options),
                timeout=self._catalog.settings.timeout_seconds,
            )
        return Reply(ChatMessage("assistant", result.output), model, _usage(result.usage, model))

    async def stream(
        self,
        conversation: Conversation,
        *,
        instructions: Sequence[str],
        model: str,
        options: GenerationOptions,
    ) -> AsyncIterator[StreamEvent]:
        agent = self._agent(model, instructions, str)
        yield StreamStarted(model)
        with translate_llm_errors(model=model):
            async with agent.run_stream_events(
                conversation.prompt,
                message_history=_history(conversation),
                model_settings=_settings(options),
                timeout=self._catalog.settings.timeout_seconds,
            ) as events:
                async for event in events:
                    match event:
                        case PartStartEvent(part=TextPart(content=text)) if text:
                            yield TextDelta(text)
                        case PartDeltaEvent(delta=TextPartDelta(content_delta=text)) if text:
                            yield TextDelta(text)
                        case AgentRunResultEvent(result=result):
                            message = ChatMessage("assistant", result.output)
                            yield StreamCompleted(
                                Reply(message, model, _usage(result.usage, model))
                            )
                        case _:
                            pass

    async def generate_structured[T](
        self,
        prompt: str,
        *,
        output_type: type[T],
        instructions: Sequence[str],
        model: str,
        options: GenerationOptions,
    ) -> StructuredReply[T]:
        agent = self._agent(model, instructions, output_type)
        with translate_llm_errors(model=model):
            result = await agent.run(
                prompt,
                model_settings=_settings(options),
                timeout=self._catalog.settings.timeout_seconds,
            )
        return StructuredReply(result.output, model, _usage(result.usage, model))

    def _agent[T](
        self, alias: str, instructions: Sequence[str], output_type: type[T]
    ) -> Agent[None, T]:
        # Agents are cheap to build; one per call keeps instructions per request.
        return Agent(
            self._catalog.resolve(alias).model,
            output_type=output_type,
            instructions="\n\n".join(instructions),
            name="chat",
        )


def _history(conversation: Conversation) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(m.content)])
        if m.role == "user"
        else ModelResponse(parts=[TextPart(m.content)])
        for m in conversation.history
    ]


def _settings(options: GenerationOptions) -> ModelSettings:
    settings = ModelSettings(max_tokens=options.max_output_tokens)
    if options.temperature is not None:
        settings["temperature"] = options.temperature
    return settings


def _usage(usage: RunUsage, model: str) -> Usage:
    record_llm_usage("chat", model, usage.input_tokens or 0, usage.output_tokens or 0)
    return Usage(
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        requests=usage.requests,
    )
