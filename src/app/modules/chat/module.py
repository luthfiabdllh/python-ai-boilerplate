"""Chat module: conversations (JSON + SSE) and structured-output tasks.

Composition root of the module: builds the adapter, registers handlers and
routes. Pass `settings` / `llm` to override them (tests do).
"""

from app.core.health import HealthStatus
from app.core.llm.catalog import LlmCatalog
from app.core.llm.settings import LlmSettings
from app.core.modules import ModuleContext
from app.modules.chat.application.commands import GenerateReply, ListModels, RunTask, StreamReply
from app.modules.chat.application.handlers import (
    GenerateReplyHandler,
    GenerationPolicy,
    ListModelsHandler,
    RunTaskHandler,
    StreamReplyHandler,
)
from app.modules.chat.application.tasks import TASKS
from app.modules.chat.domain.conversation import ConversationLimits
from app.modules.chat.infrastructure.pydantic_ai_chat_model import PydanticAiChatModel
from app.modules.chat.presentation.router import build_router
from app.modules.chat.settings import ChatSettings


class ChatModule:
    name = "chat"

    def __init__(self, settings: ChatSettings | None = None, llm: LlmCatalog | None = None) -> None:
        self._settings = settings
        self._llm = llm

    def register(self, ctx: ModuleContext) -> None:
        settings = self._settings or ChatSettings()
        llm = self._llm or LlmCatalog(LlmSettings())
        model = PydanticAiChatModel(llm)
        policy = GenerationPolicy(
            limits=ConversationLimits(settings.max_messages, settings.max_input_chars),
            default_max_output_tokens=settings.default_max_output_tokens,
            max_output_tokens=settings.max_output_tokens,
        )

        commands, queries = ctx.container.command_bus, ctx.container.query_bus
        commands.register(GenerateReply, GenerateReplyHandler(model, policy))
        commands.register(StreamReply, StreamReplyHandler(model, policy))
        commands.register(RunTask, RunTaskHandler(model, policy, TASKS))
        queries.register(ListModels, ListModelsHandler(model))

        ctx.include_router(build_router(TASKS))

        async def health() -> HealthStatus:
            # Configuration only: probing the provider would cost money on every check.
            return HealthStatus(up=True, details={"models": [spec.alias for spec in llm.specs]})

        ctx.add_health_check("chat", health)
