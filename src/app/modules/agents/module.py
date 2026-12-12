"""Agents module: tool-using agents (Pydantic AI) with approvals and MCP.

Composition root of the module. Pass `settings`, `llm` or `agents` to
override the defaults (tests do).
"""

from app.core.health import HealthStatus
from app.core.llm.catalog import LlmCatalog
from app.core.llm.settings import LlmSettings
from app.core.modules import ModuleContext
from app.modules.agents.application.commands import (
    ListAgents,
    ListAgentsHandler,
    RunAgent,
    RunAgentHandler,
    StreamAgent,
    StreamAgentHandler,
)
from app.modules.agents.application.definitions import AgentDefinition, default_agents
from app.modules.agents.application.state import StateCodec
from app.modules.agents.infrastructure.runner import PydanticAiAgentRunner
from app.modules.agents.infrastructure.tools import ToolCatalog
from app.modules.agents.presentation.router import router
from app.modules.agents.settings import AgentsSettings


class AgentsModule:
    name = "agents"

    def __init__(
        self,
        settings: AgentsSettings | None = None,
        *,
        llm: LlmCatalog | None = None,
        agents: list[AgentDefinition] | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._agents = agents

    def register(self, ctx: ModuleContext) -> None:
        settings = self._settings or AgentsSettings()
        llm = self._llm or LlmCatalog(LlmSettings())
        agents = self._agents if self._agents is not None else default_agents()
        container = ctx.container

        tools = ToolCatalog(container.query_bus, container.command_bus, settings.mcp_servers)
        for agent in agents:
            tools.validate(agent)  # unknown tools or MCP servers fail at startup
        runner = PydanticAiAgentRunner(
            llm,
            tools,
            commands=container.command_bus,
            queries=container.query_bus,
            events=container.event_bus,
            timeout_seconds=settings.timeout_seconds,
        )
        codec = StateCodec(
            settings.state_secret.get_secret_value(), max_bytes=settings.max_state_bytes
        )

        container.command_bus.register(RunAgent, RunAgentHandler(agents, runner, codec))
        container.command_bus.register(StreamAgent, StreamAgentHandler(agents, runner, codec))
        container.query_bus.register(ListAgents, ListAgentsHandler(agents))
        ctx.include_router(router)

        async def health() -> HealthStatus:
            return HealthStatus(
                up=True,
                details={
                    "agents": [a.name for a in agents],
                    "mcpServers": [s.name for s in settings.mcp_servers],
                },
            )

        ctx.add_health_check("agents", health)
