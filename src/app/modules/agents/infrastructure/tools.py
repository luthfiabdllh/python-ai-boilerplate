"""Tools agents can use, built per run as Pydantic AI toolsets.

Tools reach other modules only through the buses and `app.shared.contracts`
(never by import), and quietly disappear when that module is disabled.
Expected failures (bad arguments, unknown document) go back to the model as a
retry message so it can correct itself; other errors fail the run.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic_ai import (
    AbstractToolset,
    ApprovalRequiredToolset,
    FilteredToolset,
    FunctionToolset,
    ModelRetry,
    PrefixedToolset,
    RunContext,
    Tool,
)

from app.modules.agents.application.definitions import AgentDefinition
from app.modules.agents.settings import McpServer
from app.shared.application.cqrs import CommandBus, QueryBus
from app.shared.application.events import EventPublisher
from app.shared.contracts.agents import NotificationRequested
from app.shared.contracts.inference import DescribePredictors, RunPredictor
from app.shared.contracts.rag import SearchKnowledge
from app.shared.domain.errors import DomainError

#: Results longer than this are cut before going back to the model.
MAX_TOOL_RESULT_CHARS = 20_000


@dataclass
class AgentDeps:
    agent: str
    commands: CommandBus
    queries: QueryBus
    events: EventPublisher
    #: From the caller (`context`), e.g. namespace, user id, locale.
    context: dict[str, str]


def _retry_on_domain_error(exc: DomainError) -> ModelRetry:
    details = f" Details: {exc.details}" if exc.details else ""
    return ModelRetry(f"{exc.code}: {exc.message}{details}")


# ── Built-in tools ────────────────────────────────────────────────────────────
def current_time(timezone: str = "UTC") -> str:
    """Current date and time, ISO 8601.

    Args:
        timezone: IANA name, e.g. `Asia/Jakarta`.
    """
    try:
        return datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ModelRetry(f"Unknown timezone '{timezone}'. Use an IANA name.") from exc


async def search_knowledge(
    ctx: RunContext[AgentDeps], query: str, top_k: int = 5
) -> list[dict[str, Any]]:
    """Searches the organisation's knowledge base. Returns numbered passages.

    Args:
        query: What to look for, in natural language or keywords.
        top_k: How many passages (1-10).
    """
    try:
        hits = await ctx.deps.queries.execute(
            SearchKnowledge(ctx.deps.context["namespace"], query, max(1, min(top_k, 10)))
        )
    except DomainError as exc:
        raise _retry_on_domain_error(exc) from exc
    return [
        {
            "n": number,
            "title": hit.title,
            "heading": hit.heading,
            "content": hit.content,
            "source": hit.external_id,
        }
        for number, hit in enumerate(hits, start=1)
    ]


async def notify(ctx: RunContext[AgentDeps], channel: str, message: str) -> str:
    """Sends a notification. Requires a human approval before it runs.

    Args:
        channel: Who or where to notify, e.g. `team-ops` or an email address.
        message: The text to send.
    """
    await ctx.deps.events.publish(
        [
            NotificationRequested(
                aggregate_id=ctx.tool_call_id or "unknown",
                agent=ctx.deps.agent,
                channel=channel,
                message=message,
                context=ctx.deps.context,
            )
        ]
    )
    return f"Notification to {channel} queued."


# ── Toolset assembly ──────────────────────────────────────────────────────────
class ToolCatalog:
    def __init__(
        self, queries: QueryBus, commands: CommandBus, mcp_servers: Sequence[McpServer]
    ) -> None:
        self._queries, self._commands = queries, commands
        self._mcp = {server.name: server for server in mcp_servers}

    def validate(self, agent: AgentDefinition) -> None:
        """Fails at startup on unknown tool names or MCP servers."""
        known = {"current_time", "search_knowledge", "predictors", "notify"}
        for tool in agent.tools:
            if tool.startswith("mcp:"):
                server = tool.removeprefix("mcp:")
                if server not in self._mcp:
                    raise ValueError(f"Agent '{agent.name}': unknown MCP server '{server}'")
            elif tool not in known:
                raise ValueError(f"Agent '{agent.name}': unknown tool '{tool}'")

    async def toolsets(self, agent: AgentDefinition) -> list[AbstractToolset[AgentDeps]]:
        functions: list[Tool[AgentDeps]] = []
        toolsets: list[AbstractToolset[AgentDeps]] = []
        for name in agent.tools:
            match name:
                case "current_time":
                    functions.append(Tool(current_time))
                case "search_knowledge" if self._queries.handles(SearchKnowledge):
                    functions.append(Tool(search_knowledge))
                case "predictors" if self._queries.handles(DescribePredictors):
                    functions.extend(await self._predictor_tools())
                case "notify":
                    functions.append(Tool(notify, requires_approval=True))
                case _ if name.startswith("mcp:"):
                    toolsets.append(_mcp_toolset(self._mcp[name.removeprefix("mcp:")]))
                case _:
                    pass  # the module behind this tool is disabled
        return [FunctionToolset(functions), *toolsets]

    async def _predictor_tools(self) -> list[Tool[AgentDeps]]:
        tools: list[Tool[AgentDeps]] = []
        for predictor in await self._queries.execute(DescribePredictors()):
            if not predictor.loaded:
                continue
            tools.append(
                Tool.from_schema(
                    _predictor_call(self._commands, predictor.name),
                    name="predict_" + re.sub(r"\W+", "_", predictor.name),
                    description=f"{predictor.description} (task: {predictor.task})",
                    json_schema=predictor.input_schema,
                )
            )
        return tools


def _predictor_call(commands: CommandBus, name: str) -> Any:
    async def call(**arguments: Any) -> dict[str, Any]:
        try:
            result = await commands.execute(RunPredictor(name, arguments))
        except DomainError as exc:
            raise _retry_on_domain_error(exc) from exc
        return {"model": result.model, "version": result.version, **result.output}

    return call


def _mcp_toolset(server: McpServer) -> AbstractToolset[AgentDeps]:
    from pydantic_ai.mcp import MCPToolset  # needs the `mcp` extra; imported only when used

    toolset: AbstractToolset[AgentDeps] = MCPToolset(
        server.url,
        id=server.name,
        headers={key: value.get_secret_value() for key, value in server.headers.items()},
    )
    if server.allowed_tools:
        allowed = set(server.allowed_tools)
        toolset = FilteredToolset(toolset, lambda _ctx, tool: tool.name in allowed)
    toolset = PrefixedToolset(toolset, server.name)
    if server.require_approval:
        toolset = ApprovalRequiredToolset(toolset)
    return toolset


def shorten(content: Any) -> str:
    text = content if isinstance(content, str) else repr(content)
    return text if len(text) <= MAX_TOOL_RESULT_CHARS else text[:MAX_TOOL_RESULT_CHARS] + "…"
