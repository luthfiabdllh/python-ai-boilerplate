"""`AgentRunner` with Pydantic AI: a fresh Agent per run (instructions, tools
and model are per request), history restored from the verified state."""

from collections.abc import AsyncIterator
from typing import Any

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentRunResultEvent,
    DeferredToolRequests,
    DeferredToolResults,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessagesTypeAdapter,
    PartDeltaEvent,
    PartStartEvent,
    ToolDenied,
    UsageLimits,
)
from pydantic_ai import exceptions as ai
from pydantic_ai.messages import ModelMessage, TextPart, TextPartDelta

from app.core.llm.catalog import LlmCatalog
from app.core.llm.errors import translate_llm_errors
from app.core.metrics import record_llm_usage
from app.modules.agents.application.ports import (
    RunEvent,
    RunFinished,
    RunOutcome,
    RunRequest,
    RunStarted,
    TextDelta,
    ToolCalled,
    ToolReturned,
    Usage,
)
from app.modules.agents.domain.approval import PendingApproval
from app.modules.agents.infrastructure.tools import AgentDeps, ToolCatalog, shorten
from app.shared.application.cqrs import CommandBus, QueryBus
from app.shared.application.events import EventPublisher
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

type Output = str | DeferredToolRequests


class PydanticAiAgentRunner:
    def __init__(
        self,
        llm: LlmCatalog,
        tools: ToolCatalog,
        *,
        commands: CommandBus,
        queries: QueryBus,
        events: EventPublisher,
        timeout_seconds: float,
    ) -> None:
        self._llm, self._tools = llm, tools
        self._commands, self._queries, self._events = commands, queries, events
        self._timeout = timeout_seconds

    def resolve_model(self, alias: str | None) -> str:
        return self._llm.resolve(alias).spec.alias

    async def _prepare(
        self, request: RunRequest
    ) -> tuple[Agent[AgentDeps, Output], dict[str, Any]]:
        instructions = [request.agent.instructions]
        if request.instructions and request.instructions.strip():
            instructions.append(request.instructions)
        agent: Agent[AgentDeps, Output] = Agent(
            self._llm.resolve(request.model).model,
            output_type=[str, DeferredToolRequests],
            deps_type=AgentDeps,
            instructions="\n\n".join(instructions),
            toolsets=await self._tools.toolsets(request.agent),
            name=request.agent.name,
        )
        limits = request.agent.limits
        kwargs: dict[str, Any] = {
            "message_history": _history(request.history),
            "deferred_tool_results": _decisions(request),
            "deps": AgentDeps(
                agent=request.agent.name,
                commands=self._commands,
                queries=self._queries,
                events=self._events,
                context=dict(request.context),
            ),
            "usage_limits": UsageLimits(
                request_limit=limits.max_requests,
                tool_calls_limit=limits.max_tool_calls,
                total_tokens_limit=limits.max_total_tokens,
            ),
            "timeout": self._timeout,
        }
        return agent, kwargs

    async def run(self, request: RunRequest) -> RunOutcome:
        agent, kwargs = await self._prepare(request)
        with _AgentErrors(request.model):
            result = await agent.run(request.message, **kwargs)
        return _outcome(result, request.model)

    async def stream(self, request: RunRequest) -> AsyncIterator[RunEvent]:
        agent, kwargs = await self._prepare(request)
        yield RunStarted(request.model)
        with _AgentErrors(request.model):
            async with agent.run_stream_events(request.message, **kwargs) as events:
                async for event in events:
                    match event:
                        case PartStartEvent(part=TextPart(content=text)) if text:
                            yield TextDelta(text)
                        case PartDeltaEvent(delta=TextPartDelta(content_delta=text)) if text:
                            yield TextDelta(text)
                        case FunctionToolCallEvent(part=part):
                            yield ToolCalled(part.tool_call_id, part.tool_name, part.args_as_dict())
                        case FunctionToolResultEvent(part=part):
                            yield ToolReturned(
                                tool_call_id=part.tool_call_id,
                                tool=part.tool_name,
                                content=shorten(part.model_response_str()),
                                ok=part.outcome == "success",
                            )
                        case AgentRunResultEvent(result=result):
                            yield RunFinished(_outcome(result, request.model))
                        case _:
                            pass


class _AgentErrors:
    """Agent-specific failures first, then the shared LLM error mapping."""

    def __init__(self, model: str) -> None:
        self._llm = translate_llm_errors(model=model)

    def __enter__(self) -> None:
        self._llm.__enter__()

    def __exit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, tb: Any
    ) -> bool | None:
        if isinstance(exc, ai.UsageLimitExceeded):
            raise DomainError(
                "validation",
                ErrorCode.AGENT_LIMIT_EXCEEDED,
                "The agent reached its limits.",
                {"reason": str(exc)},
            ) from exc
        if isinstance(exc, ai.UserError) and "tool" in str(exc).lower():
            # Approvals that do not match the pending calls (Pydantic AI checks them).
            raise DomainError(
                "validation",
                ErrorCode.AGENT_APPROVAL_INVALID,
                "The approvals do not match the pending tool calls.",
                {"reason": str(exc)},
            ) from exc
        return self._llm.__exit__(kind, exc, tb)


def _history(data: bytes | None) -> list[ModelMessage] | None:
    return ModelMessagesTypeAdapter.validate_json(data) if data else None


def _decisions(request: RunRequest) -> DeferredToolResults | None:
    if not request.approvals:
        return None
    return DeferredToolResults(
        approvals={
            a.tool_call_id: True
            if a.approved
            else ToolDenied(a.reason or "The user denied this tool call.")
            for a in request.approvals
        }
    )


def _outcome(result: AgentRunResult[Output], model: str) -> RunOutcome:
    usage = result.usage
    record_llm_usage("agents", model, usage.input_tokens or 0, usage.output_tokens or 0)
    output = result.output
    pending = (
        [
            PendingApproval(call.tool_call_id, call.tool_name, call.args_as_dict())
            for call in output.approvals
        ]
        if isinstance(output, DeferredToolRequests)
        else []
    )
    return RunOutcome(
        status="awaiting_approval" if pending else "completed",
        output=output if isinstance(output, str) else "",
        pending_approvals=pending,
        history=result.all_messages_json(),
        model=model,
        usage=Usage(
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            requests=usage.requests,
            tool_calls=usage.tool_calls,
        ),
    )
