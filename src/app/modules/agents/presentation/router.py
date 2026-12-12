"""Agent routes. A conversation is a series of runs; each response carries a
signed `state` that the caller stores and sends with the next run.

    1. {"message": "…", "context": {"namespace": "acme"}}         → completed | awaiting_approval
    2. {"state": "…", "approvals": [{"toolCallId": "…", "approved": true}]}  → continues the run
    3. {"state": "…", "message": "follow-up question"}           → next turn
"""

from collections.abc import AsyncIterable, AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Path
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import Field

from app.core.context import request_id_var
from app.core.http.deps import CommandBusDep, QueryBusDep
from app.core.http.envelope import ApiModel, ApiResponse, ok
from app.core.logging import get_logger
from app.core.telemetry import report_exception
from app.modules.agents.application.commands import (
    AgentResult,
    ListAgents,
    RunAgent,
    StreamAgent,
)
from app.modules.agents.application.ports import (
    RunEvent,
    RunStarted,
    TextDelta,
    ToolCalled,
    ToolReturned,
)
from app.modules.agents.domain.approval import Approval
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

log = get_logger(__name__)

router = APIRouter(prefix="/agents", tags=["agents"])

AgentName = Annotated[str, Path(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


class ApprovalIn(ApiModel):
    tool_call_id: str = Field(min_length=1)
    approved: bool
    reason: str | None = Field(default=None, max_length=2_000)


class RunRequestBody(ApiModel):
    message: str | None = Field(default=None, max_length=50_000)
    state: str | None = Field(default=None, description="`state` from the previous response.")
    approvals: list[ApprovalIn] = Field(default_factory=list)
    context: dict[str, str] = Field(
        default_factory=dict, description="Values tools may use, e.g. `namespace`, `userId`."
    )
    model: str | None = Field(default=None, description="Model alias; empty = the agent's default.")
    instructions: str | None = Field(default=None, max_length=20_000)


class PendingApprovalOut(ApiModel):
    tool_call_id: str
    tool: str
    args: dict[str, Any]


class UsageOut(ApiModel):
    input_tokens: int
    output_tokens: int
    requests: int
    tool_calls: int


class AgentRunOut(ApiModel):
    status: Literal["completed", "awaiting_approval"]
    output: str
    pending_approvals: list[PendingApprovalOut]
    state: str
    model: str
    usage: UsageOut

    @classmethod
    def of(cls, result: AgentResult) -> "AgentRunOut":
        o = result.outcome
        return cls(
            status=o.status,
            output=o.output,
            pending_approvals=[
                PendingApprovalOut(tool_call_id=p.tool_call_id, tool=p.tool, args=p.args)
                for p in o.pending_approvals
            ],
            state=result.state,
            model=o.model,
            usage=UsageOut(
                input_tokens=o.usage.input_tokens,
                output_tokens=o.usage.output_tokens,
                requests=o.usage.requests,
                tool_calls=o.usage.tool_calls,
            ),
        )


class AgentInfo(ApiModel):
    name: str
    description: str
    tools: list[str]
    model: str | None
    required_context: list[str]


class StreamStartData(ApiModel):
    model: str


class StreamDeltaData(ApiModel):
    text: str


class ToolCallData(ApiModel):
    tool_call_id: str
    tool: str
    args: dict[str, Any]


class ToolResultData(ApiModel):
    tool_call_id: str
    tool: str
    content: str
    ok: bool


class StreamErrorData(ApiModel):
    code: str
    message: str
    details: Any = None
    request_id: str | None = None


_STREAM_DESCRIPTION = """Server-Sent Events, in this order:

| event         | data                                                     |
|---------------|----------------------------------------------------------|
| `start`       | `{ model }`                                              |
| `delta`       | `{ text }` — repeated; concatenate them                  |
| `tool_call`   | `{ toolCallId, tool, args }`                             |
| `tool_result` | `{ toolCallId, tool, content, ok }`                      |
| `done`        | `AgentRunOut` (same as `POST …/run`, includes `state`)   |
| `error`       | `{ code, message, details?, requestId }`                 |
"""


def _params(name: str, body: RunRequestBody) -> dict[str, Any]:
    return {
        "agent": name,
        "message": body.message,
        "state": body.state,
        "approvals": tuple(Approval(a.tool_call_id, a.approved, a.reason) for a in body.approvals),
        "context": body.context,
        "model": body.model,
        "instructions": body.instructions,
    }


@router.get("", summary="Agents and their tools")
async def list_agents(queries: QueryBusDep) -> ApiResponse[list[AgentInfo]]:
    return ok(
        [
            AgentInfo(
                name=a.name,
                description=a.description,
                tools=list(a.tools),
                model=a.model,
                required_context=list(a.required_context),
            )
            for a in await queries.execute(ListAgents())
        ]
    )


@router.post("/{name}/run", summary="Run an agent (one turn, or continue after approvals)")
async def run(
    name: AgentName, body: RunRequestBody, commands: CommandBusDep
) -> ApiResponse[AgentRunOut]:
    return ok(AgentRunOut.of(await commands.execute(RunAgent(**_params(name, body)))))


async def _open_stream(
    name: AgentName, body: RunRequestBody, commands: CommandBusDep
) -> AsyncIterator[RunEvent | AgentResult]:
    return await commands.execute(StreamAgent(**_params(name, body)))


@router.post(
    "/{name}/stream",
    response_class=EventSourceResponse,
    summary="Run an agent (SSE)",
    description=_STREAM_DESCRIPTION,
)
async def stream(
    events: Annotated[AsyncIterator[RunEvent | AgentResult], Depends(_open_stream)],
) -> AsyncIterable[ServerSentEvent]:
    try:
        async for event in events:
            match event:
                case RunStarted(model=model):
                    yield ServerSentEvent(event="start", data=StreamStartData(model=model))
                case TextDelta(text=text):
                    yield ServerSentEvent(event="delta", data=StreamDeltaData(text=text))
                case ToolCalled(tool_call_id=call_id, tool=tool, args=args):
                    data = ToolCallData(tool_call_id=call_id, tool=tool, args=args)
                    yield ServerSentEvent(event="tool_call", data=data)
                case ToolReturned(tool_call_id=call_id, tool=tool, content=content, ok=success):
                    result = ToolResultData(
                        tool_call_id=call_id, tool=tool, content=content, ok=success
                    )
                    yield ServerSentEvent(event="tool_result", data=result)
                case AgentResult():
                    yield ServerSentEvent(event="done", data=AgentRunOut.of(event))
    except DomainError as exc:
        yield _error_event(exc.code, exc.message, exc.details)
    except Exception as exc:
        log.exception("agent_stream_failed")
        report_exception(exc)
        yield _error_event(ErrorCode.INTERNAL_ERROR, "Internal server error")


def _error_event(code: str, message: str, details: Any = None) -> ServerSentEvent:
    data = StreamErrorData(
        code=code, message=message, details=details, request_id=request_id_var.get()
    )
    return ServerSentEvent(event="error", data=data)
