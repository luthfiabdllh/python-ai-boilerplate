from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace

from app.modules.agents.application.definitions import AgentDefinition
from app.modules.agents.application.ports import (
    AgentRunner,
    RunEvent,
    RunFinished,
    RunOutcome,
    RunRequest,
)
from app.modules.agents.application.state import StateCodec
from app.modules.agents.domain.approval import Approval
from app.shared.application.cqrs import Command, Query
from app.shared.domain.errors import DomainError, NotFoundError, ValidationError
from app.shared.errors import ErrorCode


@dataclass(frozen=True)
class AgentResult:
    outcome: RunOutcome
    #: Signed history to send back with the next turn.
    state: str


@dataclass(frozen=True, kw_only=True)
class RunParams:
    agent: str
    message: str | None = None
    state: str | None = None
    approvals: tuple[Approval, ...] = ()
    context: Mapping[str, str] = field(default_factory=dict)
    model: str | None = None
    instructions: str | None = None


@dataclass(frozen=True, kw_only=True)
class RunAgent(RunParams, Command[AgentResult]):
    pass


@dataclass(frozen=True, kw_only=True)
class StreamAgent(RunParams, Command[AsyncIterator[RunEvent | AgentResult]]):
    """Validated eagerly; the iterator ends with an `AgentResult`."""


@dataclass(frozen=True)
class ListAgents(Query[list[AgentDefinition]]):
    pass


class _Base:
    def __init__(
        self, agents: list[AgentDefinition], runner: AgentRunner, codec: StateCodec
    ) -> None:
        self._agents = {agent.name: agent for agent in agents}
        self._runner, self._codec = runner, codec

    def _request(self, command: RunParams) -> RunRequest:
        agent = self._agents.get(command.agent)
        if agent is None:
            raise NotFoundError("Agent", command.agent, ErrorCode.AGENT_NOT_FOUND)
        message = command.message.strip() if command.message else None
        if command.approvals and not command.state:
            raise ValidationError(
                "Approvals answer a previous run: send its `state`.",
                [{"path": "state", "message": "required with approvals"}],
            )
        if not message and not command.approvals:
            raise ValidationError(
                "Send a `message`, or `approvals` for the pending tool calls.",
                [{"path": "message", "message": "required"}],
            )
        missing = [key for key in agent.required_context if not command.context.get(key)]
        if missing:
            raise DomainError(
                "validation",
                ErrorCode.AGENT_CONTEXT_MISSING,
                f"The agent needs context: {', '.join(missing)}.",
                {"missing": missing},
            )
        model = self._runner.resolve_model(command.model or agent.model)
        history = self._codec.decode(agent.name, command.state) if command.state else None
        return RunRequest(
            agent=agent,
            model=model,
            message=message,
            history=history,
            approvals=command.approvals,
            context=dict(command.context),
            instructions=command.instructions,
        )

    def _result(self, agent: str, outcome: RunOutcome) -> AgentResult:
        return AgentResult(outcome, self._codec.encode(agent, outcome.history))


class RunAgentHandler(_Base):
    async def handle(self, command: RunAgent) -> AgentResult:
        request = self._request(command)
        return self._result(request.agent.name, await self._runner.run(request))


class StreamAgentHandler(_Base):
    async def handle(self, command: StreamAgent) -> AsyncIterator[RunEvent | AgentResult]:
        request = self._request(command)
        return self._events(request)

    async def _events(self, request: RunRequest) -> AsyncIterator[RunEvent | AgentResult]:
        async for event in self._runner.stream(request):
            if isinstance(event, RunFinished):
                yield self._result(request.agent.name, event.outcome)
            else:
                yield event


class ListAgentsHandler:
    def __init__(self, agents: list[AgentDefinition]) -> None:
        self._agents = agents

    async def handle(self, _query: ListAgents) -> list[AgentDefinition]:
        return [replace(agent) for agent in self._agents]
