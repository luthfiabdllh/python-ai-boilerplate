"""What the agent use cases need from an agent framework."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from app.modules.agents.application.definitions import AgentDefinition
from app.modules.agents.domain.approval import Approval, PendingApproval


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    tool_calls: int = 0


@dataclass(frozen=True)
class RunRequest:
    agent: AgentDefinition
    model: str
    #: The new user message; None when only answering pending approvals.
    message: str | None
    #: Serialized history from the previous turn (already verified), or None.
    history: bytes | None
    approvals: Sequence[Approval]
    context: Mapping[str, str]
    instructions: str | None


@dataclass(frozen=True)
class RunOutcome:
    status: Literal["completed", "awaiting_approval"]
    output: str
    pending_approvals: list[PendingApproval]
    #: The full history after this run, to hand back to the caller (signed).
    history: bytes
    model: str
    usage: Usage


# ── Stream events ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RunStarted:
    model: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCalled:
    tool_call_id: str
    tool: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolReturned:
    tool_call_id: str
    tool: str
    #: The tool result as the model saw it (may be shortened for the stream).
    content: str
    #: False when the tool failed or asked the model to retry.
    ok: bool


@dataclass(frozen=True)
class RunFinished:
    outcome: RunOutcome


type RunEvent = RunStarted | TextDelta | ToolCalled | ToolReturned | RunFinished


class AgentRunner(Protocol):
    def resolve_model(self, alias: str | None) -> str: ...

    async def run(self, request: RunRequest) -> RunOutcome: ...

    def stream(self, request: RunRequest) -> AsyncIterator[RunEvent]:
        """Started, then deltas and tool events, then Finished last."""
        ...
