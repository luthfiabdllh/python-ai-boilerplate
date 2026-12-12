"""Human decisions on tool calls that wait for approval."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Approval:
    tool_call_id: str
    approved: bool
    #: Shown to the model when denied ("The manager declined: budget frozen").
    reason: str | None = None


@dataclass(frozen=True)
class PendingApproval:
    tool_call_id: str
    tool: str
    args: dict[str, object]
