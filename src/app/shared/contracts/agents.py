"""Contracts of the `agents` module: events other modules may react to."""

from dataclasses import dataclass

from app.shared.domain.events import DomainEvent


@dataclass(frozen=True, kw_only=True)
class NotificationRequested(DomainEvent):
    """An agent asked to notify someone, and a human approved the tool call.

    The template only publishes it; subscribe in the module that actually
    delivers notifications (email, chat, webhook…). `aggregate_id` is the
    tool call id, usable as an idempotency key.
    """

    type = "agents.notification-requested"
    agent: str
    channel: str
    message: str
    context: dict[str, str]
