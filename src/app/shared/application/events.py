"""Event publishing port and its in-process implementation.

Handlers depend on `EventPublisher`, never on `InProcessEventBus`, so a
transactional outbox (as in nest-boilerplate) can replace it later without
touching them.

Delivery is in-process and at most once: subscribers run after `publish()`,
sequentially, in registration order. A failing subscriber is logged and does
not affect the publisher or the other subscribers. Use it for reactions that
may be lost on a crash (cache invalidation, metrics, notifications); do
security- or consistency-critical work synchronously through the CommandBus.
"""

from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

import structlog

from app.shared.domain.events import DomainEvent

log = structlog.get_logger(__name__)

type EventSubscriber[E: DomainEvent] = Callable[[E], Awaitable[None]]


class EventPublisher(Protocol):
    async def publish(self, events: Sequence[DomainEvent], /) -> None: ...


class InProcessEventBus:
    def __init__(self) -> None:
        self._subscribers: defaultdict[type[DomainEvent], list[EventSubscriber[Any]]] = defaultdict(
            list
        )

    def subscribe[E: DomainEvent](
        self, event_type: type[E], subscriber: EventSubscriber[E]
    ) -> None:
        self._subscribers[event_type].append(subscriber)

    async def publish(self, events: Sequence[DomainEvent], /) -> None:
        for event in events:
            for subscriber in self._subscribers.get(type(event), ()):
                try:
                    await subscriber(event)
                except Exception:
                    log.exception(
                        "event_subscriber_failed",
                        event_type=event.type,
                        event_id=event.event_id,
                        subscriber=getattr(subscriber, "__qualname__", repr(subscriber)),
                    )
