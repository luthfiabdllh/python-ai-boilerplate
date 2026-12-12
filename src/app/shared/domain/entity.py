"""Entity and aggregate root base classes (plain Python, no framework)."""

from app.shared.domain.events import DomainEvent


class Entity:
    """Identity-based equality: two entities are equal when their ids are."""

    def __init__(self, id: str) -> None:
        self.id = id

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and isinstance(other, Entity) and other.id == self.id

    def __hash__(self) -> int:
        return hash((type(self), self.id))


class AggregateRoot(Entity):
    """Consistency boundary that records domain events and carries a `version`.

    - `version` is the value loaded from storage; repositories update with
      `WHERE version = :version` and call `mark_persisted()` with the new one.
    - Events are drained with `pull_events()` by the repository after a
      successful write and handed to the `EventPublisher`.
    """

    def __init__(self, id: str, version: int = 0) -> None:
        super().__init__(id)
        self._version = version
        self._events: list[DomainEvent] = []

    @property
    def version(self) -> int:
        return self._version

    def mark_persisted(self, version: int) -> None:
        self._version = version

    def record_event(self, event: DomainEvent) -> None:
        self._events.append(event)

    @property
    def domain_events(self) -> tuple[DomainEvent, ...]:
        return tuple(self._events)

    def pull_events(self) -> list[DomainEvent]:
        events, self._events = self._events, []
        return events
