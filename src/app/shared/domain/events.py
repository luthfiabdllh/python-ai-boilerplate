"""Domain events: something that happened, published after the change succeeded.

Subclass as a frozen dataclass and set `type` to `<module>.<event>` in
kebab-case (e.g. `rag.document-ingested`). Events other modules consume are
contracts: define them in `app.shared.contracts.<module>` with plain fields
only, never domain objects.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import ClassVar

from app.shared.utils.ids import new_id


@dataclass(frozen=True, kw_only=True)
class DomainEvent:
    type: ClassVar[str]

    aggregate_id: str
    event_id: str = field(default_factory=new_id)
    occurred_at: datetime = field(default_factory=lambda: datetime.now(UTC))
