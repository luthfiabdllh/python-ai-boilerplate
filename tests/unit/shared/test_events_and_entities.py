from dataclasses import dataclass

import pytest

from app.shared.application.events import InProcessEventBus
from app.shared.domain.entity import AggregateRoot, Entity
from app.shared.domain.events import DomainEvent
from app.shared.utils.ids import is_uuid7, new_id

pytestmark = pytest.mark.anyio


@dataclass(frozen=True, kw_only=True)
class Renamed(DomainEvent):
    type = "things.thing-renamed"
    name: str


@dataclass(frozen=True, kw_only=True)
class Other(DomainEvent):
    type = "things.other"


class Thing(AggregateRoot):
    def rename(self, name: str) -> None:
        self.record_event(Renamed(aggregate_id=self.id, name=name))


async def test_subscribers_receive_their_event_type_only() -> None:
    bus = InProcessEventBus()
    seen: list[str] = []

    async def on_renamed(event: Renamed) -> None:
        seen.append(event.name)

    bus.subscribe(Renamed, on_renamed)
    await bus.publish([Renamed(aggregate_id="t1", name="a"), Other(aggregate_id="t1")])
    assert seen == ["a"]


async def test_a_failing_subscriber_does_not_stop_the_others() -> None:
    bus = InProcessEventBus()
    seen: list[str] = []

    async def broken(_event: Renamed) -> None:
        raise RuntimeError("boom")

    async def ok(event: Renamed) -> None:
        seen.append(event.name)

    bus.subscribe(Renamed, broken)
    bus.subscribe(Renamed, ok)
    await bus.publish([Renamed(aggregate_id="t1", name="a")])
    assert seen == ["a"]


def test_aggregate_records_and_drains_events() -> None:
    thing = Thing(new_id())
    thing.rename("x")
    assert [type(e) for e in thing.domain_events] == [Renamed]
    assert len(thing.pull_events()) == 1
    assert thing.pull_events() == []


def test_entities_compare_by_type_and_id() -> None:
    assert Entity("1") == Entity("1")
    assert Entity("1") != Entity("2")
    assert Thing("1") != Entity("1")
    assert len({Entity("1"), Entity("1")}) == 1


def test_event_defaults() -> None:
    event = Other(aggregate_id="t1")
    assert is_uuid7(event.event_id)
    assert event.occurred_at.tzinfo is not None


def test_new_id_is_uuid7_and_monotonic() -> None:
    ids = [new_id() for _ in range(5000)]
    assert all(is_uuid7(value) for value in ids)
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)
