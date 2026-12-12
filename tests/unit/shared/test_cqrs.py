from dataclasses import dataclass

import pytest

from app.shared.application.cqrs import (
    Command,
    CommandBus,
    HandlerAlreadyRegisteredError,
    HandlerNotFoundError,
    Query,
    QueryBus,
)

pytestmark = pytest.mark.anyio


@dataclass(frozen=True)
class Add(Command[int]):
    a: int
    b: int


@dataclass(frozen=True)
class Echo(Query[str]):
    text: str


class AddHandler:
    async def handle(self, command: Add) -> int:
        return command.a + command.b


class EchoHandler:
    async def handle(self, query: Echo) -> str:
        return query.text


async def test_command_bus_dispatches_to_the_registered_handler() -> None:
    bus = CommandBus()
    bus.register(Add, AddHandler())
    assert await bus.execute(Add(2, 3)) == 5
    assert bus.handles(Add)


async def test_query_bus_dispatches_to_the_registered_handler() -> None:
    bus = QueryBus()
    bus.register(Echo, EchoHandler())
    assert await bus.execute(Echo("hi")) == "hi"


async def test_missing_handler_raises() -> None:
    with pytest.raises(HandlerNotFoundError, match="Echo"):
        await QueryBus().execute(Echo("hi"))


def test_one_handler_per_message_type() -> None:
    bus = CommandBus()
    bus.register(Add, AddHandler())
    with pytest.raises(HandlerAlreadyRegisteredError, match="Add"):
        bus.register(Add, AddHandler())
