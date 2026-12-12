"""In-process CQRS: one command/query class + one handler per use case.

- Commands change state, queries read it. Both are frozen dataclasses whose
  generic parameter is the result type, so `await bus.execute(query)` is typed.
- Routes only dispatch through the buses. Modules call each other the same
  way, with the command/query classes defined in `app.shared.contracts`.
- Exactly one handler per message type, registered by the owning module.
"""

import time
from typing import Any, Protocol, cast

import structlog

log = structlog.get_logger(__name__)


class Command[TResult]:
    """Base for commands. Subclass as `@dataclass(frozen=True)`."""


class Query[TResult]:
    """Base for queries. Subclass as `@dataclass(frozen=True)`."""


class CommandHandler[TCommand: Command[Any], TResult](Protocol):
    async def handle(self, command: TCommand, /) -> TResult: ...


class QueryHandler[TQuery: Query[Any], TResult](Protocol):
    async def handle(self, query: TQuery, /) -> TResult: ...


class HandlerNotFoundError(LookupError):
    def __init__(self, message_type: type) -> None:
        super().__init__(f"No handler registered for {message_type.__qualname__}")


class HandlerAlreadyRegisteredError(ValueError):
    def __init__(self, message_type: type) -> None:
        super().__init__(f"A handler is already registered for {message_type.__qualname__}")


class _Bus[TMessage, THandler]:
    _kind: str

    def __init__(self) -> None:
        self._handlers: dict[type[Any], THandler] = {}

    def _register(self, message_type: type[Any], handler: THandler) -> None:
        if message_type in self._handlers:
            raise HandlerAlreadyRegisteredError(message_type)
        self._handlers[message_type] = handler

    def _handler_for(self, message: TMessage) -> THandler:
        handler = self._handlers.get(type(message))
        if handler is None:
            raise HandlerNotFoundError(type(message))
        return handler

    def handles(self, message_type: type[Any]) -> bool:
        return message_type in self._handlers


class CommandBus(_Bus[Command[Any], CommandHandler[Any, Any]]):
    def register[C: Command[Any]](
        self, command_type: type[C], handler: CommandHandler[C, Any]
    ) -> None:
        self._register(command_type, handler)

    async def execute[R](self, command: Command[R]) -> R:
        handler = self._handler_for(command)
        started = time.perf_counter()
        result = await handler.handle(command)
        log.debug("command_executed", command=type(command).__name__, duration_ms=_ms(started))
        return cast(R, result)


class QueryBus(_Bus[Query[Any], QueryHandler[Any, Any]]):
    def register[Q: Query[Any]](self, query_type: type[Q], handler: QueryHandler[Q, Any]) -> None:
        self._register(query_type, handler)

    async def execute[R](self, query: Query[R]) -> R:
        handler = self._handler_for(query)
        started = time.perf_counter()
        result = await handler.handle(query)
        log.debug("query_executed", query=type(query).__name__, duration_ms=_ms(started))
        return cast(R, result)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)
