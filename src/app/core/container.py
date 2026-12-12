"""Composition root state: the app-wide objects every module wires into.

Built once per app in `create_app()`. Modules receive it through
`ModuleContext` and register handlers on the buses; routes reach it with the
dependencies in `app.core.http.deps`. No DI library: everything is built
explicitly, and tests override adapters by passing their own objects.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.core.config import Settings
from app.core.health import HealthRegistry, HealthStatus
from app.shared.application.cqrs import CommandBus, QueryBus
from app.shared.application.events import InProcessEventBus

if TYPE_CHECKING:  # SQLAlchemy is imported only when a module asks for the database
    from app.core.database import Database, DatabaseSettings


@dataclass
class Container:
    settings: Settings
    command_bus: CommandBus = field(default_factory=CommandBus)
    query_bus: QueryBus = field(default_factory=QueryBus)
    event_bus: InProcessEventBus = field(default_factory=InProcessEventBus)
    health: HealthRegistry = field(default_factory=HealthRegistry)
    _database: "Database | None" = field(default=None, repr=False)

    def database(self, settings: "DatabaseSettings | None" = None) -> "Database":
        """The shared database, created on first use (`settings` only then).

        Adds the `database` readiness check; `create_app()` disposes it on shutdown.
        """
        if self._database is None:
            from app.core.database import Database, DatabaseSettings

            database = Database(settings or DatabaseSettings())

            async def check() -> HealthStatus:
                await database.ping()
                return HealthStatus(up=True)

            self.health.add("database", check)
            self._database = database
        return self._database

    async def aclose(self) -> None:
        if self._database is not None:
            await self._database.dispose()
