"""Composition root state: the app-wide objects every module wires into.

Built once per app in `create_app()`. Modules receive it through
`ModuleContext` and register handlers on the buses; routes reach it with the
dependencies in `app.core.http.deps`. No DI library: everything is built
explicitly, and tests override adapters by passing their own objects.
"""

from dataclasses import dataclass, field

from app.core.config import Settings
from app.core.health import HealthRegistry
from app.shared.application.cqrs import CommandBus, QueryBus
from app.shared.application.events import InProcessEventBus


@dataclass
class Container:
    settings: Settings
    command_bus: CommandBus = field(default_factory=CommandBus)
    query_bus: QueryBus = field(default_factory=QueryBus)
    event_bus: InProcessEventBus = field(default_factory=InProcessEventBus)
    health: HealthRegistry = field(default_factory=HealthRegistry)
