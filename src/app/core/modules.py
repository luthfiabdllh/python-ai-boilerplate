"""Module system: how a bounded context plugs into the app.

A module is a package `app.modules.<name>` exposing an `AppModule` from its
`module.py`. `register()` runs once at app creation and wires everything the
module owns — adapters, bus handlers, event subscribers, routes, health
checks, startup/shutdown — through `ModuleContext`. Nothing else in the app
knows the module's internals, which is what keeps it removable and
extractable.

Modules are enabled with `MODULES=a,b` and imported lazily, so a disabled
module's dependencies (e.g. onnxruntime) are never loaded.
"""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Protocol

from fastapi import APIRouter

from app.core.container import Container
from app.core.health import HealthCheck

type Lifespan = Callable[[], AbstractAsyncContextManager[object]]


class AppModule(Protocol):
    name: str

    def register(self, ctx: "ModuleContext") -> None: ...


type ModuleFactory = Callable[[], AppModule]


@dataclass
class ModuleContext:
    container: Container
    api_router: APIRouter
    lifespans: list[Lifespan] = field(default_factory=list)

    def include_router(self, router: APIRouter) -> None:
        """Mount under `/v1` (API key required)."""
        self.api_router.include_router(router)

    def add_lifespan(self, lifespan: Lifespan) -> None:
        """Async context manager entered at startup (in module order), exited at shutdown."""
        self.lifespans.append(lifespan)

    def add_health_check(self, name: str, check: HealthCheck) -> None:
        self.container.health.add(name, check)


class UnknownModuleError(ValueError):
    def __init__(self, unknown: Sequence[str], available: Sequence[str]) -> None:
        super().__init__(
            f"MODULES contains unknown module(s): {', '.join(unknown)}. "
            f"Available: {', '.join(available) or '(none)'}"
        )


class MissingExtraError(RuntimeError):
    def __init__(self, module: str, missing: str | None) -> None:
        super().__init__(
            f"Module '{module}' is enabled but its dependencies are not installed "
            f"(missing: {missing}). Install the '{module}' extra: `uv sync --extra {module}`, "
            f"or build the image with `--build-arg EXTRAS=...,{module}`."
        )


def resolve_modules(
    enabled: Sequence[str], available: Mapping[str, ModuleFactory]
) -> list[AppModule]:
    unknown = [name for name in enabled if name not in available]
    if unknown:
        raise UnknownModuleError(unknown, sorted(available))
    modules = []
    for name in enabled:
        try:
            modules.append(available[name]())
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] == "app":
                raise
            raise MissingExtraError(name, exc.name) from exc
    return modules
