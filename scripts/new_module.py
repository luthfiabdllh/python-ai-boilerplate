"""Scaffolds a module: `make new-module name=billing`.

Creates `src/app/modules/<name>/` with every layer wired (one query + handler
+ route + health check), its settings, a contract file, an API test, and
registers it at the `# generator:` markers (module table, error codes,
.env.example). Enable it with `MODULES=...,<name>` and build from there.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "src/app/modules"
NAME = re.compile(r"^[a-z][a-z0-9_]{1,30}$")
RESERVED = {"core", "shared", "modules", "main", "app", "test", "tests"}

FILES: dict[str, str] = {
    "src/app/modules/__name__/__init__.py": '''"""__Title__ module."""
''',
    "src/app/modules/__name__/settings.py": '''"""__Title__ module configuration (`__NAME___*`)."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from app.core.config import ModuleSettings


class __Pascal__Settings(ModuleSettings):
    model_config = SettingsConfigDict(
        env_prefix="__NAME___", env_file=".env", extra="ignore", frozen=True
    )

    #: Example setting: replace with the module's own configuration.
    greeting: str = Field(default="__name__ is ready")
''',
    "src/app/modules/__name__/domain/__init__.py": '''"""Domain: entities, value objects, domain errors, repository ports.

Plain Python only: no FastAPI, Pydantic, SQLAlchemy or `app.core` here.
"""
''',
    "src/app/modules/__name__/application/__init__.py": "",
    "src/app/modules/__name__/application/queries.py": """from dataclasses import dataclass

from app.shared.application.cqrs import Query


@dataclass(frozen=True)
class __Pascal__Info:
    module: str
    message: str


@dataclass(frozen=True)
class Get__Pascal__Info(Query[__Pascal__Info]):
    pass
""",
    "src/app/modules/__name__/application/handlers.py": """from app.modules.__name__.application.queries import Get__Pascal__Info, __Pascal__Info


class Get__Pascal__InfoHandler:
    def __init__(self, greeting: str) -> None:
        self._greeting = greeting

    async def handle(self, _query: Get__Pascal__Info) -> __Pascal__Info:
        return __Pascal__Info(module="__name__", message=self._greeting)
""",
    "src/app/modules/__name__/infrastructure/__init__.py": '''"""Adapters: repositories (SQLAlchemy, the module's own schema), API clients, …"""
''',
    "src/app/modules/__name__/presentation/__init__.py": "",
    "src/app/modules/__name__/presentation/router.py": '''"""Routes: they only translate HTTP <-> commands/queries on the buses."""

from fastapi import APIRouter

from app.core.http.deps import QueryBusDep
from app.core.http.envelope import ApiModel, ApiResponse, ok
from app.modules.__name__.application.queries import Get__Pascal__Info

router = APIRouter(prefix="/__kebab__", tags=["__kebab__"])


class __Pascal__InfoOut(ApiModel):
    module: str
    message: str


@router.get("/info", summary="__Title__ module status")
async def info(queries: QueryBusDep) -> ApiResponse[__Pascal__InfoOut]:
    result = await queries.execute(Get__Pascal__Info())
    return ok(__Pascal__InfoOut(module=result.module, message=result.message))
''',
    "src/app/modules/__name__/module.py": '''"""Composition root of the module: adapters, handlers, routes, health."""

from app.core.health import HealthStatus
from app.core.modules import ModuleContext
from app.modules.__name__.application.handlers import Get__Pascal__InfoHandler
from app.modules.__name__.application.queries import Get__Pascal__Info
from app.modules.__name__.presentation.router import router
from app.modules.__name__.settings import __Pascal__Settings


class __Pascal__Module:
    name = "__name__"

    def __init__(self, settings: __Pascal__Settings | None = None) -> None:
        self._settings = settings

    def register(self, ctx: ModuleContext) -> None:
        settings = self._settings or __Pascal__Settings()
        ctx.container.query_bus.register(
            Get__Pascal__Info, Get__Pascal__InfoHandler(settings.greeting)
        )
        ctx.include_router(router)

        async def health() -> HealthStatus:
            return HealthStatus(up=True)

        ctx.add_health_check("__name__", health)
''',
    "src/app/shared/contracts/__name__.py": '''"""Contracts of the `__name__` module: commands/queries other modules may
dispatch and events they may subscribe to. Plain frozen dataclasses only."""
''',
    "tests/modules/__name__/__init__.py": "",
    "tests/modules/__name__/test___name___api.py": """import pytest

from app.modules.__name__.module import __Pascal__Module
from app.modules.__name__.settings import __Pascal__Settings
from tests.conftest import make_settings, running_app

pytestmark = pytest.mark.anyio


async def test_info() -> None:
    module = __Pascal__Module(__Pascal__Settings(_env_file=None, greeting="hello"))
    settings = make_settings(modules=["__name__"])
    async with running_app(settings, {"__name__": lambda: module}) as (_app, client):
        response = await client.get("/v1/__kebab__/info")
        ready = await client.get("/health/ready")
    assert response.json() == {"success": True, "data": {"module": "__name__", "message": "hello"}}
    assert ready.json()["info"]["__name__"] == {"status": "up"}
""",
}

FACTORY = """def ___name__() -> AppModule:
    from app.modules.__name__.module import __Pascal__Module

    return __Pascal__Module()


# generator:factories"""

ERROR_CODES = """    # ── __name__ __RULE__
    __NAME___NOT_FOUND = "__NAME___NOT_FOUND"
    # generator:error-codes"""

ENV = """# ── Module: __name__ __RULE__
__NAME___GREETING=

# generator:env"""


def render(text: str, name: str) -> str:
    pascal = "".join(part.capitalize() for part in name.split("_"))
    rule = "─" * max(3, 70 - len(name))  # section comments stay within the line limit
    return (
        text.replace("__RULE__", rule)
        .replace("__Pascal__", pascal)
        .replace("__Title__", name.replace("_", " ").capitalize())
        .replace("__NAME__", name.upper())
        .replace("__kebab__", name.replace("_", "-"))
        .replace("__name__", name)
    )


def insert(path: Path, marker: str, snippet: str) -> None:
    text = path.read_text()
    line = next((line for line in text.splitlines() if marker in line), None)
    if line is None:
        sys.exit(f"marker '{marker}' not found in {path.relative_to(ROOT)}")
    path.write_text(text.replace(line, snippet, 1))


def main(name: str) -> None:
    if not NAME.fullmatch(name) or name in RESERVED:
        sys.exit(f"invalid module name '{name}': use snake_case, e.g. billing or user_profiles")
    if (MODULES / name).exists():
        sys.exit(f"module '{name}' already exists")

    created: list[Path] = []
    for relative, content in FILES.items():
        path = ROOT / render(relative, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(content, name))
        created.append(path)
        print(f"created  {path.relative_to(ROOT)}")

    registry = MODULES / "__init__.py"
    errors = ROOT / "src/app/shared/errors.py"
    noqa = "  # noqa: ERA001"
    insert(registry, "# generator:factories", render(FACTORY, name) + noqa)
    insert(
        registry,
        "    # generator:modules",
        f'    "{name}": _{name},\n    # generator:modules{noqa}',
    )
    insert(errors, "    # generator:error-codes", render(ERROR_CODES, name) + noqa)
    insert(ROOT / ".env.example", "# generator:env", render(ENV, name))
    for path in (registry, errors, ROOT / ".env.example"):
        print(f"updated  {path.relative_to(ROOT)}")

    # Line lengths depend on the module name: let ruff sort imports and wrap lines.
    python_files = [str(p) for p in [*created, registry, errors] if p.suffix == ".py"]
    for args in (["format"], ["check", "--fix", "--quiet"], ["format"]):
        # check=False: anything left is reported by `make check`; never stop half-way.
        command = [sys.executable, "-m", "ruff", *args, *python_files]
        subprocess.run(command, check=False, cwd=ROOT)  # noqa: S603

    print(
        f"\nNext: MODULES=...,{name} in .env, then `make check`.\n"
        f"Storing data? Add infrastructure/orm.py (schema '{name}'), add its metadata to\n"
        f'migrations/env.py TARGET_METADATA, then `make db-revision m="{name} schema"`.\n'
        "Extra dependencies? Add an extra in pyproject.toml [project.optional-dependencies]."
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/new_module.py <snake_case_name>")
    main(sys.argv[1])
