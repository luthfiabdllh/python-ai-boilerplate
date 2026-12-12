from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

from app.core.config import Settings
from app.core.modules import ModuleFactory
from app.main import create_app


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def make_settings(**overrides: Any) -> Settings:
    """Settings for tests: never reads `.env`, only what the test passes."""
    values: dict[str, Any] = {
        "app_env": "test",
        "log_level": "WARNING",
        "metrics_port": 0,
        **overrides,
    }
    return Settings(_env_file=None, **values)


@asynccontextmanager
async def running_app(
    settings: Settings | None = None,
    modules: Mapping[str, ModuleFactory] | None = None,
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    """Boots the real app (lifespan included) and an in-process HTTP client."""
    app = create_app(settings or make_settings(), available_modules=modules or {})
    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client,
    ):
        yield app, client
