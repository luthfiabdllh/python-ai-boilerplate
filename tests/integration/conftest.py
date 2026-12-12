"""Integration tests: real PostgreSQL + pgvector (`make test-int`).

DATABASE_URL_TEST points at a disposable database (compose `postgres-test`
on port 5433 by default). Migrations are applied once per session; tables
are emptied before every test.
"""

import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.database import DatabaseSettings

TEST_URL = os.environ.get("DATABASE_URL_TEST", "postgresql://app:app@localhost:5433/app_test")
ROOT = Path(__file__).resolve().parents[2]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if Path(str(item.fspath)).is_relative_to(Path(__file__).parent):
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def database_url() -> str:
    url = DatabaseSettings(_env_file=None, url=SecretStr(TEST_URL)).async_url
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")
    return url


@pytest.fixture(autouse=True)
def _database_env(database_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Modules build DatabaseSettings() from the environment, like in production.
    monkeypatch.setenv("DATABASE_URL", database_url)


@pytest.fixture(autouse=True)
async def _clean(database_url: str) -> None:
    engine = create_async_engine(database_url)
    async with engine.begin() as connection:
        await connection.execute(text("TRUNCATE rag.documents CASCADE"))
    await engine.dispose()
