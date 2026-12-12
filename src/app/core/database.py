"""PostgreSQL access (SQLAlchemy 2 async + asyncpg), shared by modules that store data.

- Created lazily by `Container.database()` the first time a module asks for
  it: a deployment without such modules needs no database at all.
- Each module owns one PostgreSQL schema (`rag`, …) and its own ORM
  `MetaData`; no foreign keys or joins across schemas.
- Migrations: Alembic (`migrations/`, `make db-migrate`), never at app startup.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from pydantic import Field, SecretStr
from pydantic_settings import SettingsConfigDict
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import ModuleSettings


class DatabaseSettings(ModuleSettings):
    model_config = SettingsConfigDict(
        env_prefix="DATABASE_", env_file=".env", extra="ignore", frozen=True
    )

    #: postgresql+asyncpg://user:password@host:5432/db (`postgresql://` is accepted too).
    url: SecretStr = SecretStr("postgresql+asyncpg://app:app@localhost:5432/app")
    pool_size: int = Field(default=5, ge=1)
    max_overflow: int = Field(default=5, ge=0)
    #: Fail fast instead of queueing forever when the pool is exhausted.
    pool_timeout_seconds: float = Field(default=10, gt=0)
    #: Upper bound for one statement, enforced by PostgreSQL.
    statement_timeout_ms: int = Field(default=30_000, ge=0)
    echo: bool = False

    @property
    def async_url(self) -> str:
        url = self.url.get_secret_value()
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+asyncpg://" + url.removeprefix(prefix)
        return url


class Database:
    def __init__(self, settings: DatabaseSettings) -> None:
        self.settings = settings
        self.engine: AsyncEngine = create_async_engine(
            settings.async_url,
            pool_size=settings.pool_size,
            max_overflow=settings.max_overflow,
            pool_timeout=settings.pool_timeout_seconds,
            pool_pre_ping=True,
            echo=settings.echo,
            connect_args={
                "server_settings": {"statement_timeout": str(settings.statement_timeout_ms)}
            },
        )
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncSession]:
        """A session in a transaction: committed on success, rolled back on error."""
        async with self.sessions() as session, session.begin():
            yield session

    async def ping(self) -> None:
        async with self.engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

    async def dispose(self) -> None:
        await self.engine.dispose()
