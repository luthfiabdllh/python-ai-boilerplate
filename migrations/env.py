"""Alembic environment (async, asyncpg).

- One migration history for the whole app; each module owns a PostgreSQL
  schema (`rag`, …). Add a module's ORM `metadata` to `TARGET_METADATA` so
  `alembic revision --autogenerate` sees its tables.
- The URL is DATABASE_URL (`DatabaseSettings`); tests override it with
  `config.set_main_option("sqlalchemy.url", ...)`.
"""

import asyncio

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.core.database import DatabaseSettings
from app.modules.rag.infrastructure.orm import metadata as rag_metadata

TARGET_METADATA = [rag_metadata]
MODULE_SCHEMAS = {m.schema for m in TARGET_METADATA}

config = context.config


def _url() -> str:
    return config.get_main_option("sqlalchemy.url") or DatabaseSettings().async_url


def _include_name(name: str | None, type_: str, _parent: object) -> bool:
    # Autogenerate only looks at the modules' schemas, never at `public` or others.
    return name in MODULE_SCHEMAS if type_ == "schema" else True


def _configure(connection: Connection | None = None, **kwargs: object) -> None:
    context.configure(
        connection=connection,
        target_metadata=TARGET_METADATA,
        include_schemas=True,
        include_name=_include_name,
        compare_type=True,
        **kwargs,
    )


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    _configure(url=_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def _run(connection: Connection) -> None:
    _configure(connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    engine = async_engine_from_config(
        {"sqlalchemy.url": _url()}, prefix="sqlalchemy.", poolclass=pool.NullPool
    )
    async with engine.connect() as connection:
        await connection.run_sync(_run)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
