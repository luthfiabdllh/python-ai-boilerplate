from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI
from pydantic_ai.models import Model

from app.core.llm.catalog import LlmCatalog
from app.core.llm.settings import LlmSettings
from app.core.modules import AppModule
from app.modules.rag.module import RagModule
from app.modules.rag.settings import RagSettings
from app.modules.rag.testing.in_memory import InMemoryDocumentRepository
from tests.conftest import make_settings, running_app

GUIDE = """# Billing

Invoices are sent on the first day of every month by email.

## Refunds

Refunds are processed within 14 days after approval by the finance team.

# Shipping

Orders ship from the Jakarta warehouse within two business days.
"""


def rag_settings(**overrides: Any) -> RagSettings:
    values: dict[str, Any] = {
        "min_similarity": 0.1,
        "chunk_size": 60,
        "chunk_overlap": 10,
        **overrides,
    }
    return RagSettings(_env_file=None, **values)


def rag_module(
    *,
    repository: Any | None = None,
    model: Model | None = None,
    **settings: Any,
) -> RagModule:
    llm = LlmCatalog(
        LlmSettings(_env_file=None, models={"default": "mock:echo"}),
        overrides={"default": model} if model else None,
    )
    return RagModule(
        rag_settings(**settings),
        llm=llm,
        repository=repository if repository is not None else InMemoryDocumentRepository(),
    )


@asynccontextmanager
async def rag_app(
    module: AppModule | None = None, **app_settings: Any
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    module = module or rag_module()
    settings = make_settings(modules=["rag"], **app_settings)
    async with running_app(settings, {"rag": lambda: module}) as app:
        yield app


def doc(external_id: str = "guide", content: str = GUIDE, **extra: Any) -> dict[str, Any]:
    return {
        "namespace": "acme",
        "externalId": external_id,
        "title": "Customer guide",
        "content": content,
        **extra,
    }
