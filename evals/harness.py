"""Runs evals against the real HTTP API, in process, like a caller would.

Models come from your environment (`.env`: LLM_MODELS, RAG_EMBEDDING_MODEL,
provider keys). `smoke=True` forces mock models: it proves the evals run,
not that the answers are good.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx

from app.core.config import Settings
from app.core.llm.catalog import LlmCatalog
from app.core.llm.settings import LlmSettings
from app.main import create_app
from app.modules.chat.module import ChatModule
from app.modules.rag.module import RagModule
from app.modules.rag.settings import RagSettings
from app.modules.rag.testing.in_memory import InMemoryDocumentRepository


@asynccontextmanager
async def api(*, smoke: bool) -> AsyncIterator[httpx.AsyncClient]:
    if smoke:
        llm = LlmCatalog(LlmSettings(_env_file=None, models={"default": "mock:echo"}))
        rag_settings = RagSettings(_env_file=None, embedding_model="mock:hash")
    else:
        llm = LlmCatalog(LlmSettings())
        rag_settings = RagSettings()
    # Evals measure answers, not storage: an in-memory knowledge base per run.
    modules: dict[str, Any] = {
        "chat": lambda: ChatModule(llm=llm),
        "rag": lambda: RagModule(rag_settings, llm=llm, repository=InMemoryDocumentRepository()),
    }
    settings = Settings(
        _env_file=None, app_env="test", modules=list(modules), log_level="WARNING", metrics_port=0
    )
    app = create_app(settings, available_modules=modules)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://evals", timeout=120
        ) as client,
    ):
        yield client


async def data(response: httpx.Response) -> Any:
    body = response.json()
    if not body.get("success"):
        raise RuntimeError(f"{response.status_code}: {body.get('error')}")
    return body["data"]
