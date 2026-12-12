"""The rag module end to end against PostgreSQL + pgvector."""

from typing import Any

import pytest
from asgi_lifespan import LifespanManager
from pydantic import SecretStr
from sqlalchemy import text

from app.core.database import Database, DatabaseSettings
from app.core.llm.catalog import LlmCatalog
from app.core.llm.settings import LlmSettings
from app.main import create_app
from app.modules.rag.domain.document import DocumentContent
from app.modules.rag.infrastructure.sql_repository import SqlDocumentRepository
from app.modules.rag.module import RagModule
from app.modules.rag.settings import RagSettings
from app.shared.domain.errors import ConcurrencyError
from tests.conftest import make_settings
from tests.modules.rag.conftest import doc, rag_app

pytestmark = pytest.mark.anyio


def sql_module(**settings: Any) -> RagModule:
    """The real module: SQL repository, mock (hashing) embeddings, mock LLM."""
    values: dict[str, Any] = {
        "min_similarity": 0.1,
        "chunk_size": 60,
        "chunk_overlap": 10,
        **settings,
    }
    return RagModule(
        RagSettings(_env_file=None, **values),
        llm=LlmCatalog(LlmSettings(_env_file=None, models={"default": "mock:echo"})),
    )


async def count(database_url: str, table: str) -> int:
    database = Database(DatabaseSettings(_env_file=None, url=SecretStr(database_url)))
    async with database.transaction() as session:
        result = (await session.execute(text(f"SELECT count(*) FROM rag.{table}"))).scalar_one()  # noqa: S608
    await database.dispose()
    return int(result)


async def test_ingest_upsert_and_delete(database_url: str) -> None:
    async with rag_app(sql_module()) as (_app, client):
        created = (await client.post("/v1/rag/documents", json=doc())).json()["data"]
        chunks_before = await count(database_url, "chunks")
        unchanged = (await client.post("/v1/rag/documents", json=doc())).json()["data"]
        updated = (
            await client.post("/v1/rag/documents", json=doc(content="# Only\n\nOne section."))
        ).json()["data"]
        chunks_after = await count(database_url, "chunks")
        listed = (await client.get("/v1/rag/documents", params={"namespace": "acme"})).json()
        deleted = await client.delete("/v1/rag/documents/guide", params={"namespace": "acme"})

    assert created["status"] == "created"
    assert chunks_before == created["document"]["chunkCount"] >= 3
    assert unchanged["status"] == "unchanged"
    assert updated["status"] == "updated"
    assert updated["document"]["version"] == 2
    assert chunks_after == 1  # old chunks replaced, not appended
    assert listed["meta"]["total"] == 1
    assert deleted.status_code == 204
    assert await count(database_url, "chunks") == 0  # cascade


async def test_hybrid_search_ranks_semantic_and_keyword_matches() -> None:
    code_doc = doc("codes", content="# Error codes\n\nINV-2024-77 means the invoice was voided.")
    async with rag_app(sql_module()) as (_app, client):
        await client.post("/v1/rag/documents", json=doc())
        await client.post("/v1/rag/documents", json=code_doc)
        semantic = await client.post(
            "/v1/rag/search",
            json={"namespace": "acme", "query": "how long do refunds take", "topK": 3},
        )
        exact = await client.post(
            "/v1/rag/search", json={"namespace": "acme", "query": "INV-2024-77", "topK": 1}
        )

    hits = semantic.json()["data"]
    assert hits[0]["heading"] == "Billing > Refunds"
    assert exact.json()["data"][0]["externalId"] == "codes"
    assert -1 <= hits[0]["similarity"] <= 1


async def test_search_is_isolated_by_namespace_and_filtered_by_metadata() -> None:
    async with rag_app(sql_module()) as (_app, client):
        await client.post(
            "/v1/rag/documents", json=doc("en", metadata={"lang": "en", "tags": ["faq"]})
        )
        await client.post("/v1/rag/documents", json=doc("id", metadata={"lang": "id"}))
        await client.post("/v1/rag/documents", json={**doc("x"), "namespace": "other"})
        by_lang = await client.post(
            "/v1/rag/search",
            json={"namespace": "acme", "query": "refunds", "filter": {"lang": "id"}},
        )
        by_tag = await client.post(
            "/v1/rag/search",
            json={"namespace": "acme", "query": "refunds", "filter": {"tags": ["faq"]}},
        )
        other = await client.post("/v1/rag/search", json={"namespace": "other", "query": "refunds"})

    assert {h["externalId"] for h in by_lang.json()["data"]} == {"id"}
    assert {h["externalId"] for h in by_tag.json()["data"]} == {"en"}
    assert {h["externalId"] for h in other.json()["data"]} == {"x"}


async def test_answer_with_citations_from_the_database() -> None:
    async with rag_app(sql_module()) as (_app, client):
        await client.post("/v1/rag/documents", json=doc())
        response = await client.post(
            "/v1/rag/answer", json={"namespace": "acme", "question": "refunds?"}
        )
    data = response.json()["data"]
    assert data["grounded"] is True
    assert data["sources"]
    assert data["citations"]  # mock:echo repeats the numbered sources


async def test_stale_versions_are_rejected(database_url: str) -> None:
    async with rag_app(sql_module()) as (_app, client):
        await client.post("/v1/rag/documents", json=doc())

    database = Database(DatabaseSettings(_env_file=None, url=SecretStr(database_url)))
    repository = SqlDocumentRepository(database)
    first = await repository.get("acme", "guide")
    second = await repository.get("acme", "guide")
    assert first is not None
    assert second is not None
    first.replace(DocumentContent("A", "a", "text"), [])
    second.replace(DocumentContent("B", "b", "text"), [])
    await repository.save(first)
    with pytest.raises(ConcurrencyError):
        await repository.save(second)
    await database.dispose()


async def test_readiness_checks_database_and_schema() -> None:
    async with rag_app(sql_module()) as (_app, client):
        response = await client.get("/health/ready")
    assert response.status_code == 200
    assert response.json()["info"] == {
        "database": {"status": "up"},
        "rag": {"status": "up", "embedding": "vector(1536)"},
    }


async def test_startup_fails_when_dimensions_do_not_match_the_column() -> None:
    module = sql_module(embedding_dimensions=768)
    app = create_app(make_settings(modules=["rag"]), available_modules={"rag": lambda: module})
    with pytest.raises(RuntimeError, match=r"vector\(1536\) but RAG_EMBEDDING_DIMENSIONS=768"):
        async with LifespanManager(app):
            pass


async def test_starts_without_a_database_and_reports_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@127.0.0.1:1/nowhere")
    async with rag_app(sql_module()) as (_app, client):
        ready = await client.get("/health/ready")
    assert ready.status_code == 503
    assert ready.json()["error"]["database"]["status"] == "down"
