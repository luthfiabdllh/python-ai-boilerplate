"""RAG module: documents → chunks + embeddings in PostgreSQL/pgvector, hybrid
search, and grounded answers with citations.

Composition root of the module. Pass `repository` (tests: the in-memory one),
`embedder` or `llm` to override the adapters.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.database import Database
from app.core.health import HealthStatus
from app.core.llm.catalog import LlmCatalog
from app.core.llm.embeddings import build_embedder
from app.core.llm.settings import LlmSettings
from app.core.logging import get_logger
from app.core.modules import ModuleContext
from app.modules.rag.application.commands import (
    AnswerQuestion,
    DeleteDocument,
    GetDocument,
    IngestDocument,
    ListDocuments,
    StreamAnswer,
)
from app.modules.rag.application.handlers import (
    AnswerQuestionHandler,
    DeleteDocumentHandler,
    GetDocumentHandler,
    IngestDocumentHandler,
    ListDocumentsHandler,
    RagPolicy,
    SearchKnowledgeHandler,
    StreamAnswerHandler,
)
from app.modules.rag.application.ports import DocumentRepository, Embedder
from app.modules.rag.domain.chunking import ChunkingOptions
from app.modules.rag.infrastructure.adapters import (
    NoopReranker,
    PydanticAiAnswerModel,
    PydanticAiEmbedder,
)
from app.modules.rag.infrastructure.sql_repository import SqlDocumentRepository
from app.modules.rag.presentation.router import router
from app.modules.rag.settings import RagSettings
from app.shared.contracts.rag import SearchKnowledge

log = get_logger(__name__)


class RagModule:
    name = "rag"

    def __init__(
        self,
        settings: RagSettings | None = None,
        *,
        llm: LlmCatalog | None = None,
        repository: DocumentRepository | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._repository = repository
        self._embedder = embedder

    def register(self, ctx: ModuleContext) -> None:
        settings = self._settings or RagSettings()
        llm = self._llm or LlmCatalog(LlmSettings())
        embedder = self._embedder or PydanticAiEmbedder(
            build_embedder(
                settings.embedding_model,
                dimensions=settings.embedding_dimensions,
                providers=llm.providers,
            ),
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            name=settings.embedding_model,
        )
        repository = self._repository
        if repository is None:
            database = ctx.container.database()
            repository = SqlDocumentRepository(database)
            ctx.add_lifespan(lambda: _verify_schema(database, settings.embedding_dimensions))
            ctx.add_health_check(
                "rag", lambda: _schema_health(database, settings.embedding_dimensions)
            )

        policy = RagPolicy(
            chunking=ChunkingOptions(settings.chunk_size, settings.chunk_overlap),
            max_document_chars=settings.max_document_chars,
            default_top_k=settings.default_top_k,
            max_top_k=settings.max_top_k,
            candidate_multiplier=settings.candidate_multiplier,
            min_similarity=settings.answer_min_similarity,
            no_answer_message=settings.no_answer_message,
            answer_max_output_tokens=settings.answer_max_output_tokens,
            max_history_messages=settings.max_history_messages,
        )
        events = ctx.container.event_bus
        search = SearchKnowledgeHandler(repository, embedder, NoopReranker(), policy)
        answers = PydanticAiAnswerModel(llm)

        commands, queries = ctx.container.command_bus, ctx.container.query_bus
        commands.register(
            IngestDocument, IngestDocumentHandler(repository, embedder, events, policy)
        )
        commands.register(DeleteDocument, DeleteDocumentHandler(repository, events))
        commands.register(AnswerQuestion, AnswerQuestionHandler(search, answers, policy))
        commands.register(StreamAnswer, StreamAnswerHandler(search, answers, policy))
        queries.register(GetDocument, GetDocumentHandler(repository))
        queries.register(ListDocuments, ListDocumentsHandler(repository))
        queries.register(SearchKnowledge, search)  # contract: other modules may call it

        ctx.include_router(router)


async def _embedding_column(database: Database) -> str | None:
    """`vector(1536)` for rag.chunks.embedding, or None when migrations have not run."""
    async with database.engine.connect() as connection:
        return (
            await connection.execute(
                text(
                    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                    "WHERE attrelid = to_regclass('rag.chunks') AND attname = 'embedding'"
                )
            )
        ).scalar_one_or_none()


@asynccontextmanager
async def _verify_schema(database: Database, dimensions: int) -> AsyncIterator[None]:
    try:
        column = await _embedding_column(database)
    except (OSError, SQLAlchemyError) as exc:
        # Unreachable database: start anyway, /health/ready reports it until it is back.
        log.error("rag_database_unreachable", error=f"{type(exc).__name__}: {exc}")
        yield
        return
    if column is None:
        log.error("rag_schema_missing", hint="run `make db-migrate` (alembic upgrade head)")
    elif column != f"vector({dimensions})":
        raise RuntimeError(
            f"rag.chunks.embedding is {column} but RAG_EMBEDDING_DIMENSIONS={dimensions}: "
            "add a migration for the new size and re-ingest, or fix the setting."
        )
    yield


async def _schema_health(database: Database, dimensions: int) -> HealthStatus:
    column = await _embedding_column(database)
    if column is None:
        return HealthStatus(up=False, details={"message": "migrations not applied"})
    return HealthStatus(up=column == f"vector({dimensions})", details={"embedding": column})
