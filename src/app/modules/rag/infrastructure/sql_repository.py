"""`DocumentRepository` on PostgreSQL + pgvector."""

import re
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, func, insert, literal_column, select, text, update
from sqlalchemy.engine import RowMapping
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import Database
from app.modules.rag.domain.document import Document, DocumentContent
from app.modules.rag.infrastructure.orm import FTS_CONFIG, chunks, documents
from app.shared.application.pagination import Page, PageRequest
from app.shared.contracts.rag import KnowledgeHit, Metadata
from app.shared.domain.errors import ConcurrencyError

_TERM = re.compile(r"\w+", re.UNICODE)
#: HNSW recall knob, and keep scanning past filtered-out rows (pgvector >= 0.8).
_SEARCH_SETTINGS = (
    "SET LOCAL hnsw.ef_search = 100",
    "SET LOCAL hnsw.iterative_scan = relaxed_order",
)


class SqlDocumentRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    # ── Documents ────────────────────────────────────────────────────────────
    async def get(self, namespace: str, external_id: str) -> Document | None:
        async with self._db.transaction() as session:
            row = (
                (
                    await session.execute(
                        select(documents).where(
                            documents.c.namespace == namespace,
                            documents.c.external_id == external_id,
                        )
                    )
                )
                .mappings()
                .first()
            )
        return _document(row) if row else None

    async def save(self, document: Document) -> None:
        values = {
            "title": document.content.title,
            "content_type": document.content.content_type,
            "metadata": document.content.metadata,
            "content_hash": document.content_hash,
            "chunk_count": document.chunk_count,
            "updated_at": document.updated_at,
        }
        try:
            async with self._db.transaction() as session:
                if document.version == 0:
                    await session.execute(
                        insert(documents).values(
                            id=document.id,
                            namespace=document.namespace,
                            external_id=document.external_id,
                            created_at=document.created_at,
                            version=1,
                            **values,
                        )
                    )
                else:
                    result = await session.execute(
                        update(documents)
                        .where(
                            documents.c.id == document.id, documents.c.version == document.version
                        )
                        .values(version=documents.c.version + 1, **values)
                    )
                    if result.rowcount == 0:  # type: ignore[attr-defined]
                        raise ConcurrencyError("Document", document.external_id)
                    await session.execute(delete(chunks).where(chunks.c.document_id == document.id))
                await self._insert_chunks(session, document)
        except IntegrityError as exc:  # concurrent first ingest of the same external id
            raise ConcurrencyError("Document", document.external_id) from exc
        document.mark_persisted(document.version + 1)

    async def _insert_chunks(self, session: AsyncSession, document: Document) -> None:
        if not document.chunks:
            return
        await session.execute(
            insert(chunks),
            [
                {
                    "id": chunk.id,
                    "document_id": document.id,
                    "namespace": document.namespace,
                    "ordinal": chunk.ordinal,
                    "heading": chunk.heading,
                    "content": chunk.content,
                    "tokens": chunk.tokens,
                    "embedding": list(chunk.embedding),
                }
                for chunk in document.chunks
            ],
        )

    async def delete(self, document: Document) -> None:
        async with self._db.transaction() as session:
            await session.execute(delete(documents).where(documents.c.id == document.id))

    async def list_page(self, namespace: str, page: PageRequest) -> Page[Document]:
        where = documents.c.namespace == namespace
        async with self._db.transaction() as session:
            total = (await session.execute(select(func.count()).where(where))).scalar_one()
            rows = (
                (
                    await session.execute(
                        select(documents)
                        .where(where)
                        .order_by(documents.c.updated_at.desc(), documents.c.id)
                        .limit(page.page_size)
                        .offset(page.offset)
                    )
                )
                .mappings()
                .all()
            )
        return Page([_document(row) for row in rows], total, page.page, page.page_size)

    # ── Search ───────────────────────────────────────────────────────────────
    async def vector_search(
        self, namespace: str, vector: Sequence[float], filter: Metadata, limit: int
    ) -> list[KnowledgeHit]:
        distance = chunks.c.embedding.cosine_distance(list(vector))
        query = (
            _hit_select(similarity=1 - distance)
            .where(*_scope(namespace, filter))
            .order_by(distance)
            .limit(limit)
        )
        return await self._search(query)

    async def keyword_search(
        self, namespace: str, text_query: str, vector: Sequence[float], filter: Metadata, limit: int
    ) -> list[KnowledgeHit]:
        terms = list(dict.fromkeys(term.lower() for term in _TERM.findall(text_query)))[:32]
        if not terms:
            return []
        # OR of the terms: ranking (ts_rank_cd) favours chunks matching more of them.
        ts_query = func.to_tsquery(
            literal_column(f"'{FTS_CONFIG}'::regconfig"), " | ".join(f"'{t}'" for t in terms)
        )
        similarity = 1 - chunks.c.embedding.cosine_distance(list(vector))
        query = (
            _hit_select(similarity=similarity)
            .where(*_scope(namespace, filter), chunks.c.tsv.op("@@")(ts_query))
            .order_by(func.ts_rank_cd(chunks.c.tsv, ts_query).desc())
            .limit(limit)
        )
        return await self._search(query)

    async def _search(self, query: Any) -> list[KnowledgeHit]:
        async with self._db.transaction() as session:
            for statement in _SEARCH_SETTINGS:
                await session.execute(text(statement))
            rows = (await session.execute(query)).mappings().all()
        return [
            KnowledgeHit(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                external_id=row["external_id"],
                title=row["title"],
                heading=row["heading"],
                content=row["content"],
                score=0.0,
                similarity=round(float(row["similarity"]), 6),
                metadata=row["metadata"],
            )
            for row in rows
        ]


def _hit_select(*, similarity: Any) -> Any:
    return select(
        chunks.c.id.label("chunk_id"),
        chunks.c.document_id,
        chunks.c.heading,
        chunks.c.content,
        documents.c.external_id,
        documents.c.title,
        documents.c.metadata,
        similarity.label("similarity"),
    ).join(documents, documents.c.id == chunks.c.document_id)


def _scope(namespace: str, filter: Metadata) -> list[Any]:
    conditions: list[Any] = [chunks.c.namespace == namespace]
    if filter:
        conditions.append(documents.c.metadata.contains(filter))
    return conditions


def _document(row: RowMapping) -> Document:
    return Document(
        id=row["id"],
        namespace=row["namespace"],
        external_id=row["external_id"],
        content=DocumentContent(row["title"], "", row["content_type"], row["metadata"]),
        content_hash=row["content_hash"],
        chunks=[],
        chunk_count=row["chunk_count"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        version=row["version"],
    )
