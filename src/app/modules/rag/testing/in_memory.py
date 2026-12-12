"""In-memory `DocumentRepository` for unit/API tests (no database).

Same contract as `SqlDocumentRepository`: cosine similarity for the vector
ranking, term overlap for the keyword ranking, JSON containment for filters.
The SQL adapter itself is covered by the integration tests.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.modules.rag.domain.document import Chunk, Document
from app.shared.application.pagination import Page, PageRequest
from app.shared.contracts.rag import KnowledgeHit, Metadata
from app.shared.domain.errors import ConcurrencyError

_TERM = re.compile(r"\w+", re.UNICODE)


@dataclass
class _Stored:
    document: Document
    chunks: list[Chunk]


class InMemoryDocumentRepository:
    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], _Stored] = {}
        self.saves = 0

    async def get(self, namespace: str, external_id: str) -> Document | None:
        stored = self._rows.get((namespace, external_id))
        if stored is None:
            return None
        d = stored.document
        return Document(
            id=d.id,
            namespace=d.namespace,
            external_id=d.external_id,
            content=d.content,
            content_hash=d.content_hash,
            chunks=[],
            chunk_count=d.chunk_count,
            created_at=d.created_at,
            updated_at=d.updated_at,
            version=d.version,
        )

    async def save(self, document: Document) -> None:
        key = (document.namespace, document.external_id)
        current = self._rows.get(key)
        if (current.document.version if current else 0) != document.version:
            raise ConcurrencyError("Document", document.external_id)
        document.mark_persisted(document.version + 1)
        self._rows[key] = _Stored(document, list(document.chunks))
        self.saves += 1

    async def delete(self, document: Document) -> None:
        self._rows.pop((document.namespace, document.external_id), None)

    async def list_page(self, namespace: str, page: PageRequest) -> Page[Document]:
        items = sorted(
            (s.document for s in self._rows.values() if s.document.namespace == namespace),
            key=lambda d: d.updated_at,
            reverse=True,
        )
        window = items[page.offset : page.offset + page.page_size]
        return Page(window, len(items), page.page, page.page_size)

    async def vector_search(
        self, namespace: str, vector: Sequence[float], filter: Metadata, limit: int
    ) -> list[KnowledgeHit]:
        hits = [self._hit(s, c, vector) for s, c in self._scope(namespace, filter)]
        return sorted(hits, key=lambda h: h.similarity, reverse=True)[:limit]

    async def keyword_search(
        self, namespace: str, text: str, vector: Sequence[float], filter: Metadata, limit: int
    ) -> list[KnowledgeHit]:
        terms = {t.lower() for t in _TERM.findall(text)}
        scored = []
        for stored, chunk in self._scope(namespace, filter):
            words = {t.lower() for t in _TERM.findall(f"{chunk.heading or ''} {chunk.content}")}
            if overlap := len(terms & words):
                scored.append((overlap, self._hit(stored, chunk, vector)))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [hit for _, hit in scored[:limit]]

    def _scope(self, namespace: str, filter: Metadata) -> list[tuple[_Stored, Chunk]]:
        return [
            (stored, chunk)
            for stored in self._rows.values()
            if stored.document.namespace == namespace
            and all(stored.document.content.metadata.get(k) == v for k, v in filter.items())
            for chunk in stored.chunks
        ]

    @staticmethod
    def _hit(stored: _Stored, chunk: Chunk, vector: Sequence[float]) -> KnowledgeHit:
        d = stored.document
        return KnowledgeHit(
            chunk_id=chunk.id,
            document_id=d.id,
            external_id=d.external_id,
            title=d.content.title,
            heading=chunk.heading,
            content=chunk.content,
            score=0.0,
            similarity=round(_cosine(chunk.embedding, vector), 6),
            metadata=d.content.metadata,
        )


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
