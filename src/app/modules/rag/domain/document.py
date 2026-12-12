"""A document in a namespace's knowledge base, and its chunks.

The caller identifies documents by `(namespace, external_id)` (e.g. the id in
the backend). Ingesting the same pair again replaces the content and chunks;
identical content (same `content_hash`) is a no-op, so re-syncs are cheap.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.modules.rag.domain.chunking import ContentType
from app.shared.contracts.rag import DocumentDeleted, DocumentIngested, Metadata
from app.shared.domain.entity import AggregateRoot
from app.shared.utils.ids import new_id


@dataclass(frozen=True)
class Chunk:
    id: str
    ordinal: int
    heading: str | None
    content: str
    tokens: int
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class DocumentContent:
    title: str
    content: str
    content_type: ContentType
    metadata: Metadata = field(default_factory=dict)

    @property
    def hash(self) -> str:
        canonical = json.dumps(
            [self.title, self.content_type, self.content, self.metadata],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()


class Document(AggregateRoot):
    def __init__(
        self,
        *,
        id: str,
        namespace: str,
        external_id: str,
        content: DocumentContent,
        content_hash: str,
        chunks: Sequence[Chunk],
        chunk_count: int,
        created_at: datetime,
        updated_at: datetime,
        version: int = 0,
    ) -> None:
        super().__init__(id, version)
        self.namespace = namespace
        self.external_id = external_id
        self.content = content
        self.content_hash = content_hash
        self.chunks = list(chunks)
        self.chunk_count = chunk_count
        self.created_at = created_at
        self.updated_at = updated_at

    @classmethod
    def ingest(
        cls, namespace: str, external_id: str, content: DocumentContent, chunks: Sequence[Chunk]
    ) -> "Document":
        now = datetime.now(UTC)
        document = cls(
            id=new_id(),
            namespace=namespace,
            external_id=external_id,
            content=content,
            content_hash=content.hash,
            chunks=chunks,
            chunk_count=len(chunks),
            created_at=now,
            updated_at=now,
        )
        document.record_event(
            DocumentIngested(
                aggregate_id=document.id,
                namespace=namespace,
                external_id=external_id,
                chunks=len(chunks),
                created=True,
            )
        )
        return document

    def is_unchanged(self, content: DocumentContent) -> bool:
        return self.content_hash == content.hash

    def replace(self, content: DocumentContent, chunks: Sequence[Chunk]) -> None:
        self.content = content
        self.content_hash = content.hash
        self.chunks = list(chunks)
        self.chunk_count = len(chunks)
        self.updated_at = datetime.now(UTC)
        self.record_event(
            DocumentIngested(
                aggregate_id=self.id,
                namespace=self.namespace,
                external_id=self.external_id,
                chunks=len(chunks),
                created=False,
            )
        )

    def delete(self) -> None:
        self.record_event(
            DocumentDeleted(
                aggregate_id=self.id, namespace=self.namespace, external_id=self.external_id
            )
        )
