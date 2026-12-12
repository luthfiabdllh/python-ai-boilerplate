"""Contracts of the `rag` module: what other modules may use.

- `SearchKnowledge` (QueryBus) — hybrid search in a namespace, e.g. as an
  agent tool. Check `query_bus.handles(SearchKnowledge)` first: the rag
  module may be disabled.
- `DocumentIngested` / `DocumentDeleted` (EventBus) — published after commit.
"""

from dataclasses import dataclass, field

from app.shared.application.cqrs import Query
from app.shared.domain.events import DomainEvent

type Metadata = dict[str, str | int | float | bool | list[str] | None]


@dataclass(frozen=True)
class KnowledgeHit:
    chunk_id: str
    document_id: str
    external_id: str
    title: str
    heading: str | None
    content: str
    #: Reciprocal-rank-fusion score (relative, for ordering only).
    score: float
    #: Cosine similarity to the query (-1..1), comparable across searches.
    similarity: float
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True)
class SearchKnowledge(Query[list[KnowledgeHit]]):
    namespace: str
    query: str
    #: None = RAG_DEFAULT_TOP_K.
    top_k: int | None = None
    #: Documents whose metadata contains these key/values (JSON containment).
    filter: Metadata = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class DocumentIngested(DomainEvent):
    type = "rag.document-ingested"
    namespace: str
    external_id: str
    chunks: int
    created: bool


@dataclass(frozen=True, kw_only=True)
class DocumentDeleted(DomainEvent):
    type = "rag.document-deleted"
    namespace: str
    external_id: str
