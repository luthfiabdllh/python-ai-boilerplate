from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

from app.modules.rag.application.ports import Usage
from app.modules.rag.domain.chunking import ContentType
from app.modules.rag.domain.document import Document
from app.shared.application.cqrs import Command, Query
from app.shared.application.pagination import Page, PageRequest
from app.shared.contracts.rag import KnowledgeHit, Metadata

# ── Documents ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class IngestResult:
    document: Document
    status: Literal["created", "updated", "unchanged"]


@dataclass(frozen=True, kw_only=True)
class IngestDocument(Command[IngestResult]):
    namespace: str
    external_id: str
    title: str
    content: str
    content_type: ContentType = "markdown"
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True)
class DeleteDocument(Command[None]):
    namespace: str
    external_id: str


@dataclass(frozen=True)
class GetDocument(Query[Document]):
    namespace: str
    external_id: str


@dataclass(frozen=True)
class ListDocuments(Query[Page[Document]]):
    namespace: str
    page: PageRequest = field(default_factory=PageRequest)


# ── Answers ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Citation:
    #: The `[n]` marker used in the answer (1-based index into `sources`).
    number: int
    hit: KnowledgeHit


@dataclass(frozen=True)
class Answer:
    text: str
    #: Sources actually cited in `text`, in order of first citation.
    citations: list[Citation]
    #: Every chunk given to the model as a numbered source.
    sources: list[KnowledgeHit]
    #: False when no source was relevant enough: `text` is the no-answer message
    #: and no model was called.
    grounded: bool
    model: str | None
    usage: Usage


@dataclass(frozen=True)
class AnswerStarted:
    model: str | None
    sources: list[KnowledgeHit]


@dataclass(frozen=True)
class AnswerDelta:
    text: str


@dataclass(frozen=True)
class AnswerCompleted:
    answer: Answer


type AnswerEvent = AnswerStarted | AnswerDelta | AnswerCompleted


@dataclass(frozen=True, kw_only=True)
class QuestionParams:
    namespace: str
    question: str
    #: Earlier turns, oldest first (the backend owns the conversation).
    history: tuple[tuple[Literal["user", "assistant"], str], ...] = ()
    top_k: int | None = None
    filter: Metadata = field(default_factory=dict)
    model: str | None = None
    instructions: str | None = None


@dataclass(frozen=True, kw_only=True)
class AnswerQuestion(QuestionParams, Command[Answer]):
    pass


@dataclass(frozen=True, kw_only=True)
class StreamAnswer(QuestionParams, Command[AsyncIterator[AnswerEvent]]):
    """Validated and retrieved eagerly; the iterator only fails with model errors."""
