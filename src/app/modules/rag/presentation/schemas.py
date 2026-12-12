"""HTTP schemas of the rag module (camelCase on the wire)."""

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from app.core.http.envelope import ApiModel
from app.modules.rag.application.commands import Answer, IngestResult
from app.modules.rag.application.ports import Usage
from app.modules.rag.domain.document import Document
from app.modules.rag.domain.namespace import PATTERN
from app.shared.contracts.rag import KnowledgeHit, Metadata

Namespace = Field(pattern=PATTERN, description="Knowledge base to use (e.g. a project or tenant).")


class IngestRequest(ApiModel):
    namespace: str = Namespace
    external_id: str = Field(
        min_length=1, max_length=255, description="The caller's id for the document."
    )
    title: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1)
    content_type: Literal["markdown", "text"] = "markdown"
    metadata: Metadata = Field(
        default_factory=dict, description="Filterable with `filter` in search."
    )


class DocumentOut(ApiModel):
    id: str
    namespace: str
    external_id: str
    title: str
    content_type: str
    metadata: Metadata
    chunk_count: int
    content_hash: str
    version: int
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, d: Document) -> "DocumentOut":
        return cls(
            id=d.id,
            namespace=d.namespace,
            external_id=d.external_id,
            title=d.content.title,
            content_type=d.content.content_type,
            metadata=d.content.metadata,
            chunk_count=d.chunk_count,
            content_hash=d.content_hash,
            version=d.version,
            created_at=d.created_at,
            updated_at=d.updated_at,
        )


class IngestOut(ApiModel):
    status: Literal["created", "updated", "unchanged"]
    document: DocumentOut

    @classmethod
    def of(cls, result: IngestResult) -> "IngestOut":
        return cls(status=result.status, document=DocumentOut.of(result.document))


class SearchRequest(ApiModel):
    namespace: str = Namespace
    query: str = Field(min_length=1, max_length=4_000)
    top_k: int | None = Field(default=None, ge=1)
    filter: Metadata = Field(
        default_factory=dict, description="Metadata the documents must contain."
    )


class HitOut(ApiModel):
    chunk_id: str
    document_id: str
    external_id: str
    title: str
    heading: str | None
    content: str
    score: float
    similarity: float
    metadata: Metadata

    @classmethod
    def of(cls, hit: KnowledgeHit) -> "HitOut":
        return cls(
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            external_id=hit.external_id,
            title=hit.title,
            heading=hit.heading,
            content=hit.content,
            score=hit.score,
            similarity=hit.similarity,
            metadata=hit.metadata,
        )


class HistoryMessage(ApiModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class AnswerRequest(ApiModel):
    namespace: str = Namespace
    question: str = Field(min_length=1, max_length=4_000)
    history: list[HistoryMessage] = Field(
        default_factory=list, description="Earlier turns, oldest first (for follow-up questions)."
    )
    top_k: int | None = Field(default=None, ge=1)
    filter: Metadata = Field(default_factory=dict)
    model: str | None = Field(default=None, description="Model alias (GET /v1/chat/models).")
    instructions: str | None = Field(default=None, max_length=20_000)


class CitationOut(ApiModel):
    number: int
    chunk_id: str
    external_id: str
    title: str
    heading: str | None


class UsageOut(ApiModel):
    input_tokens: int
    output_tokens: int
    requests: int

    @classmethod
    def of(cls, usage: Usage) -> "UsageOut":
        return cls(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            requests=usage.requests,
        )


class AnswerOut(ApiModel):
    answer: str
    grounded: bool = Field(description="False: nothing relevant was found and no model was called.")
    citations: list[CitationOut]
    sources: list[HitOut]
    model: str | None
    usage: UsageOut

    @classmethod
    def of(cls, answer: Answer) -> "AnswerOut":
        return cls(
            answer=answer.text,
            grounded=answer.grounded,
            citations=[
                CitationOut(
                    number=c.number,
                    chunk_id=c.hit.chunk_id,
                    external_id=c.hit.external_id,
                    title=c.hit.title,
                    heading=c.hit.heading,
                )
                for c in answer.citations
            ],
            sources=[HitOut.of(hit) for hit in answer.sources],
            model=answer.model,
            usage=UsageOut.of(answer.usage),
        )


class StreamStartData(ApiModel):
    model: str | None
    sources: list[HitOut]


class StreamDeltaData(ApiModel):
    text: str


class StreamErrorData(ApiModel):
    code: str
    message: str
    details: Any = None
    request_id: str | None = None
