"""What the RAG use cases need from storage, embeddings and the language model."""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from app.modules.rag.domain.document import Document
from app.shared.application.pagination import Page, PageRequest
from app.shared.contracts.rag import KnowledgeHit, Metadata


class DocumentRepository(Protocol):
    """Documents and chunks of the `rag` schema. Every call is scoped to a namespace."""

    async def get(self, namespace: str, external_id: str) -> Document | None:
        """Without chunks (`chunk_count` is set)."""
        ...

    async def save(self, document: Document) -> None:
        """Insert, or update + replace all chunks, atomically (optimistic `version`)."""
        ...

    async def delete(self, document: Document) -> None: ...

    async def list_page(self, namespace: str, page: PageRequest) -> Page[Document]: ...

    async def vector_search(
        self, namespace: str, vector: Sequence[float], filter: Metadata, limit: int
    ) -> list[KnowledgeHit]:
        """Nearest chunks by cosine distance, best first."""
        ...

    async def keyword_search(
        self, namespace: str, text: str, vector: Sequence[float], filter: Metadata, limit: int
    ) -> list[KnowledgeHit]:
        """Full-text matches, best first; `vector` only fills in `similarity`."""
        ...


class Embedder(Protocol):
    dimensions: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    """Reorders fused hits by relevance to the query (no-op by default)."""

    async def rerank(self, query: str, hits: Sequence[KnowledgeHit]) -> list[KnowledgeHit]: ...


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0


@dataclass(frozen=True)
class AnswerPrompt:
    instructions: Sequence[str]
    history: Sequence[tuple[Literal["user", "assistant"], str]]
    prompt: str
    max_output_tokens: int


@dataclass(frozen=True)
class GeneratedText:
    text: str
    usage: Usage


class AnswerModel(Protocol):
    def resolve_alias(self, alias: str | None) -> str: ...

    async def generate(self, prompt: AnswerPrompt, *, model: str) -> GeneratedText: ...

    def stream(self, prompt: AnswerPrompt, *, model: str) -> AsyncIterator[str | GeneratedText]:
        """Text deltas, then the complete `GeneratedText` last."""
        ...
