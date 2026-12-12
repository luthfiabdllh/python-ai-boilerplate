import asyncio
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from importlib.resources import files

from app.modules.rag.application.commands import (
    Answer,
    AnswerCompleted,
    AnswerDelta,
    AnswerEvent,
    AnswerQuestion,
    AnswerStarted,
    Citation,
    DeleteDocument,
    GetDocument,
    IngestDocument,
    IngestResult,
    ListDocuments,
    QuestionParams,
    StreamAnswer,
)
from app.modules.rag.application.ports import (
    AnswerModel,
    AnswerPrompt,
    DocumentRepository,
    Embedder,
    GeneratedText,
    Reranker,
    Usage,
)
from app.modules.rag.domain.chunking import ChunkingOptions, chunk_document
from app.modules.rag.domain.document import Chunk, Document, DocumentContent
from app.modules.rag.domain.namespace import ensure_namespace
from app.modules.rag.domain.retrieval import reciprocal_rank_fusion, relevant
from app.shared.application.events import EventPublisher
from app.shared.application.pagination import Page
from app.shared.contracts.rag import KnowledgeHit, SearchKnowledge
from app.shared.domain.errors import DomainError, NotFoundError, ValidationError
from app.shared.errors import ErrorCode
from app.shared.utils.ids import new_id

_CITATION = re.compile(r"\[(\d{1,3})\]")


@dataclass(frozen=True)
class RagPolicy:
    chunking: ChunkingOptions
    max_document_chars: int
    default_top_k: int
    max_top_k: int
    candidate_multiplier: int
    min_similarity: float
    no_answer_message: str
    answer_max_output_tokens: int
    max_history_messages: int

    def top_k(self, requested: int | None) -> int:
        top_k = requested or self.default_top_k
        if not 1 <= top_k <= self.max_top_k:
            raise ValidationError(
                f"topK must be between 1 and {self.max_top_k}.",
                [{"path": "topK", "message": f"between 1 and {self.max_top_k}"}],
            )
        return top_k


def _not_found(external_id: str) -> NotFoundError:
    return NotFoundError("Document", external_id, ErrorCode.RAG_DOCUMENT_NOT_FOUND)


# ── Documents ─────────────────────────────────────────────────────────────────


class IngestDocumentHandler:
    def __init__(
        self,
        documents: DocumentRepository,
        embedder: Embedder,
        events: EventPublisher,
        policy: RagPolicy,
    ) -> None:
        self._documents, self._embedder, self._events = documents, embedder, events
        self._policy = policy

    async def handle(self, command: IngestDocument) -> IngestResult:
        namespace = ensure_namespace(command.namespace)
        if len(command.content) > self._policy.max_document_chars:
            raise DomainError(
                "payload_too_large",
                ErrorCode.RAG_DOCUMENT_TOO_LARGE,
                "The document is too large.",
                {"chars": len(command.content), "maxChars": self._policy.max_document_chars},
            )
        content = DocumentContent(
            command.title.strip(), command.content, command.content_type, command.metadata
        )

        existing = await self._documents.get(namespace, command.external_id)
        if existing is not None and existing.is_unchanged(content):
            return IngestResult(existing, "unchanged")

        chunks = await self._chunks(content)  # embeddings: outside any DB transaction
        if existing is None:
            document = Document.ingest(namespace, command.external_id, content, chunks)
        else:
            document = existing
            document.replace(content, chunks)
        await self._documents.save(document)
        await self._events.publish(document.pull_events())
        return IngestResult(document, "created" if existing is None else "updated")

    async def _chunks(self, content: DocumentContent) -> list[Chunk]:
        pieces = chunk_document(content.content, content.content_type, self._policy.chunking)
        if not pieces:
            raise ValidationError(
                "The document has no text.", [{"path": "content", "message": "no text"}]
            )
        # Title and heading travel with each chunk's embedding, so a chunk
        # deep in a section is still found by what the section is about.
        texts = [
            "\n".join(filter(None, [content.title, piece.heading, "", piece.content]))
            for piece in pieces
        ]
        vectors = await self._embedder.embed_documents(texts)
        return [
            Chunk(new_id(), ordinal, piece.heading, piece.content, piece.tokens, tuple(vector))
            for ordinal, (piece, vector) in enumerate(zip(pieces, vectors, strict=True))
        ]


class DeleteDocumentHandler:
    def __init__(self, documents: DocumentRepository, events: EventPublisher) -> None:
        self._documents, self._events = documents, events

    async def handle(self, command: DeleteDocument) -> None:
        document = await self._documents.get(
            ensure_namespace(command.namespace), command.external_id
        )
        if document is None:
            raise _not_found(command.external_id)
        document.delete()
        await self._documents.delete(document)
        await self._events.publish(document.pull_events())


class GetDocumentHandler:
    def __init__(self, documents: DocumentRepository) -> None:
        self._documents = documents

    async def handle(self, query: GetDocument) -> Document:
        document = await self._documents.get(ensure_namespace(query.namespace), query.external_id)
        if document is None:
            raise _not_found(query.external_id)
        return document


class ListDocumentsHandler:
    def __init__(self, documents: DocumentRepository) -> None:
        self._documents = documents

    async def handle(self, query: ListDocuments) -> Page[Document]:
        return await self._documents.list_page(ensure_namespace(query.namespace), query.page)


# ── Search ────────────────────────────────────────────────────────────────────


class SearchKnowledgeHandler:
    """Hybrid search: vector + keyword rankings fused with RRF, then reranked."""

    def __init__(
        self,
        documents: DocumentRepository,
        embedder: Embedder,
        reranker: Reranker,
        policy: RagPolicy,
    ) -> None:
        self._documents, self._embedder, self._reranker = documents, embedder, reranker
        self._policy = policy

    async def handle(self, query: SearchKnowledge) -> list[KnowledgeHit]:
        namespace = ensure_namespace(query.namespace)
        text = query.query.strip()
        if not text:
            raise ValidationError("The query is empty.", [{"path": "query", "message": "empty"}])
        top_k = self._policy.top_k(query.top_k)
        candidates = top_k * self._policy.candidate_multiplier

        vector = await self._embedder.embed_query(text)
        by_vector, by_keyword = await asyncio.gather(
            self._documents.vector_search(namespace, vector, query.filter, candidates),
            self._documents.keyword_search(namespace, text, vector, query.filter, candidates),
        )
        fused = reciprocal_rank_fusion([by_vector, by_keyword], top_k=candidates)
        return (await self._reranker.rerank(text, fused))[:top_k]


# ── Answers ───────────────────────────────────────────────────────────────────


def _answer_instructions() -> str:
    return files("app.modules.rag").joinpath("prompts", "answer.md").read_text("utf-8").strip()


def render_sources(hits: Sequence[KnowledgeHit]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        title = " — ".join(filter(None, [hit.title, hit.heading]))
        blocks.append(f"[{number}] {title}\n{hit.content}")
    return "<sources>\n" + "\n\n".join(blocks) + "\n</sources>"


def cited(text: str, sources: Sequence[KnowledgeHit]) -> list[Citation]:
    numbers = dict.fromkeys(int(n) for n in _CITATION.findall(text))
    return [Citation(n, sources[n - 1]) for n in numbers if 1 <= n <= len(sources)]


@dataclass(frozen=True)
class _Prepared:
    sources: list[KnowledgeHit]
    prompt: AnswerPrompt | None
    model: str | None


class _AnswerBase:
    def __init__(
        self, search: SearchKnowledgeHandler, model: AnswerModel, policy: RagPolicy
    ) -> None:
        self._search, self._model, self._policy = search, model, policy

    async def _prepare(self, command: QuestionParams) -> _Prepared:
        question = command.question.strip()
        if not question:
            raise ValidationError(
                "The question is empty.", [{"path": "question", "message": "empty"}]
            )
        model = self._model.resolve_alias(command.model)  # unknown alias fails before retrieval
        hits = await self._search.handle(
            SearchKnowledge(command.namespace, question, command.top_k, command.filter)
        )
        sources = relevant(hits, min_similarity=self._policy.min_similarity)
        if not sources:
            return _Prepared([], None, None)
        instructions = [_answer_instructions()]
        if command.instructions and command.instructions.strip():
            instructions.append(command.instructions)
        history = (
            command.history[-self._policy.max_history_messages :]
            if self._policy.max_history_messages
            else ()
        )
        prompt = AnswerPrompt(
            instructions=instructions,
            history=history,
            prompt=f"{render_sources(sources)}\n\nQuestion: {question}",
            max_output_tokens=self._policy.answer_max_output_tokens,
        )
        return _Prepared(sources, prompt, model)

    def _answer(self, prepared: _Prepared, generated: GeneratedText | None) -> Answer:
        if generated is None:
            return Answer(self._policy.no_answer_message, [], [], False, None, Usage())
        return Answer(
            text=generated.text,
            citations=cited(generated.text, prepared.sources),
            sources=prepared.sources,
            grounded=True,
            model=prepared.model,
            usage=generated.usage,
        )


class AnswerQuestionHandler(_AnswerBase):
    async def handle(self, command: AnswerQuestion) -> Answer:
        prepared = await self._prepare(command)
        if prepared.prompt is None or prepared.model is None:
            return self._answer(prepared, None)
        return self._answer(
            prepared, await self._model.generate(prepared.prompt, model=prepared.model)
        )


class StreamAnswerHandler(_AnswerBase):
    async def handle(self, command: StreamAnswer) -> AsyncIterator[AnswerEvent]:
        prepared = await self._prepare(command)
        return self._events(prepared)

    async def _events(self, prepared: _Prepared) -> AsyncIterator[AnswerEvent]:
        yield AnswerStarted(prepared.model, prepared.sources)
        if prepared.prompt is None or prepared.model is None:
            answer = self._answer(prepared, None)
            yield AnswerDelta(answer.text)
            yield AnswerCompleted(answer)
            return
        async for item in self._model.stream(prepared.prompt, model=prepared.model):
            if isinstance(item, str):
                yield AnswerDelta(item)
            else:
                yield AnswerCompleted(self._answer(prepared, item))
