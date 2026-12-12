"""RAG routes. They only translate HTTP ↔ commands/queries on the buses."""

from collections.abc import AsyncIterable, AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.core.context import request_id_var
from app.core.http.deps import CommandBusDep, QueryBusDep
from app.core.http.envelope import ApiResponse, PaginationMeta, ok
from app.core.logging import get_logger
from app.core.telemetry import report_exception
from app.modules.rag.application.commands import (
    AnswerCompleted,
    AnswerDelta,
    AnswerEvent,
    AnswerQuestion,
    AnswerStarted,
    DeleteDocument,
    GetDocument,
    IngestDocument,
    ListDocuments,
    StreamAnswer,
)
from app.modules.rag.domain.namespace import PATTERN
from app.modules.rag.presentation.schemas import (
    AnswerOut,
    AnswerRequest,
    DocumentOut,
    HitOut,
    IngestOut,
    IngestRequest,
    SearchRequest,
    StreamDeltaData,
    StreamErrorData,
    StreamStartData,
)
from app.shared.application.pagination import PageRequest
from app.shared.contracts.rag import SearchKnowledge
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

log = get_logger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])

NamespaceQuery = Annotated[str, Query(pattern=PATTERN)]

_STREAM_DESCRIPTION = """Server-Sent Events, in this order:

| event    | data                                                        |
|----------|-------------------------------------------------------------|
| `start`  | `{ model, sources }` — the numbered sources given to the model |
| `delta`  | `{ text }` — repeated; concatenate them                     |
| `done`   | `AnswerOut` (same as `POST /v1/rag/answer`)                 |
| `error`  | `{ code, message, details?, requestId }`                    |

When nothing relevant is found, `sources` is empty, the single `delta` is the
no-answer message and `done.grounded` is false (no model is called).
"""


# ── Documents ─────────────────────────────────────────────────────────────────
@router.post("/documents", summary="Ingest (create or replace) a document")
async def ingest(body: IngestRequest, commands: CommandBusDep) -> ApiResponse[IngestOut]:
    result = await commands.execute(
        IngestDocument(
            namespace=body.namespace,
            external_id=body.external_id,
            title=body.title,
            content=body.content,
            content_type=body.content_type,
            metadata=body.metadata,
        )
    )
    return ok(IngestOut.of(result))


@router.get("/documents", summary="List the documents of a namespace")
async def list_documents(
    queries: QueryBusDep,
    namespace: NamespaceQuery,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(alias="pageSize", ge=1, le=100)] = 20,
) -> ApiResponse[list[DocumentOut]]:
    result = await queries.execute(ListDocuments(namespace, PageRequest(page, page_size)))
    meta = PaginationMeta(
        page=result.page,
        page_size=result.page_size,
        total=result.total,
        total_pages=result.total_pages,
    )
    return ok([DocumentOut.of(d) for d in result.items], meta)


@router.get("/documents/{external_id:path}", summary="Get a document (metadata, no content)")
async def get_document(
    external_id: str, namespace: NamespaceQuery, queries: QueryBusDep
) -> ApiResponse[DocumentOut]:
    return ok(DocumentOut.of(await queries.execute(GetDocument(namespace, external_id))))


@router.delete("/documents/{external_id:path}", status_code=204, summary="Delete a document")
async def delete_document(
    external_id: str, namespace: NamespaceQuery, commands: CommandBusDep
) -> Response:
    await commands.execute(DeleteDocument(namespace, external_id))
    return Response(status_code=204)


# ── Search & answers ──────────────────────────────────────────────────────────
@router.post("/search", summary="Hybrid search (vector + full text)")
async def search(body: SearchRequest, queries: QueryBusDep) -> ApiResponse[list[HitOut]]:
    hits = await queries.execute(
        SearchKnowledge(body.namespace, body.query, body.top_k, body.filter)
    )
    return ok([HitOut.of(hit) for hit in hits])


def _question(body: AnswerRequest) -> dict[str, Any]:
    return {
        "namespace": body.namespace,
        "question": body.question,
        "history": tuple((m.role, m.content) for m in body.history),
        "top_k": body.top_k,
        "filter": body.filter,
        "model": body.model,
        "instructions": body.instructions,
    }


@router.post("/answer", summary="Answer a question from the knowledge base, with citations")
async def answer(body: AnswerRequest, commands: CommandBusDep) -> ApiResponse[AnswerOut]:
    return ok(AnswerOut.of(await commands.execute(AnswerQuestion(**_question(body)))))


async def _open_stream(body: AnswerRequest, commands: CommandBusDep) -> AsyncIterator[AnswerEvent]:
    # Runs before the response starts: invalid requests get a JSON error.
    return await commands.execute(StreamAnswer(**_question(body)))


@router.post(
    "/answer/stream",
    response_class=EventSourceResponse,
    summary="Answer a question (SSE)",
    description=_STREAM_DESCRIPTION,
)
async def answer_stream(
    events: Annotated[AsyncIterator[AnswerEvent], Depends(_open_stream)],
) -> AsyncIterable[ServerSentEvent]:
    try:
        async for event in events:
            match event:
                case AnswerStarted(model=model, sources=sources):
                    data = StreamStartData(model=model, sources=[HitOut.of(h) for h in sources])
                    yield ServerSentEvent(event="start", data=data)
                case AnswerDelta(text=text):
                    yield ServerSentEvent(event="delta", data=StreamDeltaData(text=text))
                case AnswerCompleted(answer=result):
                    yield ServerSentEvent(event="done", data=AnswerOut.of(result))
    except DomainError as exc:
        yield _error_event(exc.code, exc.message, exc.details)
    except Exception as exc:
        log.exception("rag_stream_failed")
        report_exception(exc)
        yield _error_event(ErrorCode.INTERNAL_ERROR, "Internal server error")


def _error_event(code: str, message: str, details: Any = None) -> ServerSentEvent:
    data = StreamErrorData(
        code=code, message=message, details=details, request_id=request_id_var.get()
    )
    return ServerSentEvent(event="error", data=data)
