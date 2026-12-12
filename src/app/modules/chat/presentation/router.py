"""Chat routes. They only translate HTTP ↔ commands/queries on the buses.

`POST /v1/chat/stream` is Server-Sent Events:

    event: start   data: {"model": "default"}
    event: delta   data: {"text": "Hel"}             (repeated)
    event: done    data: {"message": {...}, "model": "default", "usage": {...}}
    event: error   data: {"code": "LLM_TIMEOUT", "message": "...", "requestId": "..."}

`done` or `error` is always the last event. Invalid requests are rejected with
the normal JSON error envelope before the stream starts.
"""

from collections.abc import AsyncIterable, AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import create_model

from app.core.context import request_id_var
from app.core.http.deps import CommandBusDep, QueryBusDep
from app.core.http.envelope import ApiResponse, ok
from app.core.logging import get_logger
from app.core.telemetry import report_exception
from app.modules.chat.application.commands import GenerateReply, ListModels, RunTask, StreamReply
from app.modules.chat.application.ports import (
    StreamCompleted,
    StreamEvent,
    StreamStarted,
    TextDelta,
)
from app.modules.chat.application.tasks import ChatTask
from app.modules.chat.presentation.schemas import (
    ChatReply,
    ChatRequest,
    GenerationParams,
    ModelOut,
    StreamDeltaData,
    StreamErrorData,
    StreamStartData,
    TaskInfo,
    TaskResult,
    UsageOut,
)
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

log = get_logger(__name__)

_STREAM_DESCRIPTION = """Server-Sent Events, in this order:

| event   | data                                                    |
|---------|---------------------------------------------------------|
| `start` | `{ model }`                                             |
| `delta` | `{ text }` — repeated; concatenate them                 |
| `done`  | `ChatReply`: `{ message, model, usage }` (same as `POST /v1/chat`) |
| `error` | `{ code, message, details?, requestId }`                |

`done` or `error` is always the last event. Invalid requests are rejected with
the JSON error envelope before the stream starts.
"""


def _params(body: GenerationParams) -> dict[str, Any]:
    return {
        "model": body.model,
        "instructions": body.instructions,
        "temperature": body.temperature,
        "max_output_tokens": body.max_output_tokens,
    }


async def _open_stream(body: ChatRequest, commands: CommandBusDep) -> AsyncIterator[StreamEvent]:
    # A dependency runs before the response starts: validation and unknown-model
    # errors become regular JSON errors instead of a half-open stream.
    return await commands.execute(StreamReply(messages=body.domain_messages(), **_params(body)))


async def _sse(events: AsyncIterator[StreamEvent]) -> AsyncIterator[ServerSentEvent]:
    try:
        async for event in events:
            match event:
                case StreamStarted(model=model):
                    yield ServerSentEvent(event="start", data=StreamStartData(model=model))
                case TextDelta(text=text):
                    yield ServerSentEvent(event="delta", data=StreamDeltaData(text=text))
                case StreamCompleted(reply=reply):
                    yield ServerSentEvent(event="done", data=ChatReply.of(reply))
    except DomainError as exc:
        yield _error_event(exc.code, exc.message, exc.details)
    except Exception as exc:
        log.exception("chat_stream_failed")
        report_exception(exc)
        yield _error_event(ErrorCode.INTERNAL_ERROR, "Internal server error")


def _error_event(code: str, message: str, details: Any = None) -> ServerSentEvent:
    data = StreamErrorData(
        code=code, message=message, details=details, request_id=request_id_var.get()
    )
    return ServerSentEvent(event="error", data=data)


def build_router(tasks: dict[str, ChatTask[Any, Any]]) -> APIRouter:
    router = APIRouter(prefix="/chat", tags=["chat"])

    @router.post("", summary="Reply to a conversation")
    async def chat(body: ChatRequest, commands: CommandBusDep) -> ApiResponse[ChatReply]:
        reply = await commands.execute(
            GenerateReply(messages=body.domain_messages(), **_params(body))
        )
        return ok(ChatReply.of(reply))

    @router.post(
        "/stream",
        response_class=EventSourceResponse,
        summary="Reply to a conversation (SSE)",
        description=_STREAM_DESCRIPTION,
    )
    async def chat_stream(
        events: Annotated[AsyncIterator[StreamEvent], Depends(_open_stream)],
    ) -> AsyncIterable[ServerSentEvent]:
        async for event in _sse(events):
            yield event

    @router.get("/models", summary="Model aliases callers may use")
    async def models(queries: QueryBusDep) -> ApiResponse[list[ModelOut]]:
        return ok([ModelOut.of(info) for info in await queries.execute(ListModels())])

    @router.get("/tasks", summary="Structured-output tasks")
    async def list_tasks() -> ApiResponse[list[TaskInfo]]:
        return ok(
            [
                TaskInfo(
                    name=task.name,
                    version=task.version,
                    description=task.description,
                    input_schema=task.input_type.model_json_schema(),
                    output_schema=task.output_type.model_json_schema(),
                )
                for task in tasks.values()
            ]
        )

    for task in tasks.values():
        _add_task_route(router, task)
    return router


def _add_task_route(router: APIRouter, task: ChatTask[Any, Any]) -> None:
    input_type, output_type = task.input_type, task.output_type
    request_type = create_model(
        f"{input_type.__name__.removesuffix('Input')}TaskRequest",
        __base__=GenerationParams,
        input=(input_type, ...),
    )

    async def run(body: Any, commands: CommandBusDep) -> ApiResponse[Any]:
        reply = await commands.execute(RunTask(task=task.name, input=body.input, **_params(body)))
        return ok(
            TaskResult[output_type](  # type: ignore[valid-type]
                task=task.name,
                version=task.version,
                output=reply.output,
                model=reply.model,
                usage=UsageOut.of(reply.usage),
            )
        )

    run.__annotations__ = {
        "body": request_type,
        "commands": CommandBusDep,
        "return": ApiResponse[TaskResult[output_type]],  # type: ignore[valid-type]
    }
    router.add_api_route(
        f"/tasks/{task.name}",
        run,
        methods=["POST"],
        summary=task.description,
        operation_id=f"chat_task_{task.name}",
        response_model=ApiResponse[TaskResult[output_type]],  # type: ignore[valid-type]
    )
