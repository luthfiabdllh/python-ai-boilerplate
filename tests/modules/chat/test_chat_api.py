import json
from collections.abc import AsyncIterator

import pytest
from pydantic_ai import exceptions as ai
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests.modules.chat.conftest import assistant, chat_app, parse_sse, user

pytestmark = pytest.mark.anyio


async def test_reply() -> None:
    async with chat_app() as (_app, client):
        response = await client.post("/v1/chat", json={"messages": [user("halo")]})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["message"] == {"role": "assistant", "content": "[mock] halo"}
    assert body["data"]["model"] == "default"
    assert set(body["data"]["usage"]) == {"inputTokens", "outputTokens", "requests"}


async def test_history_instructions_and_settings_reach_the_model() -> None:
    seen: dict[str, object] = {}

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen["kinds"] = [type(m).__name__ for m in messages]
        seen["instructions"] = info.instructions
        seen["settings"] = info.model_settings
        return ModelResponse(parts=[TextPart("ok")])

    async with chat_app(model=FunctionModel(reply)) as (_app, client):
        await client.post(
            "/v1/chat",
            json={
                "messages": [user("a"), assistant("b"), user("c")],
                "instructions": "Answer like a pirate.",
                "temperature": 0.2,
                "maxOutputTokens": 50,
            },
        )

    assert seen["kinds"] == ["ModelRequest", "ModelResponse", "ModelRequest"]
    instructions = str(seen["instructions"])
    assert "helpful, precise assistant" in instructions  # prompts/system.md
    assert instructions.endswith("Answer like a pirate.")
    assert seen["settings"] == {"max_tokens": 50, "temperature": 0.2}


async def test_model_alias_is_selectable_and_listed() -> None:
    async with chat_app() as (_app, client):
        fast = await client.post("/v1/chat", json={"messages": [user("x")], "model": "fast"})
        unknown = await client.post("/v1/chat", json={"messages": [user("x")], "model": "gpt-9"})
        models = await client.get("/v1/chat/models")

    assert fast.json()["data"]["model"] == "fast"
    assert unknown.status_code == 422
    assert unknown.json()["error"]["code"] == "LLM_MODEL_UNKNOWN"
    assert unknown.json()["error"]["details"] == {"available": ["default", "fast"]}
    assert models.json()["data"] == [
        {"alias": "default", "provider": "mock", "model": "echo", "default": True},
        {"alias": "fast", "provider": "mock", "model": "fast", "default": False},
    ]


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"messages": []}, 422, "VALIDATION_FAILED"),
        ({"messages": [{"role": "system", "content": "x"}]}, 422, "VALIDATION_FAILED"),
        ({"messages": [assistant("x")]}, 422, "CHAT_CONVERSATION_INVALID"),
        ({"messages": [user("x")] * 3}, 413, "CHAT_INPUT_TOO_LARGE"),
        ({"messages": [user("x")], "maxOutputTokens": 101}, 422, "VALIDATION_FAILED"),
    ],
)
async def test_rejected_requests(body: dict[str, object], status: int, code: str) -> None:
    async with chat_app(max_messages=2, max_output_tokens=100) as (_app, client):
        response = await client.post("/v1/chat", json=body)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


async def test_stream_emits_start_deltas_done() -> None:
    async with chat_app() as (_app, client):
        response = await client.post("/v1/chat/stream", json={"messages": [user("halo dunia")]})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "start"
    assert names[-1] == "done"
    assert set(names[1:-1]) == {"delta"}
    text = "".join(json.loads(data)["text"] for name, data in events if name == "delta")
    done = json.loads(events[-1][1])
    assert text == done["message"]["content"] == "[mock] halo dunia"
    assert json.loads(events[0][1]) == {"model": "default"}


async def test_stream_rejects_invalid_requests_before_streaming() -> None:
    async with chat_app() as (_app, client):
        response = await client.post("/v1/chat/stream", json={"messages": [assistant("x")]})
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["code"] == "CHAT_CONVERSATION_INVALID"


async def test_stream_turns_model_failures_into_an_error_event() -> None:
    async def failing(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "partial "
        raise ai.ModelRateLimitError("test", "slow down")

    async with chat_app(model=FunctionModel(stream_function=failing)) as (_app, client):
        response = await client.post(
            "/v1/chat/stream", json={"messages": [user("x")]}, headers={"X-Request-Id": "req-9"}
        )

    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["start", "delta", "error"]
    assert json.loads(events[-1][1]) == {
        "code": "LLM_RATE_LIMITED",
        "message": "The model provider is rate limiting requests.",
        "details": {"model": "default"},
        "requestId": "req-9",
    }


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (ai.ModelRateLimitError("m", "429"), 429, "LLM_RATE_LIMITED"),
        (ai.ModelContextWindowExceededError("m", "too long"), 413, "LLM_CONTEXT_TOO_LONG"),
        (ai.ModelTimeoutError("m", "slow"), 504, "LLM_TIMEOUT"),
        (ai.ModelAuthenticationError("m", "bad key"), 503, "LLM_UNAVAILABLE"),
        (ai.ModelHTTPError(500, "m"), 503, "LLM_UNAVAILABLE"),
    ],
)
async def test_provider_errors_map_to_stable_codes(
    error: Exception, status: int, code: str
) -> None:
    def failing(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise error

    async with chat_app(model=FunctionModel(failing)) as (_app, client):
        response = await client.post("/v1/chat", json={"messages": [user("x")]})

    assert response.status_code == status
    body = response.json()["error"]
    assert body["code"] == code
    assert "bad key" not in body["message"]  # provider messages never leak


async def test_summarize_task() -> None:
    async with chat_app() as (_app, client):
        response = await client.post(
            "/v1/chat/tasks/summarize", json={"input": {"text": "Long text.", "maxBullets": 2}}
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["task"] == "summarize"
    assert data["version"] == "1"
    assert set(data["output"]) == {"title", "summary", "bullets"}


async def test_classify_task_constrains_the_label_to_the_offered_ones() -> None:
    schemas: list[dict[str, object]] = []

    def reply(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        schemas.append(tool.parameters_json_schema)
        args = {"label": "spam", "confidence": 0.9, "reason": "Unsolicited offer."}
        return ModelResponse(parts=[ToolCallPart(tool.name, args)])

    body = {"input": {"text": "Buy now!", "labels": ["spam", "ham"]}}
    async with chat_app(model=FunctionModel(reply)) as (_app, client):
        response = await client.post("/v1/chat/tasks/classify", json=body)

    assert response.json()["data"]["output"] == {
        "label": "spam",
        "confidence": 0.9,
        "reason": "Unsolicited offer.",
    }
    assert schemas[0]["properties"]["label"]["enum"] == ["spam", "ham"]  # type: ignore[index]


async def test_task_input_is_validated() -> None:
    async with chat_app() as (_app, client):
        response = await client.post(
            "/v1/chat/tasks/classify", json={"input": {"text": "x", "labels": ["only-one"]}}
        )
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["path"] == "input.labels"


async def test_tasks_are_listed_with_schemas() -> None:
    async with chat_app() as (_app, client):
        response = await client.get("/v1/chat/tasks")
    tasks = {task["name"]: task for task in response.json()["data"]}
    assert set(tasks) == {"summarize", "classify"}
    assert "maxBullets" in tasks["summarize"]["inputSchema"]["properties"]


async def test_health_reports_model_aliases() -> None:
    async with chat_app() as (_app, client):
        response = await client.get("/health/ready")
    assert response.json()["info"]["chat"] == {"status": "up", "models": ["default", "fast"]}
