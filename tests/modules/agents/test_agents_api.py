import json

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.shared.contracts.agents import NotificationRequested
from tests.modules.agents.conftest import agents_app, body, tool_then_answer
from tests.modules.chat.conftest import parse_sse
from tests.modules.rag.conftest import doc

pytestmark = pytest.mark.anyio

RUN = "/v1/agents/assistant/run"


async def test_a_conversation_continues_from_the_signed_state() -> None:
    seen: list[int] = []

    def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen.append(len(messages))
        return ModelResponse(parts=[TextPart(f"turn {len(seen)}")])

    async with agents_app(FunctionModel(reply)) as (_app, client):
        first = (await client.post(RUN, json=body("hi"))).json()["data"]
        second = (await client.post(RUN, json=body("again", state=first["state"]))).json()["data"]

    assert first["status"] == "completed"
    assert first["output"] == "turn 1"
    assert second["output"] == "turn 2"
    assert seen == [1, 3]  # the 2nd run saw: request, response, new request
    assert first["state"] != second["state"]
    assert second["usage"]["requests"] == 1


async def test_knowledge_tool_reaches_rag_through_the_bus() -> None:
    model = tool_then_answer("search_knowledge", {"query": "refunds"}, "Found")
    async with agents_app(model, with_rag=True) as (_app, client):
        await client.post("/v1/rag/documents", json=doc())
        data = (await client.post(RUN, json=body("how long do refunds take?"))).json()["data"]

    assert data["output"].startswith("Found: ")
    assert "Refunds are processed within 14 days" in data["output"]
    assert data["usage"]["toolCalls"] == 1


async def test_predictor_tools_are_generated_from_the_inference_contract() -> None:
    seen_tools: list[str] = []
    rows = [{"feature_1": 5, "feature_2": 9, "feature_3": 1, "feature_4": 3}]
    model = tool_then_answer(
        "predict_tabular_classifier", {"rows": rows}, "Predicted", seen_tools=seen_tools
    )
    async with agents_app(model, with_inference=True) as (_app, client):
        data = (await client.post(RUN, json=body("predict this row"))).json()["data"]

    assert {"predict_tabular_classifier", "predict_forecast"} <= set(seen_tools)
    assert not any("image" in name or "detector" in name for name in seen_tools)  # uploads only
    assert '"predictions"' in data["output"]


async def test_tools_of_disabled_modules_are_not_offered() -> None:
    seen_tools: list[str] = []

    def reply(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools[:] = [tool.name for tool in info.function_tools]
        return ModelResponse(parts=[TextPart("ok")])

    async with agents_app(FunctionModel(reply)) as (_app, client):
        await client.post(RUN, json=body("hi"))
    assert sorted(seen_tools) == ["current_time", "notify"]


async def test_bad_tool_arguments_go_back_to_the_model() -> None:
    model = tool_then_answer("predict_forecast", {"history": [{"value": 1.0}]}, "Tool said")
    async with agents_app(model, with_inference=True) as (_app, client):
        data = (await client.post(RUN, json=body("forecast"))).json()["data"]
    assert "INFERENCE_INPUT_INVALID" in data["output"]  # a retry prompt, not a 500


# ── Approvals ─────────────────────────────────────────────────────────────────
NOTIFY = {"channel": "team-ops", "message": "Server is down"}


async def test_side_effect_tools_wait_for_approval_then_run() -> None:
    published: list[NotificationRequested] = []
    async with agents_app(tool_then_answer("notify", NOTIFY, "Sent")) as (app, client):

        async def record(event: NotificationRequested) -> None:
            published.append(event)

        app.state.container.event_bus.subscribe(NotificationRequested, record)
        paused = (await client.post(RUN, json=body("tell ops"))).json()["data"]
        assert published == []  # nothing happens before the approval

        approvals = [{"toolCallId": "call-1", "approved": True}]
        resumed = (
            await client.post(RUN, json=body(state=paused["state"], approvals=approvals))
        ).json()

    assert paused["status"] == "awaiting_approval"
    assert paused["pendingApprovals"] == [
        {"toolCallId": "call-1", "tool": "notify", "args": NOTIFY}
    ]
    assert resumed["data"]["status"] == "completed"
    assert resumed["data"]["output"] == "Sent: Notification to team-ops queued."
    assert [(e.channel, e.agent, e.context) for e in published] == [
        ("team-ops", "assistant", {"namespace": "acme"})
    ]


async def test_denied_tool_calls_do_not_run_and_the_model_is_told_why() -> None:
    published: list[object] = []
    async with agents_app(tool_then_answer("notify", NOTIFY, "Result")) as (app, client):

        async def record(event: object) -> None:
            published.append(event)

        app.state.container.event_bus.subscribe(NotificationRequested, record)
        paused = (await client.post(RUN, json=body("tell ops"))).json()["data"]
        approvals = [{"toolCallId": "call-1", "approved": False, "reason": "Not during the freeze"}]
        resumed = (
            await client.post(RUN, json=body(state=paused["state"], approvals=approvals))
        ).json()

    assert published == []
    assert resumed["data"]["output"] == "Result: Not during the freeze"


async def test_approvals_must_match_pending_calls() -> None:
    async with agents_app(tool_then_answer("notify", NOTIFY)) as (_app, client):
        paused = (await client.post(RUN, json=body("tell ops"))).json()["data"]
        wrong = [{"toolCallId": "nope", "approved": True}]
        response = await client.post(RUN, json=body(state=paused["state"], approvals=wrong))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "AGENT_APPROVAL_INVALID"


# ── Validation ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        ({"context": {"namespace": "acme"}}, 422, "VALIDATION_FAILED"),
        (body(approvals=[{"toolCallId": "x", "approved": True}]), 422, "VALIDATION_FAILED"),
        ({"message": "hi"}, 422, "AGENT_CONTEXT_MISSING"),
        (body("hi", state="garbage"), 422, "AGENT_STATE_INVALID"),
        (body("hi", model="gpt-9"), 422, "LLM_MODEL_UNKNOWN"),
    ],
)
async def test_rejected_requests(payload: dict[str, object], status: int, code: str) -> None:
    async with agents_app() as (_app, client):
        response = await client.post(RUN, json=payload)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


async def test_unknown_agent() -> None:
    async with agents_app() as (_app, client):
        response = await client.post("/v1/agents/nope/run", json=body("hi"))
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "AGENT_NOT_FOUND"


async def test_tampered_state_is_rejected() -> None:
    async with agents_app() as (_app, client):
        state = (await client.post(RUN, json=body("hi"))).json()["data"]["state"]
        flipped = state[:-6] + ("A" if state[-6] != "A" else "B") + state[-5:]
        response = await client.post(RUN, json=body("again", state=flipped))
    assert response.json()["error"]["code"] == "AGENT_STATE_INVALID"


async def test_runaway_tool_loops_hit_the_limit() -> None:
    def forever(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("current_time", {})])

    async with agents_app(FunctionModel(forever)) as (_app, client):
        response = await client.post(RUN, json=body("loop"))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "AGENT_LIMIT_EXCEEDED"


# ── Streaming & listing ───────────────────────────────────────────────────────
async def test_stream_reports_tool_calls_and_ends_with_state() -> None:
    model = tool_then_answer("current_time", {"timezone": "Asia/Jakarta"}, "It is")
    async with agents_app(model) as (_app, client):
        response = await client.post("/v1/agents/assistant/stream", json=body("time?"))

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "start"
    assert names[-1] == "done"
    assert names.index("tool_call") < names.index("tool_result") < names.index("delta")
    call = json.loads(events[names.index("tool_call")][1])
    result = json.loads(events[names.index("tool_result")][1])
    assert call == {
        "toolCallId": "call-1",
        "tool": "current_time",
        "args": {"timezone": "Asia/Jakarta"},
    }
    assert result["ok"] is True
    assert "+07:00" in result["content"]
    assert json.loads(events[-1][1])["state"]


async def test_agents_are_listed() -> None:
    async with agents_app() as (_app, client):
        agents = (await client.get("/v1/agents")).json()["data"]
    assert agents[0]["name"] == "assistant"
    assert agents[0]["requiredContext"] == ["namespace"]
    assert "notify" in agents[0]["tools"]
