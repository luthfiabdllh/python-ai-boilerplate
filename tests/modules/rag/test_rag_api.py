import json

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.shared.contracts.rag import DocumentDeleted, DocumentIngested, SearchKnowledge
from tests.modules.chat.conftest import parse_sse
from tests.modules.rag.conftest import doc, rag_app, rag_module

pytestmark = pytest.mark.anyio


# ── Documents ─────────────────────────────────────────────────────────────────
async def test_ingest_is_an_upsert_by_external_id() -> None:
    async with rag_app() as (_app, client):
        created = await client.post("/v1/rag/documents", json=doc())
        unchanged = await client.post("/v1/rag/documents", json=doc())
        updated = await client.post("/v1/rag/documents", json=doc(content="# New\n\nOther text."))

    assert created.status_code == 200
    first = created.json()["data"]
    assert first["status"] == "created"
    assert first["document"]["chunkCount"] >= 3
    assert first["document"]["version"] == 1
    assert unchanged.json()["data"]["status"] == "unchanged"
    assert unchanged.json()["data"]["document"]["version"] == 1
    second = updated.json()["data"]
    assert second["status"] == "updated"
    assert second["document"]["id"] == first["document"]["id"]
    assert second["document"]["version"] == 2
    assert second["document"]["chunkCount"] == 1


async def test_unchanged_content_is_not_embedded_again() -> None:
    module = rag_module()
    repository = module._repository
    async with rag_app(module) as (_app, client):
        await client.post("/v1/rag/documents", json=doc())
        await client.post("/v1/rag/documents", json=doc())
    assert repository.saves == 1  # type: ignore[union-attr]


async def test_get_list_and_delete() -> None:
    async with rag_app() as (_app, client):
        for i in range(3):
            await client.post("/v1/rag/documents", json=doc(f"docs/{i}.md"))
        page = await client.get("/v1/rag/documents", params={"namespace": "acme", "pageSize": 2})
        one = await client.get("/v1/rag/documents/docs/1.md", params={"namespace": "acme"})
        deleted = await client.delete("/v1/rag/documents/docs/1.md", params={"namespace": "acme"})
        gone = await client.get("/v1/rag/documents/docs/1.md", params={"namespace": "acme"})
        other_namespace = await client.get(
            "/v1/rag/documents/docs/0.md", params={"namespace": "other"}
        )

    assert len(page.json()["data"]) == 2
    assert page.json()["meta"] == {"page": 1, "pageSize": 2, "total": 3, "totalPages": 2}
    assert one.json()["data"]["externalId"] == "docs/1.md"
    assert deleted.status_code == 204
    assert gone.status_code == 404
    assert gone.json()["error"]["code"] == "RAG_DOCUMENT_NOT_FOUND"
    assert other_namespace.status_code == 404


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        (doc(namespace="Bad Namespace!"), 422, "VALIDATION_FAILED"),
        (doc(content="x" * 101), 413, "RAG_DOCUMENT_TOO_LARGE"),
        (doc(content="   "), 422, "VALIDATION_FAILED"),
    ],
)
async def test_rejected_documents(body: dict[str, object], status: int, code: str) -> None:
    async with rag_app(rag_module(max_document_chars=100)) as (_app, client):
        response = await client.post("/v1/rag/documents", json=body)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


async def test_ingest_and_delete_publish_contract_events() -> None:
    seen: list[object] = []
    async with rag_app() as (app, client):
        bus = app.state.container.event_bus

        async def record(event: object) -> None:
            seen.append(event)

        bus.subscribe(DocumentIngested, record)
        bus.subscribe(DocumentDeleted, record)
        await client.post("/v1/rag/documents", json=doc())
        await client.delete("/v1/rag/documents/guide", params={"namespace": "acme"})

    assert [type(e).__name__ for e in seen] == ["DocumentIngested", "DocumentDeleted"]
    assert isinstance(seen[0], DocumentIngested)
    assert seen[0].created is True


# ── Search ────────────────────────────────────────────────────────────────────
async def test_search_finds_the_relevant_section() -> None:
    async with rag_app() as (_app, client):
        await client.post("/v1/rag/documents", json=doc())
        response = await client.post(
            "/v1/rag/search",
            json={"namespace": "acme", "query": "how long do refunds take", "topK": 2},
        )
    hits = response.json()["data"]
    assert len(hits) == 2
    assert hits[0]["heading"] == "Billing > Refunds"
    assert hits[0]["score"] >= hits[1]["score"]
    assert set(hits[0]) >= {"chunkId", "externalId", "title", "content", "similarity", "metadata"}


async def test_search_is_scoped_by_namespace_and_metadata_filter() -> None:
    async with rag_app() as (_app, client):
        await client.post("/v1/rag/documents", json=doc("a", metadata={"lang": "en"}))
        await client.post("/v1/rag/documents", json=doc("b", metadata={"lang": "id"}))
        await client.post("/v1/rag/documents", json={**doc("c"), "namespace": "other"})
        filtered = await client.post(
            "/v1/rag/search",
            json={"namespace": "acme", "query": "refunds", "filter": {"lang": "id"}},
        )
    assert {h["externalId"] for h in filtered.json()["data"]} == {"b"}


async def test_top_k_is_bounded() -> None:
    async with rag_app(rag_module(max_top_k=3)) as (_app, client):
        response = await client.post(
            "/v1/rag/search", json={"namespace": "acme", "query": "x", "topK": 4}
        )
    assert response.status_code == 422


async def test_search_is_a_cross_module_contract() -> None:
    async with rag_app() as (app, client):
        await client.post("/v1/rag/documents", json=doc())
        hits = await app.state.container.query_bus.execute(
            SearchKnowledge("acme", "shipping warehouse")
        )
    assert hits[0].heading == "Shipping"


# ── Answers ───────────────────────────────────────────────────────────────────
def answering(text: str, prompts: list[str] | None = None) -> FunctionModel:
    def reply(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if prompts is not None:
            prompts.append(str(messages[-1].parts[-1].content))  # type: ignore[union-attr]
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(reply)


async def test_answer_cites_numbered_sources() -> None:
    prompts: list[str] = []
    model = answering("Refunds take 14 days [1]. Invoices go out monthly [9].", prompts)
    async with rag_app(rag_module(model=model)) as (_app, client):
        await client.post("/v1/rag/documents", json=doc())
        response = await client.post(
            "/v1/rag/answer",
            json={"namespace": "acme", "question": "How long do refunds take?", "topK": 3},
        )

    data = response.json()["data"]
    assert data["grounded"] is True
    assert data["answer"].startswith("Refunds take 14 days")
    assert [c["number"] for c in data["citations"]] == [1]  # [9] is not a source: ignored
    assert data["citations"][0]["chunkId"] == data["sources"][0]["chunkId"]
    assert "<sources>" in prompts[0]
    assert prompts[0].endswith("Question: How long do refunds take?")


async def test_nothing_relevant_means_no_model_call() -> None:
    def never(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise AssertionError("the model must not be called")

    module = rag_module(
        model=FunctionModel(never), min_similarity=0.99, no_answer_message="Tidak ditemukan."
    )
    async with rag_app(module) as (_app, client):
        await client.post("/v1/rag/documents", json=doc())
        response = await client.post(
            "/v1/rag/answer", json={"namespace": "acme", "question": "weather in Paris?"}
        )

    data = response.json()["data"]
    assert data == {
        "answer": "Tidak ditemukan.",
        "grounded": False,
        "citations": [],
        "sources": [],
        "model": None,
        "usage": {"inputTokens": 0, "outputTokens": 0, "requests": 0},
    }


async def test_answer_stream() -> None:
    async with rag_app() as (_app, client):  # mock:echo repeats the prompt, citations included
        await client.post("/v1/rag/documents", json=doc())
        response = await client.post(
            "/v1/rag/answer/stream", json={"namespace": "acme", "question": "refunds?"}
        )

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "start"
    assert names[-1] == "done"
    start, done = json.loads(events[0][1]), json.loads(events[-1][1])
    assert start["model"] == "default"
    assert len(start["sources"]) >= 1
    text = "".join(json.loads(data)["text"] for name, data in events if name == "delta")
    assert text == done["answer"]
    assert done["grounded"] is True


async def test_answer_stream_rejects_unknown_model_before_streaming() -> None:
    async with rag_app() as (_app, client):
        response = await client.post(
            "/v1/rag/answer/stream", json={"namespace": "acme", "question": "x", "model": "nope"}
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "LLM_MODEL_UNKNOWN"
