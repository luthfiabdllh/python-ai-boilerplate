"""Envelope, error mapping and X-Request-Id — the contract shared with nest-boilerplate."""

from collections.abc import AsyncIterator

import pytest

from app.shared.utils.ids import is_uuid7
from tests.conftest import make_settings, running_app
from tests.fakes import NotesModule

pytestmark = pytest.mark.anyio

NOTES = {"notes": NotesModule}


async def test_request_id_is_generated_as_uuid7() -> None:
    async with running_app() as (_app, client):
        response = await client.get("/health/live")
    assert is_uuid7(response.headers["x-request-id"])


async def test_well_formed_request_id_is_reused() -> None:
    async with running_app() as (_app, client):
        response = await client.get("/health/live", headers={"X-Request-Id": "bff-123:abc"})
    assert response.headers["x-request-id"] == "bff-123:abc"


@pytest.mark.parametrize("incoming", ["bad id", "x" * 200, "a\tb"])
async def test_malformed_request_id_is_replaced(incoming: str) -> None:
    async with running_app() as (_app, client):
        response = await client.get("/health/live", headers={"X-Request-Id": incoming})
    assert is_uuid7(response.headers["x-request-id"])


async def test_unknown_route_is_route_not_found_with_request_id() -> None:
    async with running_app() as (_app, client):
        response = await client.get("/v1/nothing", headers={"X-Request-Id": "req-1"})
    assert response.status_code == 404
    assert response.json() == {
        "success": False,
        "error": {
            "code": "ROUTE_NOT_FOUND",
            "message": "Cannot GET /v1/nothing",
            "requestId": "req-1",
        },
    }


async def test_wrong_method_is_method_not_allowed() -> None:
    async with running_app(make_settings(modules=["notes"]), NOTES) as (_app, client):
        response = await client.delete("/v1/notes")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "METHOD_NOT_ALLOWED"


async def test_validation_errors_list_camel_case_paths() -> None:
    async with running_app(make_settings(modules=["notes"]), NOTES) as (_app, client):
        response = await client.post("/v1/notes", json={"noteText": 42})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_FAILED"
    assert error["details"] == [{"path": "noteText", "message": "Input should be a valid string"}]


async def test_domain_error_maps_kind_to_status() -> None:
    async with running_app(make_settings(modules=["notes"]), NOTES) as (_app, client):
        missing = await client.get("/v1/notes/n9")
        down = await client.get("/v1/notes/boom/domain")

    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "NOT_FOUND"
    assert down.status_code == 503
    assert down.json()["error"] | {"requestId": None} == {
        "code": "NOTES_DOWN",
        "message": "Notes are down",
        "details": {"retry": True},
        "requestId": None,
    }


async def test_unexpected_error_is_500_without_leaking_the_message() -> None:
    async with running_app(make_settings(modules=["notes"]), NOTES) as (_app, client):
        response = await client.get("/v1/notes/boom/crash", headers={"X-Request-Id": "req-500"})
    assert response.status_code == 500
    assert response.headers["x-request-id"] == "req-500"
    assert response.json() == {
        "success": False,
        "error": {
            "code": "INTERNAL_ERROR",
            "message": "Internal server error",
            "requestId": "req-500",
        },
    }


async def test_docs_are_off_in_production_by_default() -> None:
    settings = make_settings(app_env="production", api_keys=["k"])
    async with running_app(settings) as (_app, client):
        assert (await client.get("/openapi.json")).status_code == 404
        assert (await client.get("/docs")).status_code == 404


async def test_openapi_documents_the_envelope() -> None:
    async with running_app(make_settings(modules=["notes"]), NOTES) as (_app, client):
        schema = (await client.get("/openapi.json")).json()
    create = schema["paths"]["/v1/notes"]["post"]
    assert "ApiResponse_NoteOut_" in str(create["responses"]["201"])
    assert "ApiErrorResponse" in str(create["responses"]["401"])


async def test_oversized_bodies_are_rejected_before_reading() -> None:
    settings = make_settings(modules=["notes"], max_request_bytes=2_048)
    async with running_app(settings, NOTES) as (_app, client):
        declared = await client.post(
            "/v1/notes", json={"noteText": "x" * 4_000}, headers={"X-Request-Id": "big-1"}
        )

        async def chunks() -> AsyncIterator[bytes]:  # no Content-Length: counted while streaming
            for _ in range(10):
                yield b"x" * 1_000

        streamed = await client.post(
            "/v1/notes", content=chunks(), headers={"content-type": "application/json"}
        )
        small = await client.post("/v1/notes", json={"noteText": "fine"})

    assert declared.status_code == 413
    assert declared.json()["error"] == {
        "code": "PAYLOAD_TOO_LARGE",
        "message": "The request body is too large.",
        "details": {"maxBytes": 2_048},
        "requestId": "big-1",
    }
    assert streamed.status_code == 413
    assert small.status_code == 201
