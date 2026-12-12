import pytest

from app.core.modules import MissingExtraError, UnknownModuleError
from app.main import create_app
from tests.conftest import make_settings, running_app
from tests.fakes import NotesModule

pytestmark = pytest.mark.anyio


async def test_enabled_module_registers_routes_handlers_events_and_lifespan() -> None:
    module = NotesModule()
    settings = make_settings(modules=["notes"])

    async with running_app(settings, {"notes": lambda: module}) as (_app, client):
        assert module.started

        created = await client.post("/v1/notes", json={"noteText": "hello"})
        assert created.status_code == 201
        assert created.json() == {"success": True, "data": {"noteId": "n1"}}

        read = await client.get("/v1/notes/n1")
        assert read.json() == {"success": True, "data": "hello"}
        assert [event.text for event in module.seen_events] == ["hello"]

    assert module.stopped


async def test_snake_case_input_is_accepted() -> None:
    settings = make_settings(modules=["notes"])
    async with running_app(settings, {"notes": NotesModule}) as (_app, client):
        response = await client.post("/v1/notes", json={"note_text": "hi"})
    assert response.status_code == 201


async def test_disabled_module_is_neither_loaded_nor_routed() -> None:
    def must_not_load() -> NotesModule:
        raise AssertionError("disabled module was imported")

    async with running_app(make_settings(modules=[]), {"notes": must_not_load}) as (_app, client):
        response = await client.get("/v1/notes/n1")
        ready = await client.get("/health/ready")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "ROUTE_NOT_FOUND"
    assert "notes" not in ready.json()["details"]


def test_unknown_module_fails_fast() -> None:
    with pytest.raises(UnknownModuleError, match="nope"):
        create_app(make_settings(modules=["nope"]), available_modules={"notes": NotesModule})


def test_modules_env_is_a_csv_list() -> None:
    settings = make_settings(modules="Notes, rag,,notes")
    assert settings.modules == ["notes", "rag"]


def test_missing_extra_names_the_extra_to_install() -> None:
    def needs_sqlalchemy() -> NotesModule:
        raise ModuleNotFoundError("No module named 'sqlalchemy'", name="sqlalchemy")

    with pytest.raises(MissingExtraError, match=r"uv sync --extra notes"):
        create_app(make_settings(modules=["notes"]), available_modules={"notes": needs_sqlalchemy})
