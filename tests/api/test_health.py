import pytest

from tests.conftest import make_settings, running_app
from tests.fakes import NotesModule

pytestmark = pytest.mark.anyio


async def test_live_reports_version() -> None:
    async with running_app(make_settings(app_version="1.2.3")) as (_app, client):
        response = await client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "1.2.3"}


async def test_ready_without_modules_is_ok() -> None:
    async with running_app() as (_app, client):
        response = await client.get("/health/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "info": {}, "error": {}, "details": {}}


async def test_ready_aggregates_module_checks() -> None:
    module = NotesModule()
    settings = make_settings(modules=["notes"])
    async with running_app(settings, {"notes": lambda: module}) as (_app, client):
        up = await client.get("/health/ready")
        module.healthy = False
        down = await client.get("/health/ready")

    assert up.status_code == 200
    assert up.json()["info"] == {"notes": {"status": "up", "notes": 0}}
    assert down.status_code == 503
    assert down.json()["status"] == "error"
    assert down.json()["error"] == {"notes": {"status": "down", "notes": 0}}
