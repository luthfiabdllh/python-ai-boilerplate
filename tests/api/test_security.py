import pytest
from pydantic import ValidationError

from tests.conftest import make_settings, running_app
from tests.fakes import NotesModule

pytestmark = pytest.mark.anyio

NOTES = {"notes": NotesModule}


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-Api-Key": "wrong"}, {"X-Api-Key": ""}],
    ids=["missing", "wrong", "empty"],
)
async def test_v1_rejects_missing_or_invalid_key(headers: dict[str, str]) -> None:
    settings = make_settings(modules=["notes"], api_keys="old-key,new-key")
    async with running_app(settings, NOTES) as (_app, client):
        response = await client.get("/v1/notes/n1", headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "API_KEY_INVALID"


@pytest.mark.parametrize("key", ["old-key", "new-key"])
async def test_v1_accepts_every_configured_key(key: str) -> None:
    settings = make_settings(modules=["notes"], api_keys="old-key,new-key")
    async with running_app(settings, NOTES) as (_app, client):
        response = await client.get("/v1/notes/n1", headers={"X-Api-Key": key})
    assert response.status_code == 404  # authenticated; the note just doesn't exist


async def test_health_needs_no_key() -> None:
    async with running_app(make_settings(api_keys="k")) as (_app, client):
        assert (await client.get("/health/live")).status_code == 200
        assert (await client.get("/health/ready")).status_code == 200


async def test_v1_is_open_without_keys_outside_production() -> None:
    async with running_app(make_settings(modules=["notes"]), NOTES) as (_app, client):
        assert (await client.get("/v1/notes/n1")).status_code == 404


def test_production_requires_api_keys() -> None:
    with pytest.raises(ValidationError, match="API_KEYS is required in production"):
        make_settings(app_env="production")
