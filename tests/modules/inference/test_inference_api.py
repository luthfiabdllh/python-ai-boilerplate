"""HTTP contract of the inference module (mock source: no model files)."""

import threading
from collections.abc import Mapping

import pytest

from app.modules.inference.application.ports import Session, Tensor
from app.modules.inference.application.predictors.tabular import (
    TabularClassifier,
    TabularInput,
    TabularOutput,
)
from app.modules.inference.domain.manifest import ModelEntry
from tests.modules.inference.conftest import inference_app, png

pytestmark = pytest.mark.anyio

FEATURES = {"feature_1": 5, "feature_2": 9, "feature_3": 1, "feature_4": 3}


async def test_tabular_classification() -> None:
    async with inference_app() as (_app, client):
        response = await client.post(
            "/v1/inference/tabular-classifier", json={"rows": [FEATURES, FEATURES]}
        )
    data = response.json()["data"]
    assert data["predictor"] == "tabular-classifier"
    assert data["version"] == "mock"
    predictions = data["output"]["predictions"]
    assert len(predictions) == 2
    assert predictions[0]["label"] in {"low", "medium", "high"}
    assert sum(predictions[0]["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert data["durationMs"] >= 0


@pytest.mark.parametrize(
    ("rows", "detail"),
    [
        ([{"feature_1": 1}], "missing"),
        ([{**FEATURES, "extra": 1}], "unknown"),
    ],
)
async def test_tabular_feature_names_must_match(rows: list[dict[str, float]], detail: str) -> None:
    async with inference_app() as (_app, client):
        response = await client.post("/v1/inference/tabular-classifier", json={"rows": rows})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "INFERENCE_INPUT_INVALID"
    assert error["details"][detail]


async def test_forecast() -> None:
    history = [{"value": float(i)} for i in range(12)]
    async with inference_app() as (_app, client):
        ok = await client.post("/v1/inference/forecast", json={"history": history})
        short = await client.post("/v1/inference/forecast", json={"history": history[:3]})
    assert ok.json()["data"]["output"] == {
        "target": "value",
        "points": [{"step": i, "value": 11.0 + i} for i in range(1, 7)],
    }
    assert short.status_code == 422
    assert short.json()["error"]["details"] == {"expected": 12, "received": 3}


async def test_image_classification_with_query_options() -> None:
    async with inference_app() as (_app, client):
        response = await client.post(
            "/v1/inference/image-classifier",
            params={"topK": 2},
            files={"file": ("bright.png", png(color=(250, 250, 250)), "image/png")},
        )
    output = response.json()["data"]["output"]
    assert output["label"] == "document"
    assert len(output["top"]) == 2


async def test_object_detection_maps_boxes_to_the_uploaded_image() -> None:
    async with inference_app() as (_app, client):
        response = await client.post(
            "/v1/inference/object-detector",
            files={"file": ("scene.png", png(800, 600), "image/png")},
        )
    output = response.json()["data"]["output"]
    assert (output["imageWidth"], output["imageHeight"]) == (800, 600)
    assert output["counts"] == {"person": 1}  # duplicate removed by NMS, noise below threshold
    box = output["detections"][0]["box"]
    assert box == {"x1": 300.0, "y1": 166.67, "x2": 500.0, "y2": 433.33}


@pytest.mark.parametrize(
    ("upload", "status"),
    [
        (("x.png", b"not an image", "image/png"), 422),
        (("x.txt", b"hello", "text/plain"), 422),
        (("big.png", b"\x89PNG" + b"0" * 3_000, "image/png"), 413),  # size checked first
    ],
)
async def test_bad_uploads(upload: tuple[str, bytes, str], status: int) -> None:
    async with inference_app(max_image_bytes=2_000) as (_app, client):
        response = await client.post("/v1/inference/image-classifier", files={"file": upload})
    assert response.status_code == status
    assert response.json()["error"]["code"] == "INFERENCE_IMAGE_INVALID"


async def test_models_list_reload_and_predictors() -> None:
    async with inference_app() as (_app, client):
        models = (await client.get("/v1/inference/models")).json()["data"]
        reloaded = (
            await client.post("/v1/inference/models/reload", json={"predictors": ["forecast"]})
        ).json()
        unknown = await client.post("/v1/inference/models/reload", json={"predictors": ["nope"]})
        predictors = (await client.get("/v1/inference/predictors")).json()["data"]

    assert {m["predictor"]: m["status"] for m in models} == {
        "tabular-classifier": "loaded",
        "forecast": "loaded",
        "image-classifier": "loaded",
        "object-detector": "loaded",
    }
    changes = {m["predictor"]: m["change"] for m in reloaded["data"]}
    assert changes["forecast"] == "unchanged"
    assert changes["tabular-classifier"] == "none"  # not part of this reload
    assert unknown.status_code == 404
    kinds = {p["name"]: p["input"] for p in predictors}
    assert kinds["object-detector"] == "image"
    assert kinds["forecast"] == "json"


async def test_missing_model_means_503_and_not_ready() -> None:
    class Partial(TabularClassifier):
        def check(self, entry: ModelEntry, session: Session) -> None:
            raise ValueError("incompatible")

    async with inference_app(predictors=[Partial("tabular-classifier")]) as (_app, client):
        response = await client.post("/v1/inference/tabular-classifier", json={"rows": [FEATURES]})
        ready = await client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "INFERENCE_MODEL_NOT_LOADED"
    assert ready.status_code == 503
    assert "incompatible" in ready.json()["error"]["inference"]["tabular-classifier"]


async def test_slow_inference_times_out() -> None:
    release = threading.Event()

    class Slow(TabularClassifier):
        def predict(self, entry: ModelEntry, session: Session, data: TabularInput) -> TabularOutput:
            release.wait(5)
            return super().predict(entry, session, data)

        def mock_run(self, entry: ModelEntry, inputs: Mapping[str, Tensor]) -> list[Tensor]:
            return super().mock_run(entry, inputs)

    async with inference_app(predictors=[Slow("tabular-classifier")], timeout_seconds=0.05) as (
        _app,
        client,
    ):
        response = await client.post("/v1/inference/tabular-classifier", json={"rows": [FEATURES]})
        release.set()
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "INFERENCE_TIMEOUT"


async def test_routes_are_typed_in_openapi() -> None:
    async with inference_app() as (_app, client):
        schema = (await client.get("/openapi.json")).json()
    paths = schema["paths"]
    tabular = paths["/v1/inference/tabular-classifier"]["post"]
    assert "TabularInput" in str(tabular["requestBody"])
    image = paths["/v1/inference/image-classifier"]["post"]
    assert "multipart/form-data" in image["requestBody"]["content"]
    assert {p["name"] for p in image["parameters"]} == {"topK"}
