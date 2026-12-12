"""Real ONNX Runtime + local and S3 stores (S3 emulated in-process by moto)."""

from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from app.modules.inference.application.predictors.tabular import TabularClassifier
from app.modules.inference.domain.manifest import ModelEntry
from app.modules.inference.infrastructure.stores import LocalModelStore, S3ModelStore
from app.shared.domain.errors import DomainError
from tests.modules.inference.conftest import inference_app, softmax_classifier, write_model

pytestmark = pytest.mark.anyio

METADATA = {"features": ["x", "y"], "labels": ["left", "right"]}
# x pushes towards "left", y towards "right".
MODEL = softmax_classifier([[4.0, -4.0], [-4.0, 4.0]])


async def test_real_onnx_model_from_a_local_folder(tmp_path: Path) -> None:
    write_model(tmp_path, "tabular-classifier", MODEL, METADATA)
    async with inference_app(
        predictors=[TabularClassifier("tabular-classifier")],
        model_source="local",
        model_dir=tmp_path,
    ) as (_app, client):
        response = await client.post(
            "/v1/inference/tabular-classifier",
            json={"rows": [{"x": 1, "y": 0}, {"x": 0, "y": 1}]},
        )
    predictions = response.json()["data"]["output"]["predictions"]
    assert [p["label"] for p in predictions] == ["left", "right"]
    assert predictions[0]["confidence"] > 0.99
    assert response.json()["data"]["version"] == "1.0.0"


async def test_tampered_file_never_loads(tmp_path: Path) -> None:
    write_model(tmp_path, "tabular-classifier", MODEL, METADATA)
    (tmp_path / "tabular-classifier/1.0.0/model.onnx").write_bytes(MODEL + b"tampered")
    async with inference_app(
        predictors=[TabularClassifier("tabular-classifier")],
        model_source="local",
        model_dir=tmp_path,
    ) as (_app, client):
        models = (await client.get("/v1/inference/models")).json()["data"]
    assert models[0]["status"] == "not_loaded"
    assert models[0]["error"].startswith("INFERENCE_CHECKSUM_MISMATCH")


async def test_reload_picks_up_a_new_version(tmp_path: Path) -> None:
    write_model(tmp_path, "tabular-classifier", MODEL, METADATA)
    async with inference_app(
        predictors=[TabularClassifier("tabular-classifier")],
        model_source="local",
        model_dir=tmp_path,
    ) as (_app, client):
        flipped = softmax_classifier([[-4.0, 4.0], [4.0, -4.0]])
        write_model(tmp_path, "tabular-classifier", flipped, METADATA, version="2.0.0")
        reloaded = (await client.post("/v1/inference/models/reload", json={})).json()["data"][0]
        response = await client.post(
            "/v1/inference/tabular-classifier", json={"rows": [{"x": 1, "y": 0}]}
        )

    assert reloaded["change"] == "loaded"
    assert reloaded["version"] == "2.0.0"
    assert response.json()["data"]["output"]["predictions"][0]["label"] == "right"


def test_s3_store_downloads_verifies_and_caches(tmp_path: Path) -> None:
    source = tmp_path / "bucket"
    sha = write_model(source, "tabular-classifier", MODEL, METADATA)
    cache = tmp_path / "cache"
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="models")
        for path in source.rglob("*"):
            if path.is_file():
                client.upload_file(
                    str(path), "models", f"prod/{path.relative_to(source).as_posix()}"
                )
        store = S3ModelStore(
            client, bucket="models", prefix="prod/", manifest="manifest.json", cache_dir=cache
        )

        entry = store.manifest().models["tabular-classifier"]
        assert entry.sha256 == sha
        path = store.fetch(entry)
        assert path.read_bytes() == MODEL

        client.delete_object(Bucket="models", Key="prod/tabular-classifier/1.0.0/model.onnx")
        assert store.fetch(entry) == path  # served from the verified cache

        wrong = ModelEntry(entry.name, entry.version, "other.onnx", "0" * 64, entry.metadata)
        client.put_object(Bucket="models", Key="prod/other.onnx", Body=b"corrupt")
        with pytest.raises(DomainError, match="SHA-256"):
            store.fetch(wrong)
        assert not (cache / "other.onnx").exists()
        assert not (cache / "other.onnx.part").exists()


def test_local_store_reads_manifest(tmp_path: Path) -> None:
    write_model(tmp_path, "m", MODEL, METADATA)
    store = LocalModelStore(tmp_path, "manifest.json")
    assert store.fetch(store.manifest().models["m"]).exists()
