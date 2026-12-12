import hashlib
import io
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnx
from fastapi import FastAPI
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from app.modules.inference.application.ports import ModelRuntime, ModelStore
from app.modules.inference.application.predictors import Predictor
from app.modules.inference.module import InferenceModule
from app.modules.inference.settings import InferenceSettings
from tests.conftest import make_settings, running_app


@asynccontextmanager
async def inference_app(
    *,
    predictors: list[Predictor[Any, Any]] | None = None,
    store: ModelStore | None = None,
    runtime: ModelRuntime | None = None,
    **settings: Any,
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    module = InferenceModule(
        InferenceSettings(_env_file=None, **settings),
        predictors=predictors,
        store=store,
        runtime=runtime,
    )
    app_settings = make_settings(modules=["inference"])
    async with running_app(app_settings, {"inference": lambda: module}) as app:
        yield app


def png(width: int = 64, height: int = 48, color: tuple[int, int, int] = (200, 200, 200)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, "PNG")
    return buffer.getvalue()


def softmax_classifier(weights: Sequence[Sequence[float]]) -> bytes:
    """A real ONNX model: probabilities = softmax(X @ W), X is (n, features)."""
    w = np.asarray(weights, dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["logits"]),
            helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        ],
        "classifier",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, w.shape[0]])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, w.shape[1]])],
        initializer=[numpy_helper.from_array(w, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return bytes(model.SerializeToString())


def write_model(
    directory: Path, name: str, model: bytes, metadata: dict[str, Any], version: str = "1.0.0"
) -> str:
    """Writes the file + a manifest entry (merging other entries); returns its sha256."""
    relative = f"{name}/{version}/model.onnx"
    (directory / relative).parent.mkdir(parents=True, exist_ok=True)
    (directory / relative).write_bytes(model)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"models": []}
    sha = hashlib.sha256(model).hexdigest()
    entry = {
        "name": name,
        "version": version,
        "file": relative,
        "sha256": sha,
        "metadata": metadata,
    }
    manifest["models"] = [m for m in manifest["models"] if m["name"] != name] + [entry]
    manifest_path.write_text(json.dumps(manifest))
    return sha
