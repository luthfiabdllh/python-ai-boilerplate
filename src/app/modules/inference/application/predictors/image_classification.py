"""Image classification (e.g. a fine-tuned MobileNet/EfficientNet/ViT → ONNX).

Manifest metadata: `labels`, optional `input_size` `[h, w]` (default
224x224), `mean` / `std` (default ImageNet; `null` = only scale to 0..1).
Input tensor `(1, 3, h, w)`; the first output holds one score per label.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import Field

from app.modules.inference.application.ports import Session, Tensor, first_input
from app.modules.inference.application.predictors.base import (
    ImageInput,
    IoModel,
    Predictor,
    require,
)
from app.modules.inference.application.predictors.images import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    decode,
    input_size,
    to_nchw,
)
from app.modules.inference.domain.manifest import ModelEntry
from app.modules.inference.domain.ops import as_probabilities

DEFAULT_SIZE = (224, 224)


class ClassifyImageParams(IoModel):
    top_k: int = Field(default=3, ge=1, le=20, description="How many labels to return.")


class LabelScore(IoModel):
    label: str
    confidence: float


class ClassifyImageOutput(IoModel):
    label: str
    confidence: float
    top: list[LabelScore]


class ImageClassifier(Predictor[ImageInput[ClassifyImageParams], ClassifyImageOutput]):
    """Classifies an uploaded image."""

    task = "image-classification"
    input_kind = "image"
    input_type = ClassifyImageParams
    output_type = ClassifyImageOutput

    def _normalisation(self, entry: ModelEntry) -> tuple[Any, Any]:
        mean = entry.metadata.get("mean", IMAGENET_MEAN)
        std = entry.metadata.get("std", IMAGENET_STD)
        return mean, std

    def check(self, entry: ModelEntry, session: Session) -> None:
        require(entry.metadata, "labels", list)

    def warmup_input(self, entry: ModelEntry, session: Session) -> Mapping[str, Tensor]:
        h, w = input_size(dict(entry.metadata), DEFAULT_SIZE)
        return {first_input(session).name: np.zeros((1, 3, h, w), np.float32)}

    def predict(
        self, entry: ModelEntry, session: Session, data: ImageInput[ClassifyImageParams]
    ) -> ClassifyImageOutput:
        labels: list[str] = entry.metadata["labels"]
        h, w = input_size(dict(entry.metadata), DEFAULT_SIZE)
        image = decode(data.data).resize((w, h))
        mean, std = self._normalisation(entry)
        scores = session.run(None, {first_input(session).name: to_nchw(image, mean, std)})[0]
        probabilities = as_probabilities(np.asarray(scores).reshape(1, -1))[0]
        order = probabilities.argsort()[::-1][: data.params.top_k]
        top = [
            LabelScore(label=labels[i], confidence=round(float(probabilities[i]), 6)) for i in order
        ]
        return ClassifyImageOutput(label=top[0].label, confidence=top[0].confidence, top=top)

    def mock_metadata(self) -> dict[str, Any]:
        return {"labels": ["document", "photo", "screenshot"], "input_size": list(DEFAULT_SIZE)}

    def mock_run(self, entry: ModelEntry, inputs: Mapping[str, Tensor]) -> list[Tensor]:
        # Brightness decides the class: deterministic and easy to test.
        mean = float(next(iter(inputs.values())).mean())
        return [np.asarray([[mean, -mean, 0.0]], dtype=np.float32) * 4]
