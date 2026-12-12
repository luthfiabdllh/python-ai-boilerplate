"""Object detection, YOLOv8/v11 ONNX export layout (`yolo export format=onnx`).

Manifest metadata: `labels`, optional `input_size` `[h, w]` (default
640x640), `confidence` and `iou` defaults. Input `(1, 3, h, w)` letterboxed
RGB in 0..1; output `(1, 4 + len(labels), N)` with `cx, cy, w, h` in model
pixels followed by one score per class. Boxes are returned in the pixels of
the uploaded image.
"""

from collections import Counter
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
    decode,
    input_size,
    letterbox,
    to_nchw,
)
from app.modules.inference.domain.manifest import ModelEntry
from app.modules.inference.domain.ops import nms, xywh_to_xyxy

DEFAULT_SIZE = (640, 640)


class DetectParams(IoModel):
    confidence: float | None = Field(
        default=None, ge=0, le=1, description="Minimum score. Empty = model default."
    )
    iou: float | None = Field(
        default=None, ge=0, le=1, description="NMS overlap threshold. Empty = model default."
    )
    max_detections: int = Field(default=100, ge=1, le=1_000)


class Box(IoModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(IoModel):
    label: str
    confidence: float
    box: Box


class DetectOutput(IoModel):
    image_width: int
    image_height: int
    detections: list[Detection]
    counts: dict[str, int]


class ObjectDetector(Predictor[ImageInput[DetectParams], DetectOutput]):
    """Detects objects in an uploaded image (boxes, labels, counts)."""

    task = "object-detection"
    input_kind = "image"
    input_type = DetectParams
    output_type = DetectOutput

    def check(self, entry: ModelEntry, session: Session) -> None:
        require(entry.metadata, "labels", list)

    def warmup_input(self, entry: ModelEntry, session: Session) -> Mapping[str, Tensor]:
        h, w = input_size(dict(entry.metadata), DEFAULT_SIZE)
        return {first_input(session).name: np.zeros((1, 3, h, w), np.float32)}

    def predict(
        self, entry: ModelEntry, session: Session, data: ImageInput[DetectParams]
    ) -> DetectOutput:
        m = entry.metadata
        labels: list[str] = m["labels"]
        params = data.params
        confidence = (
            params.confidence if params.confidence is not None else float(m.get("confidence", 0.25))
        )
        iou = params.iou if params.iou is not None else float(m.get("iou", 0.45))

        image = decode(data.data)
        canvas, geometry = letterbox(image, input_size(dict(m), DEFAULT_SIZE))
        output = np.asarray(session.run(None, {first_input(session).name: to_nchw(canvas)})[0])
        predictions = output[0].T  # (N, 4 + classes)
        if predictions.shape[1] != 4 + len(labels):
            raise RuntimeError(
                f"output has {predictions.shape[1] - 4} classes, manifest {len(labels)}"
            )

        scores = predictions[:, 4:].max(axis=1)
        mask = scores >= confidence
        boxes = xywh_to_xyxy(predictions[mask, :4].astype(np.float32))
        scores, classes = scores[mask], predictions[mask, 4:].argmax(axis=1).astype(np.int64)
        keep = nms(boxes, scores, classes, iou)[: params.max_detections]
        boxes = geometry.to_original(boxes[keep]) if keep else boxes[:0]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image.width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image.height)

        detections = [
            Detection(
                label=labels[int(classes[i])],
                confidence=round(float(scores[i]), 6),
                box=Box(
                    **{
                        k: round(float(v), 2)
                        for k, v in zip(("x1", "y1", "x2", "y2"), box, strict=True)
                    }
                ),
            )
            for i, box in zip(keep, boxes, strict=True)
        ]
        return DetectOutput(
            image_width=image.width,
            image_height=image.height,
            detections=detections,
            counts=dict(Counter(d.label for d in detections)),
        )

    def mock_metadata(self) -> dict[str, Any]:
        return {
            "labels": ["person", "vehicle"],
            "input_size": [320, 320],
            "confidence": 0.25,
            "iou": 0.45,
        }

    def mock_run(self, entry: ModelEntry, inputs: Mapping[str, Tensor]) -> list[Tensor]:
        # A confident `person` in the centre, a duplicate NMS must drop, noise below threshold.
        h, w = input_size(dict(entry.metadata), DEFAULT_SIZE)
        candidates = [
            [w / 2, h / 2, w / 4, h / 3, 0.9, 0.05],
            [w / 2 + 2, h / 2 + 2, w / 4, h / 3, 0.8, 0.05],
            [w / 5, h / 5, w / 10, h / 10, 0.05, 0.1],
        ]
        return [np.asarray(candidates, dtype=np.float32).T[np.newaxis]]
