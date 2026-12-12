"""Numeric building blocks of the predictors (pure NumPy, no runtime)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float32]


def softmax(logits: NDArray[np.floating], axis: int = -1) -> FloatArray:
    shifted = logits - logits.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=axis, keepdims=True)).astype(np.float32)


def as_probabilities(scores: NDArray[np.floating]) -> FloatArray:
    """Model outputs → probabilities: kept when they already sum to 1, else softmax."""
    scores = scores.astype(np.float32)
    sums = scores.sum(axis=-1)
    if np.all(scores >= 0) and np.allclose(sums, 1.0, atol=1e-3):
        return scores.astype(np.float32)
    return softmax(scores)


@dataclass(frozen=True)
class Letterbox:
    """How an image was fitted into the model input (to map boxes back)."""

    scale: float
    pad_x: float
    pad_y: float

    def to_original(self, boxes: FloatArray) -> FloatArray:
        """xyxy boxes in model pixels → original image pixels."""
        out = boxes.copy()
        out[:, [0, 2]] = (out[:, [0, 2]] - self.pad_x) / self.scale
        out[:, [1, 3]] = (out[:, [1, 3]] - self.pad_y) / self.scale
        return out


def letterbox_geometry(
    width: int, height: int, size: tuple[int, int]
) -> tuple[Letterbox, tuple[int, int]]:
    """Scale that fits (width, height) into size=(h, w) keeping the aspect ratio,
    centred with padding. Returns the geometry and the resized (w, h)."""
    target_h, target_w = size
    scale = min(target_w / width, target_h / height)
    new_w, new_h = round(width * scale), round(height * scale)
    return Letterbox(scale, (target_w - new_w) / 2, (target_h - new_h) / 2), (new_w, new_h)


def xywh_to_xyxy(boxes: FloatArray) -> FloatArray:
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1).astype(np.float32)


def iou(box: FloatArray, others: FloatArray) -> FloatArray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    ratio: FloatArray = (inter / np.maximum(area + areas - inter, 1e-9)).astype(np.float32)
    return ratio


def nms(
    boxes: FloatArray, scores: FloatArray, classes: NDArray[np.int64], iou_threshold: float
) -> list[int]:
    """Class-aware non-maximum suppression; indexes kept, best score first."""
    keep: list[int] = []
    order = scores.argsort()[::-1]
    while order.size:
        best, rest = int(order[0]), order[1:]
        keep.append(best)
        same_class = classes[rest] == classes[best]
        overlaps = iou(boxes[best], boxes[rest]) > iou_threshold
        order = rest[~(same_class & overlaps)]
    return keep
