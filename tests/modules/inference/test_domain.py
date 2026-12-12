import numpy as np
import pytest

from app.modules.inference.domain.manifest import Manifest, ModelEntry
from app.modules.inference.domain.ops import (
    as_probabilities,
    letterbox_geometry,
    nms,
    softmax,
    xywh_to_xyxy,
)
from app.shared.domain.errors import ValidationError

SHA = "a" * 64


def test_softmax_and_probabilities() -> None:
    probabilities = softmax(np.asarray([[1.0, 2.0, 3.0]]))
    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities.argmax() == 2
    already = np.asarray([[0.2, 0.8]], np.float32)
    assert np.array_equal(as_probabilities(already), already)  # kept as is
    assert as_probabilities(np.asarray([[2.0, -1.0]])).sum() == pytest.approx(1.0)


def test_letterbox_maps_boxes_back() -> None:
    geometry, (w, h) = letterbox_geometry(800, 600, (320, 320))
    assert (w, h) == (320, 240)
    assert geometry.pad_y == 40
    box_in_model = np.asarray([[0, 40, 320, 280]], np.float32)  # the whole image, padded
    assert geometry.to_original(box_in_model).tolist() == [[0, 0, 800, 600]]


def test_nms_is_class_aware() -> None:
    boxes = xywh_to_xyxy(
        np.asarray([[10, 10, 10, 10], [11, 11, 10, 10], [11, 11, 10, 10]], np.float32)
    )
    scores = np.asarray([0.9, 0.8, 0.7], np.float32)
    classes = np.asarray([0, 0, 1], np.int64)
    assert nms(boxes, scores, classes, iou_threshold=0.5) == [0, 2]


def test_manifest_parsing() -> None:
    manifest = Manifest.parse(
        {"models": [{"name": "m", "version": "1", "file": "m/1/model.onnx", "sha256": SHA.upper()}]}
    )
    assert manifest.models["m"] == ModelEntry("m", "1", "m/1/model.onnx", SHA, {})


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"name": "m", "version": "1", "file": "x.onnx"}, "missing 'sha256'"),
        ({"name": "m", "version": "1", "file": "x.onnx", "sha256": "nope"}, "invalid sha256"),
        ({"name": "m", "version": "1", "file": "../etc/x", "sha256": SHA}, "unsafe file path"),
        ({"name": "m", "version": "1", "file": "/abs/x", "sha256": SHA}, "unsafe file path"),
    ],
)
def test_invalid_manifest_entries(entry: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Manifest.parse({"models": [entry]})
