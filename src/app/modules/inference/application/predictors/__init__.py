"""Registered predictors: one route each (`POST /v1/inference/<name>`).

Edit this list per project: rename predictors, point them at other manifest
entries (`model=`), drop the examples you do not need or add new ones.
"""

from typing import Any

from app.modules.inference.application.predictors.base import Predictor
from app.modules.inference.application.predictors.forecast import TimeSeriesForecaster
from app.modules.inference.application.predictors.image_classification import ImageClassifier
from app.modules.inference.application.predictors.object_detection import ObjectDetector
from app.modules.inference.application.predictors.tabular import TabularClassifier


def default_predictors() -> list[Predictor[Any, Any]]:
    return [
        TabularClassifier("tabular-classifier"),
        TimeSeriesForecaster("forecast"),
        ImageClassifier("image-classifier"),
        ObjectDetector("object-detector"),
    ]


__all__ = ["Predictor", "default_predictors"]
