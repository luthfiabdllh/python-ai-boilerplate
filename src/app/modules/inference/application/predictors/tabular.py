"""Classification from named features (scikit-learn, XGBoost, LightGBM → ONNX).

Manifest metadata: `features` (input order) and `labels` (class order).
The model's last output must be the probabilities `(n, len(labels))`
(skl2onnx with `zipmap=False` emits `[label, probabilities]`).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import Field

from app.modules.inference.application.ports import Session, Tensor, first_input, float_tensor
from app.modules.inference.application.predictors.base import (
    IoModel,
    Predictor,
    invalid_input,
    require,
)
from app.modules.inference.domain.manifest import ModelEntry
from app.modules.inference.domain.ops import as_probabilities


class TabularInput(IoModel):
    rows: list[dict[str, float]] = Field(
        min_length=1,
        max_length=1_000,
        description="One object per prediction: feature name → value.",
    )


class TabularPrediction(IoModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class TabularOutput(IoModel):
    predictions: list[TabularPrediction]


class TabularClassifier(Predictor[TabularInput, TabularOutput]):
    """Classifies rows of named features."""

    task = "tabular-classification"
    input_type = TabularInput
    output_type = TabularOutput

    def check(self, entry: ModelEntry, session: Session) -> None:
        features = require(entry.metadata, "features", list)
        require(entry.metadata, "labels", list)
        width = first_input(session).shape[-1]
        if isinstance(width, int) and width != len(features):
            raise ValueError(f"model expects {width} features, manifest lists {len(features)}")

    def warmup_input(self, entry: ModelEntry, session: Session) -> Mapping[str, Tensor]:
        return {
            first_input(session).name: np.zeros((1, len(entry.metadata["features"])), np.float32)
        }

    def predict(self, entry: ModelEntry, session: Session, data: TabularInput) -> TabularOutput:
        features: list[str] = entry.metadata["features"]
        labels: list[str] = entry.metadata["labels"]
        for index, row in enumerate(data.rows):
            missing = [f for f in features if f not in row]
            unknown = sorted(set(row) - set(features))
            if missing or unknown:
                raise invalid_input(
                    f"rows[{index}] does not match the model features.",
                    {"missing": missing, "unknown": unknown, "expected": features},
                )
        matrix = float_tensor([[row[f] for f in features] for row in data.rows])
        if not np.isfinite(matrix).all():
            raise invalid_input("Feature values must be finite numbers.")

        outputs = session.run(None, {first_input(session).name: matrix})
        probabilities = as_probabilities(np.asarray(outputs[-1]).reshape(len(data.rows), -1))
        if probabilities.shape[1] != len(labels):
            raise RuntimeError(f"{probabilities.shape[1]} probabilities for {len(labels)} labels")
        return TabularOutput(
            predictions=[
                TabularPrediction(
                    label=labels[int(p.argmax())],
                    confidence=round(float(p.max()), 6),
                    probabilities={
                        label: round(float(v), 6) for label, v in zip(labels, p, strict=True)
                    },
                )
                for p in probabilities
            ]
        )

    def mock_metadata(self) -> dict[str, Any]:
        return {
            "features": ["feature_1", "feature_2", "feature_3", "feature_4"],
            "labels": ["low", "medium", "high"],
        }

    def mock_run(self, entry: ModelEntry, inputs: Mapping[str, Tensor]) -> list[Tensor]:
        x = next(iter(inputs.values()))
        score = np.tanh(x.mean(axis=1, keepdims=True) / 10)
        logits = np.concatenate([-score, np.zeros_like(score), score], axis=1)
        return [logits.argmax(axis=1), logits]
