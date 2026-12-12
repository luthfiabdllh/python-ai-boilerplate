"""Multi-step forecast from a window of past observations.

Manifest metadata: `features` (per time step, input order), `window` (steps
of history), `horizon` (steps predicted) and `target` (what is predicted).
The model input is either flat `(1, window x features)` — scikit-learn,
gradient boosting — or a sequence `(1, window, features)` — LSTM, TCN; the
predictor follows the input rank. The output holds `horizon` values.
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


class ForecastInput(IoModel):
    history: list[dict[str, float]] = Field(
        min_length=1, description="Past observations, oldest first, exactly `window` of them."
    )


class ForecastPoint(IoModel):
    step: int = Field(description="1 = the next step after the last observation.")
    value: float


class ForecastOutput(IoModel):
    target: str
    points: list[ForecastPoint]


class TimeSeriesForecaster(Predictor[ForecastInput, ForecastOutput]):
    """Forecasts the next `horizon` steps of a time series."""

    task = "time-series-forecast"
    input_type = ForecastInput
    output_type = ForecastOutput

    def check(self, entry: ModelEntry, session: Session) -> None:
        require(entry.metadata, "features", list)
        require(entry.metadata, "window", int)
        require(entry.metadata, "horizon", int)
        require(entry.metadata, "target", str)

    def _tensor(self, entry: ModelEntry, session: Session, rows: list[list[float]]) -> Tensor:
        window = np.asarray(rows, dtype=np.float32)[np.newaxis]  # (1, window, features)
        return window if len(first_input(session).shape) == 3 else window.reshape(1, -1)

    def warmup_input(self, entry: ModelEntry, session: Session) -> Mapping[str, Tensor]:
        m = entry.metadata
        zeros = [[0.0] * len(m["features"]) for _ in range(m["window"])]
        return {first_input(session).name: self._tensor(entry, session, zeros)}

    def predict(self, entry: ModelEntry, session: Session, data: ForecastInput) -> ForecastOutput:
        m = entry.metadata
        features: list[str] = m["features"]
        if len(data.history) != m["window"]:
            raise invalid_input(
                f"history must have exactly {m['window']} observations.",
                {"expected": m["window"], "received": len(data.history)},
            )
        for index, row in enumerate(data.history):
            if set(row) != set(features):
                raise invalid_input(
                    f"history[{index}] does not match the model features.",
                    {"expected": features, "received": sorted(row)},
                )
        rows = [[row[f] for f in features] for row in data.history]
        if not np.isfinite(float_tensor(rows)).all():
            raise invalid_input("Values must be finite numbers.")

        output = session.run(None, {first_input(session).name: self._tensor(entry, session, rows)})[
            0
        ]
        values = np.asarray(output, dtype=np.float64).reshape(-1)[: m["horizon"]]
        return ForecastOutput(
            target=m["target"],
            points=[
                ForecastPoint(step=i + 1, value=round(float(v), 6)) for i, v in enumerate(values)
            ],
        )

    def mock_metadata(self) -> dict[str, Any]:
        return {"features": ["value"], "window": 12, "horizon": 6, "target": "value"}

    def mock_run(self, entry: ModelEntry, inputs: Mapping[str, Tensor]) -> list[Tensor]:
        # Continues the average slope of the window (deterministic).
        x = next(iter(inputs.values())).reshape(entry.metadata["window"], -1)[:, 0]
        slope = (x[-1] - x[0]) / max(len(x) - 1, 1)
        steps = np.arange(1, entry.metadata["horizon"] + 1, dtype=np.float32)
        return [(x[-1] + slope * steps)[np.newaxis].astype(np.float32)]
