"""Example: multi-step time-series forecast (scikit-learn → ONNX).

    uv sync --group training
    uv run python training/forecast.py [--upload]

Learns to predict the next HORIZON values from the last WINDOW observations
of a synthetic daily-seasonal series. Swap in your data and features; a
sequence model (LSTM/TCN exported from PyTorch with input (1, window,
features)) works with the same predictor.
"""

import argparse

import numpy as np
from publish import publish
from skl2onnx import to_onnx
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

FEATURES = ["value"]
WINDOW, HORIZON = 24, 6


def series(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 20 + 5 * np.sin(2 * np.pi * t / 24) + 0.01 * t + rng.normal(0, 0.3, n)


def windows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for start in range(len(values) - WINDOW - HORIZON):
        xs.append(values[start : start + WINDOW])
        ys.append(values[start + WINDOW : start + WINDOW + HORIZON])
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    x, y = windows(series(2_000))
    split = int(len(x) * 0.8)  # temporal split: never train on the future
    model = Ridge(alpha=1.0).fit(x[:split], y[:split])
    print(f"MAE: {mean_absolute_error(y[split:], model.predict(x[split:])):.3f}")

    onnx_model = to_onnx(model, x[:1], target_opset=17)
    publish(
        onnx_model.SerializeToString(),
        name="forecast",
        version=args.version,
        metadata={"features": FEATURES, "window": WINDOW, "horizon": HORIZON, "target": "value"},
        upload=args.upload,
    )


if __name__ == "__main__":
    main()
