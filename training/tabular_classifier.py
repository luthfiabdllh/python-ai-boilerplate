"""Example: tabular classifier (scikit-learn → ONNX).

    uv sync --group training
    uv run python training/tabular_classifier.py [--upload]

Replace the dataset with yours; keep `FEATURES` in the order the model was
trained on — it goes into the manifest and the API maps named inputs to it.
"""

import argparse

import numpy as np
from publish import publish
from skl2onnx import to_onnx
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    data = load_iris()
    x = data.data.astype(np.float32)
    labels = [str(name) for name in data.target_names]
    x_train, x_test, y_train, y_test = train_test_split(
        x, data.target, test_size=0.2, random_state=7
    )

    model = RandomForestClassifier(n_estimators=100, random_state=7).fit(x_train, y_train)
    print(f"accuracy: {accuracy_score(y_test, model.predict(x_test)):.3f}")

    # zipmap=False: probabilities as a plain (n, classes) tensor, as the predictor expects.
    onnx_model = to_onnx(
        model, x_train[:1], options={id(model): {"zipmap": False}}, target_opset=17
    )
    publish(
        onnx_model.SerializeToString(),
        name="tabular-classifier",
        version=args.version,
        metadata={"features": FEATURES, "labels": labels},
        upload=args.upload,
    )


if __name__ == "__main__":
    main()
