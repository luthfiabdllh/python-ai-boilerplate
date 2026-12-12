"""Example: image classifier (PyTorch/torchvision → ONNX).

    uv run --no-project --managed-python --python 3.13 \
        --with torch --with torchvision --with onnx --with numpy \
        python training/image_classifier.py

Exports a pretrained MobileNetV3-Small (ImageNet, 1000 labels). For your own
classes fine-tune it (or any torchvision/timm model) first, then export the
same way and put your labels in the metadata. PyTorch is not part of the
`training` group because of its size: the command above runs it in a
throwaway environment (uv-managed Python, which ships every stdlib module).
"""

import argparse
import io

import torch
from publish import publish
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

SIZE = 224


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights).eval()
    buffer = io.BytesIO()
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, SIZE, SIZE),),
        buffer,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    publish(
        buffer.getvalue(),
        name="image-classifier",
        version=args.version,
        metadata={
            "labels": list(weights.meta["categories"]),
            "input_size": [SIZE, SIZE],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        upload=args.upload,
    )


if __name__ == "__main__":
    main()
