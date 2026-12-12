"""Example: object detector (Ultralytics YOLO → ONNX).

    uv run --group training --with ultralytics \
        python training/object_detector.py [--weights best.pt]

Without `--weights` it exports the pretrained YOLO11n (80 COCO labels). Train
your own with `yolo detect train data=your.yaml model=yolo11n.pt` and pass the
resulting `best.pt`. Ultralytics (and PyTorch) are not in the `training`
group because of their size; `--with` pulls them for this run only.

Check the license of Ultralytics models (AGPL-3.0 unless you hold an
enterprise license) before shipping them in a closed-source product.
"""

import argparse
from pathlib import Path

from publish import publish
from ultralytics import YOLO

SIZE = 640


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.weights)
    exported = Path(model.export(format="onnx", imgsz=SIZE, opset=17, simplify=True))
    publish(
        exported.read_bytes(),
        name="object-detector",
        version=args.version,
        metadata={
            "labels": [model.names[i] for i in sorted(model.names)],
            "input_size": [SIZE, SIZE],
            "confidence": 0.25,
            "iou": 0.45,
        },
        upload=args.upload,
    )


if __name__ == "__main__":
    main()
