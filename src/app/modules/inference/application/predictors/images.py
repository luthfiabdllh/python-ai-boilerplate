"""Image decoding and tensor layout shared by the image predictors."""

import io
import warnings
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.modules.inference.application.ports import Tensor
from app.modules.inference.domain.ops import Letterbox, letterbox_geometry
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

#: Refuse decompression bombs: a small file that expands to a huge bitmap.
MAX_PIXELS = 40_000_000
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _invalid(message: str) -> DomainError:
    return DomainError("validation", ErrorCode.INFERENCE_IMAGE_INVALID, message)


def decode(data: bytes) -> Image.Image:
    """Bytes → RGB image, upright according to its EXIF orientation."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            if image.width * image.height > MAX_PIXELS:
                raise _invalid("The image has too many pixels.")
            image.load()
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise _invalid("The file is not a readable image.") from exc
    return ImageOps.exif_transpose(image).convert("RGB")


def to_nchw(
    image: Image.Image, mean: Sequence[float] | None = None, std: Sequence[float] | None = None
) -> Tensor:
    """RGB image → float32 `(1, 3, H, W)` in 0..1, optionally normalised."""
    array: Tensor = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    if mean is not None and std is not None:
        array = (array - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return array.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def letterbox(image: Image.Image, size: tuple[int, int]) -> tuple[Image.Image, Letterbox]:
    """Resize keeping the aspect ratio and pad to `size=(h, w)` with grey (YOLO style)."""
    geometry, (new_w, new_h) = letterbox_geometry(image.width, image.height, size)
    canvas = Image.new("RGB", (size[1], size[0]), (114, 114, 114))
    canvas.paste(
        image.resize((new_w, new_h), Image.Resampling.BILINEAR),
        (round(geometry.pad_x), round(geometry.pad_y)),
    )
    return canvas, geometry


def input_size(metadata: dict[str, object] | object, default: tuple[int, int]) -> tuple[int, int]:
    value = metadata.get("input_size") if isinstance(metadata, dict) else None
    if isinstance(value, list | tuple) and len(value) == 2:
        return int(value[0]), int(value[1])
    return default
