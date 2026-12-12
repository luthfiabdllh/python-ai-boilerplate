"""What the inference use cases need: a place to get models from and a runtime.

Both are synchronous on purpose: they run in worker threads (downloads,
session creation, CPU-bound inference) so the event loop never blocks.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from app.modules.inference.domain.manifest import Manifest, ModelEntry

type Tensor = NDArray[Any]


class TensorSpec(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def shape(self) -> Sequence[int | str | None]: ...


class Session(Protocol):
    """A loaded model (the subset of `onnxruntime.InferenceSession` predictors use)."""

    def get_inputs(self) -> Sequence[TensorSpec]: ...

    def run(
        self, output_names: list[str] | None, input_feed: Mapping[str, Tensor]
    ) -> list[Tensor]: ...


class ModelStore(Protocol):
    """Where the manifest and model files live (S3-compatible, local folder, mock)."""

    @property
    def source(self) -> str: ...

    def manifest(self) -> Manifest: ...

    def fetch(self, entry: ModelEntry) -> Path:
        """A local file for `entry`, verified against `entry.sha256`
        (raises INFERENCE_CHECKSUM_MISMATCH)."""
        ...


class ModelRuntime(Protocol):
    def load(self, entry: ModelEntry, path: Path) -> Session: ...


def first_input(session: Session) -> TensorSpec:
    return session.get_inputs()[0]


def float_tensor(values: Any) -> NDArray[np.float32]:
    return np.asarray(values, dtype=np.float32)
