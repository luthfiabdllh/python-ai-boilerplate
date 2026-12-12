"""Model runtimes: ONNX Runtime (CPU), or deterministic mock sessions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.modules.inference.application.ports import Session, Tensor, TensorSpec
from app.modules.inference.application.predictors.base import Predictor
from app.modules.inference.domain.manifest import ModelEntry


class OnnxRuntime:
    """CPU execution. For GPU install `onnxruntime-gpu` and add
    `CUDAExecutionProvider` before the CPU one."""

    def __init__(self, *, intra_op_threads: int) -> None:
        self._threads = intra_op_threads

    def load(self, entry: ModelEntry, path: Path) -> Session:
        import onnxruntime as ort  # heavy: imported only when the module is enabled

        options = ort.SessionOptions()
        options.intra_op_num_threads = self._threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session: Session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        return session


@dataclass(frozen=True)
class _Spec:
    name: str
    shape: Sequence[int | str | None]


class MockSession:
    def __init__(self, predictor: Predictor[Any, Any], entry: ModelEntry) -> None:
        self._predictor, self._entry = predictor, entry

    def get_inputs(self) -> Sequence[TensorSpec]:
        features = self._entry.metadata.get("features")
        width = len(features) if isinstance(features, list) else "n"
        return [_Spec("input", ["batch", width])]

    def run(self, output_names: list[str] | None, input_feed: Mapping[str, Tensor]) -> list[Tensor]:
        return self._predictor.mock_run(self._entry, input_feed)


class MockRuntime:
    def __init__(self, predictors: list[Predictor[Any, Any]]) -> None:
        self._by_model = {p.model: p for p in predictors}

    def load(self, entry: ModelEntry, path: Path) -> Session:
        return MockSession(self._by_model[entry.name], entry)
