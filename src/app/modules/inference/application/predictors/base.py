"""Predictors: a model plus the pre/post-processing that makes it an API.

A predictor is generic per task (tabular classification, image
classification, …) and reads everything model-specific — feature order,
labels, input size — from the manifest `metadata`. Retraining therefore needs
no code change. Each predictor becomes `POST /v1/inference/<name>` with typed
input and output schemas.

Predictors run synchronously in a worker thread (`predict`), so they can use
NumPy/Pillow freely.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from app.modules.inference.application.ports import Session, Tensor
from app.modules.inference.domain.manifest import ModelEntry
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode


class IoModel(BaseModel):
    """Base for predictor inputs/outputs: camelCase on the wire."""

    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True
    )


@dataclass(frozen=True)
class ImageInput[P: BaseModel]:
    """Input of image predictors: the uploaded bytes + query parameters."""

    data: bytes
    params: P


def invalid_input(message: str, details: object = None) -> DomainError:
    return DomainError("validation", ErrorCode.INFERENCE_INPUT_INVALID, message, details)


class Predictor[I, O: BaseModel](ABC):
    task: ClassVar[str]
    #: `json`: the body is `input_type`; `image`: multipart `file` + query `params_type`.
    input_kind: ClassVar[Literal["json", "image"]] = "json"
    input_type: ClassVar[type[BaseModel]]
    output_type: ClassVar[type[BaseModel]]

    def __init__(self, name: str, *, model: str | None = None, description: str = "") -> None:
        self.name = name
        #: Manifest entry name; defaults to the predictor name.
        self.model = model or name
        self.description = description or self.__doc__ or name

    @abstractmethod
    def check(self, entry: ModelEntry, session: Session) -> None:
        """Rejects a model whose metadata or tensors do not fit (raises ValueError)."""

    @abstractmethod
    def warmup_input(self, entry: ModelEntry, session: Session) -> Mapping[str, Tensor]:
        """A representative input, run once after loading."""

    @abstractmethod
    def predict(self, entry: ModelEntry, session: Session, data: I) -> O: ...

    # ── mock source (development/tests, no model files) ─────────────────────
    @abstractmethod
    def mock_metadata(self) -> dict[str, Any]: ...

    @abstractmethod
    def mock_run(self, entry: ModelEntry, inputs: Mapping[str, Tensor]) -> list[Tensor]: ...


def require(metadata: Mapping[str, Any], key: str, kind: type) -> Any:
    value = metadata.get(key)
    if not isinstance(value, kind) or (isinstance(value, list | tuple) and not value):
        raise ValueError(f"manifest metadata '{key}' must be a non-empty {kind.__name__}")
    return value
