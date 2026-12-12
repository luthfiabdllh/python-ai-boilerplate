"""The model manifest: which file is the current version of each model.

Written by the training scripts (`training/`) next to the model files,
in object storage or a local folder:

    {"models": [{"name": "tabular-classifier", "version": "1.0.0",
                 "file": "tabular-classifier/1.0.0/model.onnx",
                 "sha256": "…", "metadata": {"features": [...], "labels": [...]}}]}

`metadata` is what a predictor needs to use the model (feature order, labels,
input size, …), so retraining with other features or labels needs no code
change — only a new manifest entry.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from app.shared.domain.errors import ValidationError

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ModelEntry:
    name: str
    version: str
    file: str
    sha256: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> "ModelEntry":
        try:
            entry = cls(
                name=str(raw["name"]),
                version=str(raw["version"]),
                file=str(raw["file"]),
                sha256=str(raw["sha256"]).lower(),
                metadata=dict(raw.get("metadata") or {}),
            )
        except KeyError as exc:
            raise ValidationError(f"Manifest entry is missing {exc}.") from exc
        if not _SHA256.fullmatch(entry.sha256):
            raise ValidationError(f"Manifest entry '{entry.name}' has an invalid sha256.")
        if entry.file.startswith("/") or ".." in entry.file.split("/"):
            raise ValidationError(f"Manifest entry '{entry.name}' has an unsafe file path.")
        return entry


@dataclass(frozen=True)
class Manifest:
    models: Mapping[str, ModelEntry]

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> "Manifest":
        entries = [ModelEntry.parse(item) for item in raw.get("models", [])]
        return cls({entry.name: entry for entry in entries})
