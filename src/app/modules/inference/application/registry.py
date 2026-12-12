"""Loaded models: download → verify SHA-256 → open session → check → warm up → swap.

- `reload()` re-reads the manifest. A model whose sha256 did not change is
  kept as is; a new version is fully prepared before it replaces the old one,
  and when anything fails the old version keeps serving.
- Synchronous: called from a worker thread (startup and `/models/reload`).
"""

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from app.modules.inference.application.ports import ModelRuntime, ModelStore, Session
from app.modules.inference.application.predictors.base import Predictor
from app.modules.inference.domain.manifest import ModelEntry
from app.shared.domain.errors import DomainError, NotFoundError
from app.shared.errors import ErrorCode


@dataclass(frozen=True)
class LoadedModel:
    entry: ModelEntry
    session: Session
    source: str
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class ModelStatus:
    predictor: str
    model: str
    task: str
    status: Literal["loaded", "not_loaded"]
    version: str | None
    sha256: str | None
    source: str | None
    loaded_at: datetime | None
    error: str | None
    #: What the last reload did: loaded a new version, kept the same one, or failed.
    change: Literal["loaded", "unchanged", "failed", "none"] = "none"


class ModelRegistry:
    def __init__(
        self, store: ModelStore, runtime: ModelRuntime, predictors: Sequence[Predictor[Any, Any]]
    ) -> None:
        self._store, self._runtime = store, runtime
        self._predictors = {p.name: p for p in predictors}
        models = [p.model for p in predictors]
        if len(set(models)) != len(models):
            raise ValueError("Each model can back only one predictor")
        self._loaded: dict[str, LoadedModel] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def predictors(self) -> Mapping[str, Predictor[Any, Any]]:
        return self._predictors

    def predictor(self, name: str) -> Predictor[Any, Any]:
        predictor = self._predictors.get(name)
        if predictor is None:
            raise NotFoundError("Predictor", name)
        return predictor

    def model_for(self, predictor: Predictor[Any, Any]) -> LoadedModel:
        loaded = self._loaded.get(predictor.model)
        if loaded is None:
            raise DomainError(
                "unavailable",
                ErrorCode.INFERENCE_MODEL_NOT_LOADED,
                f"The model of '{predictor.name}' is not loaded.",
                {"model": predictor.model, "reason": self._errors.get(predictor.model)},
            )
        return loaded

    @property
    def ready(self) -> bool:
        return all(p.model in self._loaded for p in self._predictors.values())

    def statuses(self, changes: Mapping[str, str] | None = None) -> list[ModelStatus]:
        statuses = []
        for predictor in self._predictors.values():
            loaded = self._loaded.get(predictor.model)
            statuses.append(
                ModelStatus(
                    predictor=predictor.name,
                    model=predictor.model,
                    task=predictor.task,
                    status="loaded" if loaded else "not_loaded",
                    version=loaded.entry.version if loaded else None,
                    sha256=loaded.entry.sha256 if loaded else None,
                    source=loaded.source if loaded else None,
                    loaded_at=loaded.loaded_at if loaded else None,
                    error=self._errors.get(predictor.model),
                    change=(changes or {}).get(predictor.model, "none"),  # type: ignore[arg-type]
                )
            )
        return statuses

    def reload(self, names: Sequence[str] | None = None) -> list[ModelStatus]:
        """(Re)load the models of the given predictors (all by default)."""
        targets = (
            [self.predictor(name) for name in names] if names else list(self._predictors.values())
        )
        changes: dict[str, str] = {}
        with self._lock:
            try:
                manifest = self._store.manifest()
            except Exception as exc:
                for predictor in targets:
                    self._errors[predictor.model] = f"manifest: {_describe(exc)}"
                    changes[predictor.model] = "failed"
                return self.statuses(changes)

            for predictor in targets:
                entry = manifest.models.get(predictor.model)
                current = self._loaded.get(predictor.model)
                if entry is None:
                    self._errors[predictor.model] = "not in the manifest"
                    changes[predictor.model] = "failed"
                    continue
                if (
                    current is not None
                    and current.entry.sha256 == entry.sha256
                    and current.entry.metadata == entry.metadata
                ):
                    changes[predictor.model] = "unchanged"
                    continue
                try:
                    self._loaded[predictor.model] = self._prepare(predictor, entry)
                except Exception as exc:
                    self._errors[predictor.model] = _describe(exc)
                    changes[predictor.model] = "failed"
                    continue
                self._errors.pop(predictor.model, None)
                changes[predictor.model] = "loaded"
        return self.statuses(changes)

    def _prepare(self, predictor: Predictor[Any, Any], entry: ModelEntry) -> LoadedModel:
        path = self._store.fetch(entry)
        session = self._runtime.load(entry, path)
        predictor.check(entry, session)
        session.run(None, predictor.warmup_input(entry, session))  # first run allocates
        return LoadedModel(entry=entry, session=session, source=self._store.source)


def _describe(exc: Exception) -> str:
    if isinstance(exc, DomainError):
        return f"{exc.code}: {exc.message}"
    return f"{type(exc).__name__}: {exc}"
