import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from app.modules.inference.application.predictors.base import invalid_input
from app.modules.inference.application.registry import ModelRegistry, ModelStatus
from app.shared.application.cqrs import Command, Query
from app.shared.contracts.inference import (
    DescribePredictors,
    PredictorDescription,
    PredictorResult,
    RunPredictor,
)
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode


@dataclass(frozen=True)
class Prediction:
    predictor: str
    model: str
    version: str
    output: Any
    duration_ms: float


@dataclass(frozen=True)
class Predict(Command[Prediction]):
    predictor: str
    #: The predictor's `input_type` instance, or `ImageInput` for image predictors.
    input: Any


@dataclass(frozen=True)
class ReloadModels(Command[list[ModelStatus]]):
    #: Predictor names; None = all.
    names: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ListModels(Query[list[ModelStatus]]):
    pass


class Executor:
    """Runs CPU-bound work in threads: at most `max_concurrency` at once, each
    bounded by `timeout_seconds`. A timed-out run keeps its slot until its
    thread really ends, so timeouts cannot pile up more threads than allowed."""

    def __init__(self, *, max_concurrency: int, timeout_seconds: float) -> None:
        self._slots = asyncio.Semaphore(max_concurrency)
        self._timeout = timeout_seconds

    async def run[T](self, work: Callable[[], T]) -> T:
        await self._slots.acquire()
        task = asyncio.ensure_future(asyncio.to_thread(work))
        task.add_done_callback(lambda _: self._slots.release())
        try:
            return await asyncio.wait_for(asyncio.shield(task), self._timeout)
        except TimeoutError as exc:
            raise DomainError(
                "timeout",
                ErrorCode.INFERENCE_TIMEOUT,
                f"Inference exceeded {self._timeout:g}s.",
                {"timeoutSeconds": self._timeout},
            ) from exc


class PredictHandler:
    def __init__(self, registry: ModelRegistry, executor: Executor) -> None:
        self._registry, self._executor = registry, executor

    async def handle(self, command: Predict) -> Prediction:
        predictor = self._registry.predictor(command.predictor)
        loaded = self._registry.model_for(predictor)
        started = time.perf_counter()
        output = await self._executor.run(
            lambda: predictor.predict(loaded.entry, loaded.session, command.input)
        )
        return Prediction(
            predictor=predictor.name,
            model=loaded.entry.name,
            version=loaded.entry.version,
            output=output,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )


class ReloadModelsHandler:
    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    async def handle(self, command: ReloadModels) -> list[ModelStatus]:
        if command.names:
            for name in command.names:
                self._registry.predictor(name)  # 404 for unknown names, before any work
        return await asyncio.to_thread(self._registry.reload, command.names)


class ListModelsHandler:
    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    async def handle(self, _query: ListModels) -> list[ModelStatus]:
        return self._registry.statuses()


# ── Contracts for other modules (app.shared.contracts.inference) ──────────────
class DescribePredictorsHandler:
    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

    async def handle(self, _query: DescribePredictors) -> list[PredictorDescription]:
        loaded = {s.predictor for s in self._registry.statuses() if s.status == "loaded"}
        return [
            PredictorDescription(
                name=p.name,
                task=p.task,
                description=p.description,
                input_schema=p.input_type.model_json_schema(by_alias=True),
                loaded=p.name in loaded,
            )
            for p in self._registry.predictors.values()
            if p.input_kind == "json"
        ]


class RunPredictorHandler:
    def __init__(self, predict: PredictHandler, registry: ModelRegistry) -> None:
        self._predict, self._registry = predict, registry

    async def handle(self, command: RunPredictor) -> PredictorResult:
        predictor = self._registry.predictor(command.predictor)
        if predictor.input_kind != "json":
            raise invalid_input(f"'{predictor.name}' needs an image upload: use the HTTP API.")
        try:
            data = predictor.input_type.model_validate(command.input)
        except ValidationError as exc:
            raise invalid_input(
                "The input does not match the predictor schema.",
                [{"path": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()],
            ) from exc
        prediction = await self._predict.handle(Predict(predictor.name, data))
        return PredictorResult(
            predictor=prediction.predictor,
            model=prediction.model,
            version=prediction.version,
            output=prediction.output.model_dump(mode="json", by_alias=True),
        )
