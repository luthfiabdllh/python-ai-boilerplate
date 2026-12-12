"""Inference module: ONNX models behind typed predictors.

Composition root of the module. Pass `predictors`, `store` or `runtime` to
override the defaults (tests do).
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from app.core.health import HealthStatus
from app.core.logging import get_logger
from app.core.modules import ModuleContext
from app.modules.inference.application.commands import (
    DescribePredictorsHandler,
    Executor,
    ListModels,
    ListModelsHandler,
    Predict,
    PredictHandler,
    ReloadModels,
    ReloadModelsHandler,
    RunPredictorHandler,
)
from app.modules.inference.application.ports import ModelRuntime, ModelStore
from app.modules.inference.application.predictors import Predictor, default_predictors
from app.modules.inference.application.registry import ModelRegistry
from app.modules.inference.infrastructure.runtimes import MockRuntime, OnnxRuntime
from app.modules.inference.infrastructure.stores import (
    LocalModelStore,
    MockModelStore,
    S3ModelStore,
)
from app.modules.inference.presentation.router import build_router
from app.modules.inference.settings import InferenceSettings
from app.shared.contracts.inference import DescribePredictors, RunPredictor

log = get_logger(__name__)


class InferenceModule:
    name = "inference"

    def __init__(
        self,
        settings: InferenceSettings | None = None,
        *,
        predictors: list[Predictor[Any, Any]] | None = None,
        store: ModelStore | None = None,
        runtime: ModelRuntime | None = None,
    ) -> None:
        self._settings = settings
        self._predictors = predictors
        self._store = store
        self._runtime = runtime

    def register(self, ctx: ModuleContext) -> None:
        settings = self._settings or InferenceSettings()
        predictors = self._predictors if self._predictors is not None else default_predictors()
        store = self._store or _store(settings, predictors)
        runtime = self._runtime or (
            MockRuntime(predictors)
            if settings.model_source == "mock"
            else OnnxRuntime(intra_op_threads=settings.intra_op_threads)
        )
        registry = ModelRegistry(store, runtime, predictors)
        executor = Executor(
            max_concurrency=settings.max_concurrency, timeout_seconds=settings.timeout_seconds
        )

        predict = PredictHandler(registry, executor)
        ctx.container.command_bus.register(Predict, predict)
        ctx.container.command_bus.register(ReloadModels, ReloadModelsHandler(registry))
        ctx.container.query_bus.register(ListModels, ListModelsHandler(registry))
        # Contracts: other modules (e.g. agents) use predictors through these.
        ctx.container.query_bus.register(DescribePredictors, DescribePredictorsHandler(registry))
        ctx.container.command_bus.register(RunPredictor, RunPredictorHandler(predict, registry))
        ctx.include_router(build_router(predictors, max_image_bytes=settings.max_image_bytes))

        @asynccontextmanager
        async def preload() -> AsyncIterator[None]:
            if settings.preload:
                for status in await asyncio.to_thread(registry.reload):
                    if status.error:
                        log.error(
                            "model_load_failed", predictor=status.predictor, error=status.error
                        )
                    else:
                        log.info("model_loaded", predictor=status.predictor, version=status.version)
            yield

        async def health() -> HealthStatus:
            statuses = registry.statuses()
            return HealthStatus(
                up=registry.ready,
                details={
                    s.predictor: s.version if s.status == "loaded" else f"down: {s.error}"
                    for s in statuses
                },
            )

        ctx.add_lifespan(preload)
        ctx.add_health_check("inference", health)


def _store(settings: InferenceSettings, predictors: list[Predictor[Any, Any]]) -> ModelStore:
    match settings.model_source:
        case "mock":
            return MockModelStore(predictors)
        case "local":
            return LocalModelStore(settings.model_dir, settings.manifest)
        case "s3":
            import boto3  # imported only for the s3 source

            secret = settings.s3_secret_access_key
            client = boto3.client(
                "s3",
                endpoint_url=settings.s3_endpoint_url,
                region_name=settings.s3_region,
                aws_access_key_id=settings.s3_access_key_id,
                aws_secret_access_key=secret.get_secret_value() if secret else None,
            )
            return S3ModelStore(
                client,
                bucket=settings.s3_bucket,
                prefix=settings.s3_prefix,
                manifest=settings.manifest,
                cache_dir=settings.model_dir,
            )
