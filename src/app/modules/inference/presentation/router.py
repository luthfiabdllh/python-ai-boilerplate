"""Inference routes: one per predictor + model management.

- JSON predictors: `POST /v1/inference/<name>` with the predictor's typed body.
- Image predictors: `POST /v1/inference/<name>` as `multipart/form-data` with
  a `file` part; options (e.g. `topK`, `confidence`) are query parameters.
"""

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, File, Query, UploadFile
from pydantic import BaseModel, Field

from app.core.http.deps import CommandBusDep, QueryBusDep
from app.core.http.envelope import ApiModel, ApiResponse, ok
from app.core.metrics import record_inference
from app.modules.inference.application.commands import ListModels, Predict, Prediction, ReloadModels
from app.modules.inference.application.predictors.base import ImageInput, Predictor
from app.modules.inference.application.registry import ModelStatus
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

RESERVED = {"models", "predictors"}


class ModelStatusOut(ApiModel):
    predictor: str
    model: str
    task: str
    status: str
    version: str | None
    sha256: str | None
    source: str | None
    loaded_at: datetime | None
    error: str | None
    change: str

    @classmethod
    def of(cls, s: ModelStatus) -> "ModelStatusOut":
        return cls(
            predictor=s.predictor,
            model=s.model,
            task=s.task,
            status=s.status,
            version=s.version,
            sha256=s.sha256,
            source=s.source,
            loaded_at=s.loaded_at,
            error=s.error,
            change=s.change,
        )


class ReloadRequest(ApiModel):
    predictors: list[str] | None = Field(default=None, description="Empty = every predictor.")


class PredictorInfo(ApiModel):
    name: str
    task: str
    model: str
    description: str
    input: str = Field(description="`json` body or `image` multipart upload.")
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class PredictionResult[T](ApiModel):
    predictor: str
    model: str
    version: str
    output: T
    duration_ms: float


def _result(prediction: Prediction, output_type: type[BaseModel]) -> Any:
    record_inference(prediction.predictor, prediction.duration_ms / 1000)
    return PredictionResult[output_type](  # type: ignore[valid-type]
        predictor=prediction.predictor,
        model=prediction.model,
        version=prediction.version,
        output=prediction.output,
        duration_ms=prediction.duration_ms,
    )


def build_router(predictors: list[Predictor[Any, Any]], *, max_image_bytes: int) -> APIRouter:
    router = APIRouter(prefix="/inference", tags=["inference"])

    @router.get("/models", summary="Model status per predictor")
    async def models(queries: QueryBusDep) -> ApiResponse[list[ModelStatusOut]]:
        return ok([ModelStatusOut.of(s) for s in await queries.execute(ListModels())])

    @router.post("/models/reload", summary="Reload models from the manifest")
    async def reload(
        body: ReloadRequest, commands: CommandBusDep
    ) -> ApiResponse[list[ModelStatusOut]]:
        names = tuple(body.predictors) if body.predictors else None
        return ok([ModelStatusOut.of(s) for s in await commands.execute(ReloadModels(names))])

    @router.get("/predictors", summary="Predictors with their input/output schemas")
    async def list_predictors() -> ApiResponse[list[PredictorInfo]]:
        return ok(
            [
                PredictorInfo(
                    name=p.name,
                    task=p.task,
                    model=p.model,
                    description=p.description,
                    input=p.input_kind,
                    input_schema=p.input_type.model_json_schema(),
                    output_schema=p.output_type.model_json_schema(),
                )
                for p in predictors
            ]
        )

    for predictor in predictors:
        if predictor.name in RESERVED:
            raise ValueError(f"Predictor name '{predictor.name}' is reserved")
        if predictor.input_kind == "image":
            _image_route(router, predictor, max_image_bytes)
        else:
            _json_route(router, predictor)
    return router


def _json_route(router: APIRouter, predictor: Predictor[Any, Any]) -> None:
    async def predict(body: Any, commands: CommandBusDep) -> Any:
        prediction = await commands.execute(Predict(predictor.name, body))
        return ok(_result(prediction, predictor.output_type))

    response = ApiResponse[PredictionResult[predictor.output_type]]  # type: ignore[name-defined]
    predict.__annotations__ = {
        "body": predictor.input_type,
        "commands": CommandBusDep,
        "return": response,
    }
    router.add_api_route(
        f"/{predictor.name}",
        predict,
        methods=["POST"],
        summary=predictor.description,
        operation_id=f"inference_{predictor.name.replace('-', '_')}",
        response_model=response,
    )


def _image_route(router: APIRouter, predictor: Predictor[Any, Any], max_bytes: int) -> None:
    async def predict(file: UploadFile, params: Any, commands: CommandBusDep) -> Any:
        if file.content_type and not file.content_type.startswith("image/"):
            raise DomainError(
                "validation", ErrorCode.INFERENCE_IMAGE_INVALID, "The upload must be an image."
            )
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise DomainError(
                "payload_too_large",
                ErrorCode.INFERENCE_IMAGE_INVALID,
                "The image is too large.",
                {"maxBytes": max_bytes},
            )
        prediction = await commands.execute(Predict(predictor.name, ImageInput(data, params)))
        return ok(_result(prediction, predictor.output_type))

    response = ApiResponse[PredictionResult[predictor.output_type]]  # type: ignore[name-defined]
    predict.__annotations__ = {
        "file": Annotated[UploadFile, File(description="The image (JPEG, PNG, WebP, …).")],
        "params": Annotated[predictor.input_type, Query()],
        "commands": CommandBusDep,
        "return": response,
    }
    router.add_api_route(
        f"/{predictor.name}",
        predict,
        methods=["POST"],
        summary=predictor.description,
        operation_id=f"inference_{predictor.name.replace('-', '_')}",
        response_model=response,
    )
