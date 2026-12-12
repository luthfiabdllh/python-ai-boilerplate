"""Inference module configuration (`INFERENCE_*`)."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import SettingsConfigDict

from app.core.config import ModuleSettings


class InferenceSettings(ModuleSettings):
    model_config = SettingsConfigDict(
        env_prefix="INFERENCE_", env_file=".env", extra="ignore", frozen=True
    )

    #: s3: S3-compatible bucket | local: MODEL_DIR only | mock: no files (dev/tests)
    model_source: Literal["s3", "local", "mock"] = "mock"
    #: The folder of `local`, the download cache of `s3`.
    model_dir: Path = Path(".models")
    #: Manifest file name (or object key under S3_PREFIX).
    manifest: str = "manifest.json"
    #: Load + warm up every model at startup (readiness waits for it).
    preload: bool = True

    s3_bucket: str = ""
    s3_prefix: str = ""
    #: Empty = AWS. MinIO: http://minio:9000, R2: https://<account>.r2.cloudflarestorage.com
    s3_endpoint_url: str | None = None
    s3_region: str | None = None
    #: Empty = the default AWS credential chain (IAM role, env, profile).
    s3_access_key_id: str | None = None
    s3_secret_access_key: SecretStr | None = None

    timeout_seconds: float = Field(default=10.0, gt=0)
    #: Predictions running at the same time (each uses ONNX threads).
    max_concurrency: int = Field(default=4, ge=1)
    intra_op_threads: int = Field(default=1, ge=1)
    max_image_bytes: int = Field(default=10 * 1024 * 1024, ge=1)

    @model_validator(mode="after")
    def _check(self) -> "InferenceSettings":
        if self.model_source == "s3" and not self.s3_bucket:
            raise ValueError("INFERENCE_S3_BUCKET is required when INFERENCE_MODEL_SOURCE=s3")
        if self.is_production and self.model_source == "mock":
            raise ValueError("INFERENCE_MODEL_SOURCE=mock is not allowed in production")
        return self
