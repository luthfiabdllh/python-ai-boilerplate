"""Model stores: S3-compatible object storage, a local folder, or mock.

Every file is verified against the manifest SHA-256 before it is used: a
corrupted or tampered model never loads.
"""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.modules.inference.application.predictors.base import Predictor
from app.modules.inference.domain.manifest import Manifest, ModelEntry
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, entry: ModelEntry) -> Path:
    actual = sha256_file(path)
    if actual != entry.sha256:
        raise DomainError(
            "unavailable",
            ErrorCode.INFERENCE_CHECKSUM_MISMATCH,
            f"Model '{entry.name}' failed SHA-256 verification.",
            {"model": entry.name, "expected": entry.sha256, "actual": actual},
        )
    return path


class LocalModelStore:
    """Manifest and files in a folder (baked into the image or a mounted volume)."""

    source = "local"

    def __init__(self, directory: Path, manifest: str) -> None:
        self._dir, self._manifest = directory, manifest

    def manifest(self) -> Manifest:
        return Manifest.parse(json.loads((self._dir / self._manifest).read_text("utf-8")))

    def fetch(self, entry: ModelEntry) -> Path:
        return verify(self._dir / entry.file, entry)


class S3ModelStore:
    """Manifest and files in an S3-compatible bucket (AWS S3, MinIO, R2, …),
    downloaded into `cache_dir`. A cached file with the right SHA-256 is not
    downloaded again; a corrupt download is deleted."""

    source = "s3"

    def __init__(
        self, client: "S3Client", *, bucket: str, prefix: str, manifest: str, cache_dir: Path
    ) -> None:
        self._client, self._bucket = client, bucket
        self._prefix = prefix.strip("/")
        self._manifest, self._cache = manifest, cache_dir

    def _key(self, name: str) -> str:
        return f"{self._prefix}/{name}" if self._prefix else name

    def manifest(self) -> Manifest:
        body = self._client.get_object(Bucket=self._bucket, Key=self._key(self._manifest))["Body"]
        return Manifest.parse(json.loads(body.read()))

    def fetch(self, entry: ModelEntry) -> Path:
        path = self._cache / entry.file
        if path.exists() and sha256_file(path) == entry.sha256:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        self._client.download_file(self._bucket, self._key(entry.file), str(partial))
        try:
            verify(partial, entry)
        except DomainError:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(path)
        return path


class MockModelStore:
    """No files: every predictor gets a manifest entry from its `mock_metadata()`."""

    source = "mock"

    def __init__(self, predictors: list[Predictor[Any, Any]]) -> None:
        self._predictors = predictors

    def manifest(self) -> Manifest:
        return Manifest(
            {
                p.model: ModelEntry(p.model, "mock", f"{p.model}.onnx", "0" * 64, p.mock_metadata())
                for p in self._predictors
            }
        )

    def fetch(self, entry: ModelEntry) -> Path:
        return Path(entry.file)
