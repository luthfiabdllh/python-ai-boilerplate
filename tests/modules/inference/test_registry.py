"""ModelRegistry with fake stores: versions swap only when fully prepared."""

from pathlib import Path

import pytest

from app.modules.inference.application.predictors.tabular import TabularClassifier
from app.modules.inference.application.registry import ModelRegistry
from app.modules.inference.domain.manifest import Manifest, ModelEntry
from app.modules.inference.infrastructure.runtimes import MockRuntime
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode

PREDICTOR = TabularClassifier("tabular-classifier")
METADATA = PREDICTOR.mock_metadata()


def entry(version: str, sha: str = "a", metadata: dict[str, object] | None = None) -> ModelEntry:
    return ModelEntry(
        "tabular-classifier", version, f"{version}.onnx", sha * 64, metadata or METADATA
    )


class FakeStore:
    source = "fake"

    def __init__(self) -> None:
        self.entries: dict[str, ModelEntry] = {}
        self.fail_fetch: str | None = None
        self.fetches = 0

    def manifest(self) -> Manifest:
        return Manifest(dict(self.entries))

    def fetch(self, e: ModelEntry) -> Path:
        self.fetches += 1
        if self.fail_fetch:
            raise DomainError("unavailable", ErrorCode.INFERENCE_CHECKSUM_MISMATCH, self.fail_fetch)
        return Path(e.file)


def registry(store: FakeStore) -> ModelRegistry:
    return ModelRegistry(store, MockRuntime([PREDICTOR]), [PREDICTOR])


def test_loads_then_skips_unchanged_versions() -> None:
    store = FakeStore()
    store.entries["tabular-classifier"] = entry("1.0.0")
    models = registry(store)

    first = models.reload()
    second = models.reload()

    assert first[0].change == "loaded"
    assert first[0].version == "1.0.0"
    assert second[0].change == "unchanged"
    assert store.fetches == 1
    assert models.ready


def test_failed_reload_keeps_serving_the_previous_version() -> None:
    store = FakeStore()
    store.entries["tabular-classifier"] = entry("1.0.0")
    models = registry(store)
    models.reload()

    store.entries["tabular-classifier"] = entry("2.0.0", sha="b")
    store.fail_fetch = "corrupt download"
    status = models.reload()[0]

    assert status.change == "failed"
    assert status.version == "1.0.0"  # still the old one
    assert status.error == "INFERENCE_CHECKSUM_MISMATCH: corrupt download"
    assert models.model_for(PREDICTOR).entry.version == "1.0.0"


def test_incompatible_metadata_is_rejected() -> None:
    store = FakeStore()
    store.entries["tabular-classifier"] = entry("1.0.0", metadata={"labels": ["a"]})
    models = registry(store)
    status = models.reload()[0]
    assert status.status == "not_loaded"
    assert "features" in (status.error or "")
    with pytest.raises(DomainError) as error:
        models.model_for(PREDICTOR)
    assert error.value.code == "INFERENCE_MODEL_NOT_LOADED"


def test_missing_manifest_entry_and_broken_manifest() -> None:
    store = FakeStore()
    models = registry(store)
    assert models.reload()[0].error == "not in the manifest"

    def broken() -> Manifest:
        raise OSError("bucket unreachable")

    store.manifest = broken  # type: ignore[method-assign]
    assert models.reload()[0].error == "manifest: OSError: bucket unreachable"


def test_one_model_per_predictor() -> None:
    with pytest.raises(ValueError, match="only one predictor"):
        ModelRegistry(
            FakeStore(),
            MockRuntime([]),
            [PREDICTOR, TabularClassifier("other", model="tabular-classifier")],
        )
