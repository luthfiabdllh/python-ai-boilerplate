"""Resolves model aliases (LLM_MODELS) to Pydantic AI models.

One provider client per provider is shared by every alias that uses it.
Models are built lazily on first use and cached; nothing reads environment
variables except `LlmSettings`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

from pydantic_ai.models import Model
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider

from app.core.llm.mock import mock_model
from app.core.llm.settings import DEFAULT_ALIAS, LlmSettings, ModelSpec
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode


@dataclass(frozen=True)
class ResolvedModel:
    spec: ModelSpec
    model: Model


class LlmCatalog:
    """`overrides` replaces the model behind existing aliases with a ready-made
    Pydantic AI model: a `FallbackModel` across providers, a custom provider,
    or a `FunctionModel` in tests."""

    def __init__(
        self, settings: LlmSettings, *, overrides: Mapping[str, Model] | None = None
    ) -> None:
        self.settings = settings
        self._specs = settings.specs
        unknown = set(overrides or {}) - set(self._specs)
        if unknown:
            raise ValueError(f"Model overrides for unknown aliases: {', '.join(sorted(unknown))}")
        self._models: dict[str, Model] = dict(overrides or {})

    @property
    def specs(self) -> list[ModelSpec]:
        return list(self._specs.values())

    def resolve(self, alias: str | None = None) -> ResolvedModel:
        name = alias or DEFAULT_ALIAS
        spec = self._specs.get(name)
        if spec is None:
            raise DomainError(
                "validation",
                ErrorCode.LLM_MODEL_UNKNOWN,
                f"Unknown model '{name}'.",
                {"available": sorted(self._specs)},
            )
        if name not in self._models:
            self._models[name] = self._build(spec)
        return ResolvedModel(spec=spec, model=self._models[name])

    def _build(self, spec: ModelSpec) -> Model:
        match spec.provider:
            case "openai":
                return OpenAIResponsesModel(spec.model, provider=self._openai)
            case "openai-compatible":
                return OpenAIChatModel(spec.model, provider=self._openai_compatible)
            case "google":
                return GoogleModel(spec.model, provider=self._google)
            case "mock":
                return mock_model(spec.model)

    @cached_property
    def _openai(self) -> OpenAIProvider:
        s = self.settings
        return OpenAIProvider(base_url=s.openai_base_url, api_key=s.openai_api_key)

    @cached_property
    def _openai_compatible(self) -> OpenAIProvider:
        s = self.settings
        # Local servers (Ollama, vLLM) usually ignore the key but the SDK requires one.
        return OpenAIProvider(
            base_url=s.openai_compatible_base_url,
            api_key=s.openai_compatible_api_key or "not-needed",
        )

    @cached_property
    def _google(self) -> GoogleProvider:
        return GoogleProvider(api_key=self.settings.google_api_key)
