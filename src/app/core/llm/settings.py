"""LLM configuration (`LLM_*`), shared by every module that calls a model.

Models are addressed by **alias**, never by provider name, so callers pick
from an allowlist and a project can swap providers without touching callers:

    LLM_MODELS=default=openai:gpt-5.2,fast=google:gemini-3-flash,local=openai-compatible:llama3.3

Providers: `openai` (OpenAI Responses API), `openai-compatible` (any
OpenAI-compatible Chat Completions endpoint: Ollama, vLLM, LM Studio, a
gateway), `google` (Gemini API) and `mock` (deterministic, no network; not
allowed in production).
"""

from dataclasses import dataclass
from typing import Annotated, Literal, get_args

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import NoDecode, SettingsConfigDict

from app.core.config import ModuleSettings

type Provider = Literal["openai", "openai-compatible", "google", "mock"]
PROVIDERS: tuple[str, ...] = get_args(Provider.__value__)
DEFAULT_ALIAS = "default"


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    provider: Provider
    model: str

    @classmethod
    def parse(cls, alias: str, value: str) -> "ModelSpec":
        provider, sep, model = value.partition(":")
        if not sep or not model or provider not in PROVIDERS:
            raise ValueError(
                f"LLM_MODELS entry '{alias}={value}' must be '<provider>:<model>' "
                f"with provider in {', '.join(PROVIDERS)}"
            )
        return cls(alias=alias, provider=provider, model=model)  # type: ignore[arg-type]


def _parse_models(value: object) -> object:
    """`"a=openai:x, b=google:y"` → `{"a": "openai:x", "b": "google:y"}`."""
    if not isinstance(value, str):
        return value
    models: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in value.split(","))):
        alias, sep, spec = item.partition("=")
        if not sep:
            raise ValueError(f"LLM_MODELS entry '{item}' must be '<alias>=<provider>:<model>'")
        models[alias.strip()] = spec.strip()
    return models


class LlmSettings(ModuleSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", extra="ignore", frozen=True
    )

    #: alias → `<provider>:<model>`; the `default` alias is required.
    models: Annotated[dict[str, str], NoDecode] = Field(
        default_factory=lambda: {DEFAULT_ALIAS: "mock:echo"}
    )
    #: Upper bound for one model run (all requests and retries included).
    timeout_seconds: float = Field(default=60.0, gt=0)

    openai_api_key: SecretStr | None = None
    #: Only for a proxy/gateway in front of OpenAI; empty = api.openai.com.
    openai_base_url: str | None = None
    #: e.g. http://localhost:11434/v1 (Ollama), http://vllm:8000/v1
    openai_compatible_base_url: str | None = None
    openai_compatible_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None

    @field_validator("models", mode="before")
    @classmethod
    def _models(cls, value: object) -> object:
        return _parse_models(value)

    @model_validator(mode="after")
    def _check(self) -> "LlmSettings":
        specs = self.specs  # validates every entry
        if DEFAULT_ALIAS not in specs:
            raise ValueError(f"LLM_MODELS must define the '{DEFAULT_ALIAS}' alias")
        providers = {spec.provider for spec in specs.values()}
        problems = []
        if "openai" in providers and not self.openai_api_key:
            problems.append("LLM_OPENAI_API_KEY is required for openai:* models")
        if "openai-compatible" in providers and not self.openai_compatible_base_url:
            problems.append(
                "LLM_OPENAI_COMPATIBLE_BASE_URL is required for openai-compatible:* models"
            )
        if "google" in providers and not self.google_api_key:
            problems.append("LLM_GOOGLE_API_KEY is required for google:* models")
        if self.is_production and "mock" in providers:
            problems.append("mock:* models are not allowed in production")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def specs(self) -> dict[str, ModelSpec]:
        return {alias: ModelSpec.parse(alias, value) for alias, value in self.models.items()}
