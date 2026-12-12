from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from app.core.llm.catalog import LlmCatalog
from app.core.llm.mock import mock_model
from app.core.llm.settings import LlmSettings, ModelSpec


def settings(**values: Any) -> LlmSettings:
    return LlmSettings(_env_file=None, **values)


def test_models_are_parsed_from_alias_pairs() -> None:
    s = settings(
        models="default=mock:echo, local=openai-compatible:llama3.3",
        openai_compatible_base_url="http://ollama:11434/v1",
    )
    assert s.specs == {
        "default": ModelSpec("default", "mock", "echo"),
        "local": ModelSpec("local", "openai-compatible", "llama3.3"),
    }


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"models": "fast=mock:x"}, "'default' alias"),
        ({"models": "default"}, "'<alias>=<provider>:<model>'"),
        ({"models": "default=anthropic:claude"}, "provider in"),
        ({"models": "default=openai:gpt-5.2"}, "LLM_OPENAI_API_KEY"),
        ({"models": "default=google:gemini-3-flash"}, "LLM_GOOGLE_API_KEY"),
        ({"models": "default=openai-compatible:llama"}, "LLM_OPENAI_COMPATIBLE_BASE_URL"),
        ({"models": "default=mock:echo", "app_env": "production"}, "not allowed in production"),
    ],
)
def test_invalid_configuration_fails_at_startup(values: dict[str, Any], message: str) -> None:
    if "app_env" in values:
        values = {**values, "APP_ENV": values.pop("app_env")}
    with pytest.raises(ValidationError, match=message):
        settings(**values)


def test_catalog_builds_one_model_per_provider_kind() -> None:
    catalog = LlmCatalog(
        settings(
            models="default=openai:gpt-5.2,local=openai-compatible:llama3.3,gem=google:gemini-3-flash",
            openai_api_key="sk-test",
            openai_compatible_base_url="http://ollama:11434/v1",
            google_api_key="g-test",
        )
    )
    assert isinstance(catalog.resolve().model, OpenAIResponsesModel)
    assert isinstance(catalog.resolve("local").model, OpenAIChatModel)
    assert isinstance(catalog.resolve("gem").model, GoogleModel)
    assert catalog.resolve("local").model is catalog.resolve("local").model  # cached


def test_overrides_must_target_known_aliases() -> None:
    with pytest.raises(ValueError, match="unknown aliases: nope"):
        LlmCatalog(settings(), overrides={"nope": mock_model("x")})
