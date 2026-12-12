"""`.env.example` must work as is: the quick start copies it to `.env`."""

from pathlib import Path

import pytest
from pydantic_settings import BaseSettings

from app.core.config import Settings
from app.core.database import DatabaseSettings
from app.core.llm.settings import LlmSettings
from app.modules.agents.settings import AgentsSettings
from app.modules.chat.settings import ChatSettings
from app.modules.inference.settings import InferenceSettings
from app.modules.rag.settings import RagSettings

ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"


@pytest.mark.parametrize(
    "settings_class",
    [
        Settings,
        LlmSettings,
        DatabaseSettings,
        ChatSettings,
        RagSettings,
        InferenceSettings,
        AgentsSettings,
    ],
)
def test_env_example_loads(settings_class: type[BaseSettings]) -> None:
    settings = settings_class(_env_file=ENV_EXAMPLE)
    defaults = {name: field.default for name, field in settings_class.model_fields.items()}
    empty = [name for name, value in settings.model_dump().items() if value == "" != defaults[name]]
    assert empty == []  # `FOO=` means "use the default", never ""


def test_empty_values_fall_back_to_defaults() -> None:
    rag = RagSettings(_env_file=ENV_EXAMPLE)
    assert rag.min_similarity is None
    assert rag.answer_min_similarity == 0.1  # mock embeddings by default
