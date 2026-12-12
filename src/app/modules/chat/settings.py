"""Chat module configuration (`CHAT_*`). Model access is configured by `LLM_*`."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from app.core.config import ModuleSettings


class ChatSettings(ModuleSettings):
    model_config = SettingsConfigDict(
        env_prefix="CHAT_", env_file=".env", extra="ignore", frozen=True
    )

    #: Per request: messages in the conversation, and characters across them.
    max_messages: int = Field(default=100, ge=1)
    max_input_chars: int = Field(default=200_000, ge=1)
    #: Used when the caller does not set `maxOutputTokens`, and its upper bound.
    default_max_output_tokens: int = Field(default=1024, ge=1)
    max_output_tokens: int = Field(default=8192, ge=1)
