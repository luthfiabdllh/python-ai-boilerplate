"""Provider clients built from `LlmSettings`, shared by chat and embedding models.

One client per provider kind, created on first use, so every alias and the
embedder reuse the same HTTP connection pool and credentials.
"""

from functools import cached_property

from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider

from app.core.llm.settings import LlmSettings


class Providers:
    def __init__(self, settings: LlmSettings) -> None:
        self.settings = settings

    @cached_property
    def openai(self) -> OpenAIProvider:
        s = self.settings
        return OpenAIProvider(base_url=s.openai_base_url, api_key=s.openai_api_key)

    @cached_property
    def openai_compatible(self) -> OpenAIProvider:
        s = self.settings
        # Local servers (Ollama, vLLM) usually ignore the key but the SDK requires one.
        return OpenAIProvider(
            base_url=s.openai_compatible_base_url,
            api_key=s.openai_compatible_api_key or "not-needed",
        )

    @cached_property
    def google(self) -> GoogleProvider:
        return GoogleProvider(api_key=self.settings.google_api_key)
