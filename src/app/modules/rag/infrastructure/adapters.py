"""Pydantic AI adapters for the RAG ports (embeddings, answers) + the no-op reranker."""

from collections.abc import AsyncIterator, Sequence

from pydantic_ai import Agent, AgentRunResultEvent, Embedder, PartDeltaEvent, PartStartEvent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    TextPartDelta,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage

from app.core.llm.catalog import LlmCatalog
from app.core.llm.errors import translate_llm_errors
from app.core.metrics import record_llm_usage
from app.modules.rag.application.ports import AnswerPrompt, GeneratedText, Usage
from app.shared.contracts.rag import KnowledgeHit
from app.shared.domain.errors import DomainError
from app.shared.errors import ErrorCode


class PydanticAiEmbedder:
    def __init__(self, embedder: Embedder, *, dimensions: int, batch_size: int, name: str) -> None:
        self._embedder = embedder
        self.dimensions = dimensions
        self._batch_size = batch_size
        self._name = name

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with translate_llm_errors(model=self._name):
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                result = await self._embedder.embed_documents(batch)
                vectors.extend(self._check(list(v)) for v in result.embeddings)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        with translate_llm_errors(model=self._name):
            result = await self._embedder.embed_query(text)
        return self._check(list(result.embeddings[0]))

    def _check(self, vector: list[float]) -> list[float]:
        if len(vector) != self.dimensions:
            raise DomainError(
                "unavailable",
                ErrorCode.RAG_EMBEDDING_MISMATCH,
                "The embedding model returned vectors of an unexpected size.",
                {"expected": self.dimensions, "actual": len(vector), "model": self._name},
            )
        return vector


class PydanticAiAnswerModel:
    def __init__(self, catalog: LlmCatalog) -> None:
        self._catalog = catalog

    def resolve_alias(self, alias: str | None) -> str:
        return self._catalog.resolve(alias).spec.alias

    async def generate(self, prompt: AnswerPrompt, *, model: str) -> GeneratedText:
        agent = self._agent(model, prompt)
        with translate_llm_errors(model=model):
            result = await agent.run(
                prompt.prompt,
                message_history=_history(prompt),
                model_settings=ModelSettings(max_tokens=prompt.max_output_tokens),
                timeout=self._catalog.settings.timeout_seconds,
            )
        return GeneratedText(result.output, _usage(result.usage, model))

    async def stream(
        self, prompt: AnswerPrompt, *, model: str
    ) -> AsyncIterator[str | GeneratedText]:
        agent = self._agent(model, prompt)
        with translate_llm_errors(model=model):
            async with agent.run_stream_events(
                prompt.prompt,
                message_history=_history(prompt),
                model_settings=ModelSettings(max_tokens=prompt.max_output_tokens),
                timeout=self._catalog.settings.timeout_seconds,
            ) as events:
                async for event in events:
                    match event:
                        case PartStartEvent(part=TextPart(content=text)) if text:
                            yield text
                        case PartDeltaEvent(delta=TextPartDelta(content_delta=text)) if text:
                            yield text
                        case AgentRunResultEvent(result=result):
                            yield GeneratedText(result.output, _usage(result.usage, model))
                        case _:
                            pass

    def _agent(self, alias: str, prompt: AnswerPrompt) -> Agent[None, str]:
        return Agent(
            self._catalog.resolve(alias).model,
            instructions="\n\n".join(prompt.instructions),
            name="rag-answer",
        )


class NoopReranker:
    """Keeps the fused order. Replace with a cross-encoder or a rerank API
    (Cohere, Voyage) by implementing the `Reranker` port."""

    async def rerank(self, query: str, hits: Sequence[KnowledgeHit]) -> list[KnowledgeHit]:  # noqa: ARG002
        return list(hits)


def _history(prompt: AnswerPrompt) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content)])
        if role == "user"
        else ModelResponse(parts=[TextPart(content)])
        for role, content in prompt.history
    ]


def _usage(usage: RunUsage, model: str) -> Usage:
    record_llm_usage("rag", model, usage.input_tokens or 0, usage.output_tokens or 0)
    return Usage(usage.input_tokens or 0, usage.output_tokens or 0, usage.requests)
