"""Embedding models (`<provider>:<model>`, same providers and keys as LLM_*).

`mock:*` is a deterministic feature-hashing embedder: texts that share words
get similar vectors, so retrieval behaves sensibly in development and tests
without any provider (Pydantic AI's TestEmbeddingModel returns constant
vectors, which makes every search tie).
"""

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic_ai import Embedder
from pydantic_ai.embeddings import EmbeddingModel, EmbeddingResult, EmbeddingSettings
from pydantic_ai.embeddings.google import GoogleEmbeddingModel
from pydantic_ai.embeddings.openai import OpenAIEmbeddingModel
from pydantic_ai.embeddings.result import EmbedInputType
from pydantic_ai.usage import RequestUsage

from app.core.llm.providers import Providers
from app.core.llm.settings import ModelSpec

_WORD = re.compile(r"\w+", re.UNICODE)


class HashingEmbeddingModel(EmbeddingModel):
    """Unigrams + bigrams hashed into `dimensions` buckets, L2-normalised."""

    def __init__(self, name: str = "hash", *, dimensions: int = 1536) -> None:
        super().__init__()
        self._name = name
        self._dimensions = dimensions

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def system(self) -> str:
        return "mock"

    async def embed(
        self,
        inputs: str | Sequence[str],
        *,
        input_type: EmbedInputType,
        settings: EmbeddingSettings | None = None,  # noqa: ARG002 - interface
    ) -> EmbeddingResult:
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        return EmbeddingResult(
            embeddings=[self._vector(text) for text in texts],
            inputs=texts,
            input_type=input_type,
            model_name=self._name,
            provider_name="mock",
            timestamp=datetime.now(UTC),
            usage=RequestUsage(input_tokens=sum(len(_WORD.findall(t)) for t in texts)),
        )

    def _vector(self, text: str) -> list[float]:
        words = [w.lower() for w in _WORD.findall(text)]
        features = words + [f"{a} {b}" for a, b in itertools.pairwise(words)]
        vector = [0.0] * self._dimensions
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimensions
            vector[bucket] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


def build_embedder(model: str, *, dimensions: int, providers: Providers) -> Embedder:
    """`openai:text-embedding-3-small` → an Embedder producing `dimensions`-long vectors."""
    spec = ModelSpec.parse("embedding", model)
    s = providers.settings
    embedding_model: EmbeddingModel
    match spec.provider:
        case "openai":
            _require(s.openai_api_key, "LLM_OPENAI_API_KEY", model)
            embedding_model = OpenAIEmbeddingModel(spec.model, provider=providers.openai)
        case "openai-compatible":
            _require(s.openai_compatible_base_url, "LLM_OPENAI_COMPATIBLE_BASE_URL", model)
            embedding_model = OpenAIEmbeddingModel(spec.model, provider=providers.openai_compatible)
        case "google":
            _require(s.google_api_key, "LLM_GOOGLE_API_KEY", model)
            embedding_model = GoogleEmbeddingModel(spec.model, provider=providers.google)
        case "mock":
            embedding_model = HashingEmbeddingModel(spec.model, dimensions=dimensions)
    # OpenAI and Gemini shorten vectors natively (Matryoshka); local servers
    # usually reject the parameter, so their model must already match.
    settings = (
        EmbeddingSettings(dimensions=dimensions) if spec.provider in ("openai", "google") else None
    )
    return Embedder(embedding_model, settings=settings)


def _require(value: object, variable: str, model: str) -> None:
    if not value:
        raise ValueError(f"{variable} is required for the embedding model '{model}'")
