"""RAG module configuration (`RAG_*`). Provider keys come from `LLM_*`, the
database from `DATABASE_*`."""

from pydantic import Field, model_validator
from pydantic_settings import SettingsConfigDict

from app.core.config import ModuleSettings


class RagSettings(ModuleSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", env_file=".env", extra="ignore", frozen=True
    )

    # ── Embeddings ───────────────────────────────────────────────────────────
    #: `<provider>:<model>`: openai | openai-compatible | google | mock
    embedding_model: str = "mock:hash"
    #: Must equal the `vector(N)` column created by the migration. Changing the
    #: model or this value means a new migration + re-ingesting every document.
    embedding_dimensions: int = Field(default=1536, ge=8, le=2000)
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)

    # ── Ingestion ────────────────────────────────────────────────────────────
    #: Estimated tokens per chunk (≈ 4 characters per token) and shared between neighbours.
    chunk_size: int = Field(default=500, ge=20)
    chunk_overlap: int = Field(default=75, ge=0)
    max_document_chars: int = Field(default=1_000_000, ge=1)

    # ── Retrieval ────────────────────────────────────────────────────────────
    default_top_k: int = Field(default=5, ge=1)
    max_top_k: int = Field(default=50, ge=1)
    #: Each retriever (vector, keyword) returns top_k * this before fusion.
    candidate_multiplier: int = Field(default=4, ge=1)

    # ── Answers ──────────────────────────────────────────────────────────────
    #: Chunks less similar than this never ground an answer; with none left the
    #: model is not called and `no_answer_message` is returned. Scores depend on
    #: the embedding model: tune it with real questions. Empty = 0.3, or 0.1 for
    #: `mock:*` (hashing vectors score lower).
    min_similarity: float | None = Field(default=None, ge=-1, le=1)
    no_answer_message: str = "I could not find this in the knowledge base."
    answer_max_output_tokens: int = Field(default=1024, ge=1)
    max_history_messages: int = Field(default=20, ge=0)

    @property
    def answer_min_similarity(self) -> float:
        if self.min_similarity is not None:
            return self.min_similarity
        return 0.1 if self.embedding_model.startswith("mock:") else 0.3

    @model_validator(mode="after")
    def _check(self) -> "RagSettings":
        if self.chunk_overlap >= self.chunk_size // 2:
            raise ValueError("RAG_CHUNK_OVERLAP must be less than half of RAG_CHUNK_SIZE")
        if self.is_production and self.embedding_model.startswith("mock:"):
            raise ValueError("RAG_EMBEDDING_MODEL=mock:* is not allowed in production")
        return self
