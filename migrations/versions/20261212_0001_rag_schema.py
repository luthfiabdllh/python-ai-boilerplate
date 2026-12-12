"""rag schema: documents + chunks (pgvector, full text)

The embedding size is read from RAG_EMBEDDING_DIMENSIONS when this migration
runs (default 1536). The app refuses to start when the column and the setting
disagree; changing the size later needs a new migration and a re-ingest.

Revision ID: 0001
Revises:
Create Date: 2026-12-12
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from app.modules.rag.settings import RagSettings

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    dimensions = RagSettings().embedding_dimensions

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE SCHEMA IF NOT EXISTS rag")

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column("namespace", sa.String(64), nullable=False),
        sa.Column("external_id", sa.String(255), nullable=False),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("content_type", sa.String(16), nullable=False),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("chunk_count", sa.Integer, nullable=False),
        sa.Column("version", sa.Integer, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("namespace", "external_id", name="documents_namespace_external_id_key"),
        schema="rag",
    )
    op.create_index(
        "documents_metadata_idx", "documents", ["metadata"], schema="rag", postgresql_using="gin"
    )

    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=False), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=False),
            sa.ForeignKey("rag.documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("namespace", sa.String(64), nullable=False),
        sa.Column("ordinal", sa.Integer, nullable=False),
        sa.Column("heading", sa.Text),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("tokens", sa.Integer, nullable=False),
        sa.Column("embedding", Vector(dimensions), nullable=False),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR,
            sa.Computed(
                "to_tsvector('simple'::regconfig, coalesce(heading, '') || ' ' || content)",
                persisted=True,
            ),
        ),
        schema="rag",
    )
    op.create_index("chunks_document_id_idx", "chunks", ["document_id"], schema="rag")
    op.create_index("chunks_namespace_idx", "chunks", ["namespace"], schema="rag")
    op.create_index("chunks_tsv_idx", "chunks", ["tsv"], schema="rag", postgresql_using="gin")
    op.create_index(
        "chunks_embedding_idx",
        "chunks",
        ["embedding"],
        schema="rag",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_table("chunks", schema="rag")
    op.drop_table("documents", schema="rag")
    op.execute("DROP SCHEMA IF EXISTS rag")
