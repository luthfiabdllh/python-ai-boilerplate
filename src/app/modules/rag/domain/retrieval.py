"""Hybrid retrieval: fuse vector and keyword rankings, decide what is relevant."""

from collections.abc import Sequence
from dataclasses import replace

from app.shared.contracts.rag import KnowledgeHit

#: Standard RRF constant: dampens the weight of the very first ranks.
RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[KnowledgeHit]], *, top_k: int, k: int = RRF_K
) -> list[KnowledgeHit]:
    """Merges rankings (each best first): score = Σ 1 / (k + rank) over the
    rankings that contain the chunk.

    Rank-based, so vector similarities and keyword scores (different scales)
    can be combined without normalisation.
    """
    scores: dict[str, float] = {}
    hits: dict[str, KnowledgeHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            hits.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:top_k]
    return [replace(hits[chunk_id], score=round(scores[chunk_id], 6)) for chunk_id in ordered]


def relevant(hits: Sequence[KnowledgeHit], *, min_similarity: float) -> list[KnowledgeHit]:
    """Hits close enough to the question to ground an answer.

    Keyword matches are judged by similarity too: with a language-agnostic
    full-text config, common words match almost every chunk.
    """
    return [hit for hit in hits if hit.similarity >= min_similarity]
