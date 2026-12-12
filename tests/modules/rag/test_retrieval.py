from app.modules.rag.domain.retrieval import reciprocal_rank_fusion, relevant
from app.shared.contracts.rag import KnowledgeHit


def hit(chunk_id: str, similarity: float = 0.5) -> KnowledgeHit:
    return KnowledgeHit(chunk_id, "d", "e", "t", None, "c", 0.0, similarity)


def test_chunks_found_by_both_retrievers_rank_first() -> None:
    by_vector = [hit("a"), hit("b"), hit("c")]
    by_keyword = [hit("c"), hit("d")]
    fused = reciprocal_rank_fusion([by_vector, by_keyword], top_k=10)
    assert [h.chunk_id for h in fused] == ["c", "a", "b", "d"]
    assert fused[0].score == round(1 / 63 + 1 / 61, 6)


def test_top_k_limits_the_result() -> None:
    fused = reciprocal_rank_fusion([[hit("a"), hit("b"), hit("c")]], top_k=2)
    assert [h.chunk_id for h in fused] == ["a", "b"]


def test_relevance_is_judged_by_similarity() -> None:
    hits = [hit("a", 0.8), hit("b", 0.29), hit("c", 0.3)]
    assert [h.chunk_id for h in relevant(hits, min_similarity=0.3)] == ["a", "c"]
