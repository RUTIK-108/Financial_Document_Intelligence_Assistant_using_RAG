"""Retrieval tests with a fake dense index, so no embedding model is downloaded."""
from types import SimpleNamespace

import pytest

from src.bm25_index import BM25Index, tokenize
from src.retriever import HybridRetriever


def chunk(cid, text, page=1):
    return SimpleNamespace(page_content=text, metadata={"chunk_id": cid, "source": "r.pdf", "page": page})


CHUNKS = [
    chunk("c1", "Total revenue was $4,812.5 million in fiscal 2024.", 1),
    chunk("c2", "Operating margin expanded to 21.2% on higher gross margin.", 3),
    chunk("c3", "Free cash flow was $812.3 million after capital expenditures.", 4),
    chunk("c4", "Approximately 38% of revenue is generated outside the United States.", 5),
]


class FakeDense:
    """Pretends the embedding model ranks c2 first, then c1."""

    def search(self, query, k):
        return [(CHUNKS[1], 0.9), (CHUNKS[0], 0.8)][:k]


def test_tokenize_keeps_financial_numbers_whole():
    assert tokenize("Revenue was $4,812.5 million in FY2024") == ["revenue", "4,812.5", "million", "fy2024"]


def test_bm25_finds_exact_terms():
    results = BM25Index(CHUNKS).search("free cash flow", k=3)
    assert results[0][0].metadata["chunk_id"] == "c3"
    assert all(score > 0 for _, score in results)


def test_bm25_empty_index_and_query():
    assert BM25Index([]).search("revenue", 5) == []
    assert BM25Index(CHUNKS).search("the of and", 5) == []


def test_hybrid_combines_both_retrievers():
    retriever = HybridRetriever(FakeDense(), BM25Index(CHUNKS), candidate_k=5, rrf_k=60)
    results = retriever.retrieve("total revenue 2024", top_k=3, mode="hybrid")
    top = results[0]
    assert top.chunk_id == "c1"  # rank 1 in BM25 + rank 2 dense beats rank 1 dense only
    assert top.ranks == {"bm25": 1, "dense": 2}
    assert top.page == 1 and top.source == "r.pdf"


def test_single_modes_use_one_retriever():
    retriever = HybridRetriever(FakeDense(), BM25Index(CHUNKS))
    assert [c.chunk_id for c in retriever.retrieve("q", top_k=2, mode="dense")] == ["c2", "c1"]
    assert all(set(c.ranks) == {"bm25"} for c in retriever.retrieve("revenue", top_k=2, mode="bm25"))


def test_invalid_mode():
    with pytest.raises(ValueError):
        HybridRetriever(FakeDense(), BM25Index(CHUNKS)).retrieve("q", mode="magic")
