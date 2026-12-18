"""Stage 4 - Hybrid retrieval: dense (FAISS) + sparse (BM25), fused with RRF."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from src.fusion import reciprocal_rank_fusion

MODES = ("hybrid", "dense", "bm25")


@dataclass
class RetrievedChunk:
    document: object  # langchain_core.documents.Document
    score: float  # fused RRF score
    ranks: dict[str, int] = field(default_factory=dict)  # retriever -> 1-based rank
    raw_scores: dict[str, float] = field(default_factory=dict)  # retriever -> native score

    @property
    def chunk_id(self) -> str:
        return self.document.metadata["chunk_id"]

    @property
    def source(self) -> str:
        return self.document.metadata["source"]

    @property
    def page(self) -> int:
        return self.document.metadata["page"]

    @property
    def text(self) -> str:
        return self.document.page_content


class HybridRetriever:
    """Gets candidate_k results from each retriever, fuses them, keeps top_k.

    Taking a larger candidate pool (e.g. 20) than the final top_k (e.g. 5)
    lets a chunk that is #8 for BM25 and #6 for FAISS rise to the top after fusion.
    """

    def __init__(self, vector_index, bm25_index, candidate_k: int = 20, rrf_k: int = 60,
                 weights: dict[str, float] | None = None):
        self.vector_index = vector_index
        self.bm25_index = bm25_index
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.weights = weights

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[RetrievedChunk]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

        results = {}
        if mode in ("hybrid", "dense"):
            results["dense"] = self.vector_index.search(query, self.candidate_k)
        if mode in ("hybrid", "bm25"):
            results["bm25"] = self.bm25_index.search(query, self.candidate_k)

        docs_by_id: dict[str, object] = {}
        raw_scores: dict[str, dict[str, float]] = defaultdict(dict)
        ranked_ids: dict[str, list[str]] = {}
        for name, hits in results.items():
            ids = []
            for doc, score in hits:
                cid = doc.metadata["chunk_id"]
                docs_by_id[cid] = doc
                raw_scores[cid][name] = float(score)
                ids.append(cid)
            ranked_ids[name] = ids

        fused = reciprocal_rank_fusion(ranked_ids, k=self.rrf_k, weights=self.weights)
        return [
            RetrievedChunk(docs_by_id[cid], score, ranks, raw_scores[cid])
            for cid, score, ranks in fused[:top_k]
        ]
