"""Stage 3b - Sparse (keyword) retrieval with BM25.

Dense embeddings are good at meaning ("profitability" ~ "operating margin") but
weak at exact tokens. Financial questions are full of exact tokens: "EBITDA",
"FY2024", "10-K", "Note 7", "$4,812.5". BM25 scores exact term overlap, so it
catches what the embedding model blurs.
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

# Keeps numbers with their separators together: "4,812.5", "21.2", "2024".
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its "
    "of on or that the their this to was were what when which who why with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """In-memory BM25 index. Rebuilt from the chunk list (it takes well under a second)."""

    def __init__(self, chunks: list):
        self.chunks = list(chunks)
        self._bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks]) if self.chunks else None

    def search(self, query: str, k: int) -> list[tuple[object, float]]:
        """Return up to k (chunk, bm25 score) pairs, best first. Zero-score chunks are dropped."""
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        top = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]
