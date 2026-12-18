"""Stage 3a - Dense retrieval: a FAISS index over chunk embeddings."""
from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

# Vectors are L2-normalised, so max inner product == cosine similarity (higher is better).
_DISTANCE = DistanceStrategy.MAX_INNER_PRODUCT


class VectorIndex:
    """Thin wrapper around LangChain's FAISS store, keyed by chunk_id."""

    def __init__(self, embeddings, store: FAISS | None = None):
        self.embeddings = embeddings
        self.store = store

    @property
    def is_empty(self) -> bool:
        return self.store is None or self.store.index.ntotal == 0

    def add(self, chunks: list[Document]) -> None:
        if not chunks:
            return
        ids = [c.metadata["chunk_id"] for c in chunks]
        if self.store is None:
            self.store = FAISS.from_documents(chunks, self.embeddings, ids=ids, distance_strategy=_DISTANCE)
        else:
            self.store.add_documents(chunks, ids=ids)

    def delete(self, chunk_ids: list[str]) -> None:
        if self.store is not None and chunk_ids:
            self.store.delete(chunk_ids)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Return up to k (chunk, cosine similarity) pairs, best first."""
        if self.is_empty:
            return []
        return self.store.similarity_search_with_score(query, k=k)

    def save(self, folder: Path) -> None:
        if self.store is not None:
            folder.mkdir(parents=True, exist_ok=True)
            self.store.save_local(str(folder))

    @classmethod
    def load(cls, folder: Path, embeddings) -> "VectorIndex":
        if not (folder / "index.faiss").exists():
            return cls(embeddings)
        # The pickle was written by this app itself, so deserialising it is safe.
        store = FAISS.load_local(
            str(folder), embeddings, allow_dangerous_deserialization=True, distance_strategy=_DISTANCE
        )
        return cls(embeddings, store)
