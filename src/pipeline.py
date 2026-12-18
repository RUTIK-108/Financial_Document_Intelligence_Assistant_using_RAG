"""The RAG pipeline: owns the indexes and runs ingest -> retrieve -> generate -> cite."""
from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from src.bm25_index import BM25Index
from src.citations import NOT_FOUND_MESSAGE, citation_coverage, extract_citation_numbers, is_abstention
from src.config import Settings, settings as default_settings
from src.embeddings import get_embeddings
from src.generator import GeminiGenerator
from src.ingestion import chunk_documents, image_text_documents, load_pdf
from src.retriever import HybridRetriever, RetrievedChunk
from src.vector_store import VectorIndex


@dataclass
class Citation:
    number: int  # the [n] used in the answer
    source: str
    page: int
    chunk_id: str


@dataclass
class RAGResponse:
    question: str
    answer: str
    retrieved: list[RetrievedChunk]
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)  # [n] that point at no passage
    abstained: bool = False
    citation_coverage: float = 1.0
    latency_s: float = 0.0


class RAGPipeline:
    """Persistent store layout (index/):
        faiss/index.faiss, faiss/index.pkl   dense vectors + docstore
        chunks.json                          chunk text + metadata (BM25 is rebuilt from it)
    """

    def __init__(self, cfg: Settings = default_settings):
        self.cfg = cfg
        self.embeddings = get_embeddings(cfg.embedding_model)
        self.chunks: list[Document] = self._load_chunks()
        self.vector_index = VectorIndex.load(self._faiss_dir, self.embeddings)
        self.bm25_index = BM25Index(self.chunks)
        self._generator: GeminiGenerator | None = None

    # ------------------------------------------------------------------ storage
    @property
    def _faiss_dir(self) -> Path:
        return self.cfg.index_dir / "faiss"

    @property
    def _chunks_file(self) -> Path:
        return self.cfg.index_dir / "chunks.json"

    def _load_chunks(self) -> list[Document]:
        if not self._chunks_file.exists():
            return []
        data = json.loads(self._chunks_file.read_text(encoding="utf-8"))
        return [Document(page_content=d["text"], metadata=d["metadata"]) for d in data]

    def _save(self) -> None:
        self.cfg.index_dir.mkdir(parents=True, exist_ok=True)
        payload = [{"text": c.page_content, "metadata": c.metadata} for c in self.chunks]
        self._chunks_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        self.vector_index.save(self._faiss_dir)

    # ------------------------------------------------------------------ indexing
    def indexed_sources(self) -> dict[str, int]:
        """File name -> number of chunks."""
        return dict(Counter(c.metadata["source"] for c in self.chunks))

    def _read_images(self, path: Path, pages: list[Document], progress=None) -> list[Document]:
        """Text from screenshots / scanned pages via Gemini vision (skipped if disabled or no API key)."""
        if not (self.cfg.vision_ocr and self.cfg.gemini_api_key):
            return []
        from src.vision import read_image_text

        existing = {d.metadata["page"]: d.page_content for d in pages}
        image_text = read_image_text(path, self.generator, existing, self.cfg.vision_min_coverage,
                                     progress=progress)
        return image_text_documents(path.name, image_text)

    def ingest(self, pdf_paths: list[str | Path], progress=None) -> dict:
        """Parse, read images, chunk, embed and index PDFs. Files already indexed (same name) are skipped.

        progress(file_name, done, total, page) is called while page images are being read.
        """
        existing = set(self.indexed_sources())
        new_chunks: list[Document] = []
        added, skipped, empty = [], [], []
        image_pages = 0
        for p in map(Path, pdf_paths):
            if p.name in existing:
                skipped.append(p.name)
                continue
            pages = load_pdf(p)
            file_progress = (lambda done, total, page, _n=p.name: progress(_n, done, total, page)) if progress else None
            image_docs = self._read_images(p, pages, file_progress)
            image_pages += len(image_docs)
            chunks = chunk_documents(pages + image_docs, self.cfg.chunk_size, self.cfg.chunk_overlap)
            if not chunks:
                empty.append(p.name)  # e.g. scanned PDF with no text layer
                continue
            new_chunks.extend(chunks)
            added.append(p.name)
            existing.add(p.name)

        if new_chunks:
            self.vector_index.add(new_chunks)
            self.chunks.extend(new_chunks)
            self.bm25_index = BM25Index(self.chunks)
            self._save()
        return {"added": added, "skipped": skipped, "no_text": empty, "new_chunks": len(new_chunks),
                "image_pages": image_pages}

    def remove_source(self, source: str) -> int:
        """Delete one document from both indexes. Returns the number of chunks removed."""
        ids = [c.metadata["chunk_id"] for c in self.chunks if c.metadata["source"] == source]
        if not ids:
            return 0
        self.chunks = [c for c in self.chunks if c.metadata["source"] != source]
        if not self.chunks:
            self.reset()
            return len(ids)
        self.vector_index.delete(ids)
        self.bm25_index = BM25Index(self.chunks)
        self._save()
        return len(ids)

    def reset(self) -> None:
        """Drop the whole index."""
        shutil.rmtree(self.cfg.index_dir, ignore_errors=True)
        self.chunks = []
        self.vector_index = VectorIndex(self.embeddings)
        self.bm25_index = BM25Index([])

    # ------------------------------------------------------------------ querying
    @property
    def generator(self) -> GeminiGenerator:
        if self._generator is None:
            self._generator = GeminiGenerator(self.cfg.gemini_api_key, self.cfg.gemini_model, self.cfg.temperature)
        return self._generator

    def retrieve(self, question: str, top_k: int | None = None, mode: str = "hybrid") -> list[RetrievedChunk]:
        retriever = HybridRetriever(self.vector_index, self.bm25_index, self.cfg.candidate_k, self.cfg.rrf_k)
        return retriever.retrieve(question, top_k or self.cfg.top_k, mode)

    def ask(self, question: str, top_k: int | None = None, mode: str = "hybrid") -> RAGResponse:
        start = time.perf_counter()
        retrieved = self.retrieve(question, top_k, mode)

        if not retrieved:  # nothing indexed or nothing matched: don't let the LLM improvise
            return RAGResponse(question, NOT_FOUND_MESSAGE, [], abstained=True,
                               latency_s=time.perf_counter() - start)

        answer = self.generator.answer(question, retrieved)

        numbers = extract_citation_numbers(answer)
        citations = [
            Citation(n, retrieved[n - 1].source, retrieved[n - 1].page, retrieved[n - 1].chunk_id)
            for n in numbers if 1 <= n <= len(retrieved)
        ]
        invalid = [n for n in numbers if not 1 <= n <= len(retrieved)]

        return RAGResponse(
            question=question,
            answer=answer,
            retrieved=retrieved,
            citations=citations,
            invalid_citations=invalid,
            abstained=is_abstention(answer),
            citation_coverage=citation_coverage(answer),
            latency_s=time.perf_counter() - start,
        )
