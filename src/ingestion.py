"""Stage 1 - Document ingestion: PDF -> cleaned pages -> page-bounded chunks.

Every chunk carries the metadata needed for page-level citations:
    source    file name of the PDF
    page      1-based page number (what a human sees in a PDF viewer)
    chunk_id  stable unique id  "<source>::p<page>::c<n>"  used to join
              results from different retrievers during fusion.
"""
from __future__ import annotations

import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

MIN_PAGE_CHARS = 20  # pages shorter than this are blank or image-only (scanned)


def clean_text(text: str) -> str:
    """Normalise raw PDF text without destroying numbers or table rows."""
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t ]+", " ", text)  # collapse runs of spaces / tabs / nbsp
    text = re.sub(r" *\n *", "\n", text)  # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line
    return text.strip()


def load_pdf(path: str | Path) -> list[Document]:
    """Load a PDF as one Document per page, with 1-based page numbers."""
    path = Path(path)
    pages: list[Document] = []
    for raw in PyPDFLoader(str(path)).load():
        text = clean_text(raw.page_content)
        if len(text) < MIN_PAGE_CHARS:
            continue
        page_no = int(raw.metadata.get("page", 0)) + 1  # PyPDFLoader is 0-based
        pages.append(Document(page_content=text, metadata={"source": path.name, "page": page_no}))
    return pages


def image_text_documents(source: str, image_text: dict[int, str]) -> list[Document]:
    """Wrap text read from page images (see src/vision.py) as Documents tagged origin='image'."""
    docs = []
    for page_no, text in sorted(image_text.items()):
        text = clean_text(text)
        if len(text) >= MIN_PAGE_CHARS:
            docs.append(Document(page_content=text,
                                 metadata={"source": source, "page": page_no, "origin": "image"}))
    return docs


def chunk_documents(pages: list[Document], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    """Split each page separately so a chunk never spans two pages.

    That keeps every citation pointing at exactly one page.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Prefer paragraph, then line (table rows), then sentence boundaries.
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )
    chunks: list[Document] = []
    for page in pages:
        for i, piece in enumerate(splitter.split_text(page.page_content)):
            meta = dict(page.metadata)
            suffix = "::img" if meta.get("origin") == "image" else ""  # keep ids unique per page
            meta["chunk_id"] = f"{meta['source']}::p{meta['page']}{suffix}::c{i}"
            chunks.append(Document(page_content=piece, metadata=meta))
    return chunks


def ingest_pdf(path: str | Path, chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    """Convenience: load + chunk one PDF."""
    return chunk_documents(load_pdf(path), chunk_size, chunk_overlap)
