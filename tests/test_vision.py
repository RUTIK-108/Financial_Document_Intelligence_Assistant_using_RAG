"""Tests for image detection and image-text ingestion. No API calls: Gemini is faked."""
import pymupdf
import pytest

from src.ingestion import chunk_documents, image_text_documents
from src.vision import image_coverage, pages_with_images, read_image_text


@pytest.fixture
def pdf_with_image(tmp_path):
    """Page 1: text only. Page 2: a big image covering about half the page."""
    path = tmp_path / "mixed.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Plain text page about revenue.")
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    pix.clear_with(200)
    rect = page.rect
    page.insert_image(pymupdf.Rect(0, 0, rect.width, rect.height / 2), pixmap=pix)
    doc.save(str(path))
    return path


class FakeGenerator:
    def __init__(self):
        self.calls = 0

    def read_image(self, png_bytes, prompt):
        assert png_bytes[:4] == b"\x89PNG"
        self.calls += 1
        return "Total Assets | 15,731,058 | 17,778,979"


def test_image_coverage_detects_image_pages(pdf_with_image):
    with pymupdf.open(str(pdf_with_image)) as doc:
        assert image_coverage(doc[0]) == 0.0
        assert 0.25 < image_coverage(doc[1]) <= 0.55  # square image keeps its aspect ratio
    assert pages_with_images(pdf_with_image) == [2]


def test_only_image_pages_are_sent_to_the_model(pdf_with_image):
    gen = FakeGenerator()
    result = read_image_text(pdf_with_image, gen)
    assert gen.calls == 1
    assert result == {2: "Total Assets | 15,731,058 | 17,778,979"}


def test_none_reply_is_ignored(pdf_with_image):
    class NoneGen(FakeGenerator):
        def read_image(self, png_bytes, prompt):
            return "NONE"

    assert read_image_text(pdf_with_image, NoneGen()) == {}


def test_failures_do_not_break_ingestion(pdf_with_image):
    class BrokenGen(FakeGenerator):
        def read_image(self, png_bytes, prompt):
            raise RuntimeError("rate limited")

    assert read_image_text(pdf_with_image, BrokenGen()) == {}


def test_image_chunks_are_tagged_and_ids_stay_unique():
    from langchain_core.documents import Document

    text_page = Document(page_content="Balance sheet overview text.", metadata={"source": "r.pdf", "page": 7})
    image_docs = image_text_documents("r.pdf", {7: "Total Assets | 15,731,058 | 17,778,979"})
    chunks = chunk_documents([text_page] + image_docs)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert "r.pdf::p7::img::c0" in ids
    assert any(c.metadata.get("origin") == "image" and c.metadata["page"] == 7 for c in chunks)
