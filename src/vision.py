"""Read text that lives inside images: screenshots of tables, charts, scanned pages.

PDF text extraction only sees the text layer. Slides and reports often paste
financial statements in as screenshots, and scanned PDFs are pure images, so
their numbers are invisible to normal parsing.

Technique (simple, no extra OCR software to install):
    1. PyMuPDF measures how much of each page is covered by images.
    2. Pages above a threshold are rendered to PNG.
    3. Gemini (multimodal) transcribes the text it sees in the images.
    4. That text is indexed like normal text, tagged origin="image".
Text-only pages are skipped, so they cost no API calls.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import pymupdf

log = logging.getLogger(__name__)

IMAGE_PROMPT = """This is page {page} of a PDF document. Text already extracted from the page's text layer:
<<<
{text}
>>>
Transcribe ONLY the text that appears inside images, screenshots, scanned tables or charts on this page
and is MISSING from the extracted text above.
Rules:
- Copy every number, label and heading exactly as shown, including commas, brackets (negatives), currency and units.
- Write tables one row per line, cells separated by " | ". Include the table title, period/date and column headers
  (e.g. years) so each number keeps its meaning.
- Do not describe photos of people or decorative graphics. Do not summarise, explain or add anything.
- If there is no additional text, reply with exactly: NONE"""


def image_coverage(page: "pymupdf.Page") -> float:
    """Fraction of the page area covered by images (0.0 - 1.0)."""
    page_area = page.rect.width * page.rect.height
    if page_area <= 0:
        return 0.0
    covered = 0.0
    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"]) & page.rect  # clip to the visible page
        if not rect.is_empty:
            covered += rect.width * rect.height
    return min(covered / page_area, 1.0)


def pages_with_images(pdf_path: str | Path, min_coverage: float = 0.1) -> list[int]:
    """1-based numbers of pages whose image coverage is at least min_coverage."""
    with pymupdf.open(str(pdf_path)) as doc:
        return [i for i, page in enumerate(doc, start=1) if image_coverage(page) >= min_coverage]


def read_image_text(
    pdf_path: str | Path,
    generator,
    existing_text: dict[int, str] | None = None,
    min_coverage: float = 0.1,
    zoom: float = 2.0,
    progress: Callable[[int, int, int], None] | None = None,
) -> dict[int, str]:
    """Return {page_number: text read from that page's images} for image-heavy pages.

    generator must provide read_image(png_bytes, prompt) -> str (see GeminiGenerator).
    progress(done, total, page) is called after each page, e.g. to update a UI.
    A page that fails (rate limit, network) is logged and skipped, so ingestion never breaks.
    """
    existing_text = existing_text or {}
    results: dict[int, str] = {}
    with pymupdf.open(str(pdf_path)) as doc:
        targets = [i for i, page in enumerate(doc, start=1) if image_coverage(page) >= min_coverage]
        for done, page_no in enumerate(targets, start=1):
            page = doc[page_no - 1]
            png = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
            prompt = IMAGE_PROMPT.format(page=page_no, text=existing_text.get(page_no, "")[:3000] or "(none)")
            try:
                text = (generator.read_image(png, prompt) or "").strip()
            except Exception as exc:  # keep going; the page still has its normal text
                log.warning("Image reading failed for %s page %s: %s", Path(pdf_path).name, page_no, exc)
                text = ""
            if text and text.strip().upper().rstrip(".") != "NONE" and len(text) >= 20:
                results[page_no] = text
            if progress:
                progress(done, len(targets), page_no)
    return results
