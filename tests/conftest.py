from pathlib import Path

import pymupdf
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = REPO_ROOT / "data" / "raw" / "sample.pdf"

TITLE = "Retrieval Augmented Generation for Knowledge Intensive Tasks"
BODY = (
    "Large language models store factual knowledge in their parameters, but they struggle to "
    "access and update it precisely. We study retrieval as a way to ground generation. "
)


def build_paper_pdf(path: Path, pages: int = 4) -> Path:
    """A synthetic arXiv-style paper: label, big title, rotated arXiv stamp,
    running header, page numbers, an abstract and two-column body text."""
    doc = pymupdf.open()
    for n in range(1, pages + 1):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 30), "Preprint. Under review at Example Conference 2026", fontsize=8)
        page.insert_text((300, 770), str(n), fontsize=8)
        page.insert_text((25, 600), "arXiv:2601.01234v1 [cs.CL] 5 Jan 2026", fontsize=20, rotate=90)
        top = 60
        if n == 1:
            page.insert_text((72, 80), "Preprint", fontsize=24)
            page.insert_textbox(pymupdf.Rect(72, 100, 540, 160), TITLE, fontsize=16)
            page.insert_text((72, 180), "Jane Doe, John Roe", fontsize=10)
            page.insert_text((72, 210), "Abstract", fontsize=10)
            page.insert_textbox(pymupdf.Rect(72, 220, 540, 300), BODY * 2, fontsize=9)
            page.insert_text((72, 320), "1 Introduction", fontsize=10)
            top = 330
        left = f"Page {n} left column. " + BODY * 6
        right = f"Page {n} right column. " + BODY * 6
        page.insert_textbox(pymupdf.Rect(72, top, 300, 740), left, fontsize=9)
        page.insert_textbox(pymupdf.Rect(312, top, 540, 740), right, fontsize=9)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def paper_pdf(tmp_path: Path) -> Path:
    return build_paper_pdf(tmp_path / "synthetic_paper.pdf")
