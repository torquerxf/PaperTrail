import uuid

import pytest

from conftest import SAMPLE_PDF, TITLE
from papertrail.core.config import Settings
from papertrail.ingestion.parsers import ParserError
from papertrail.ingestion.parsers.pymupdf_parser import PyMuPDFParser
from papertrail.ingestion.pipeline import IngestionPipeline

SETTINGS = Settings(upload_dir=None, max_upload_mb=50, parser="pymupdf", chunker="fixed_size",
                    chunk_size=2000, chunk_overlap=200)


def test_synthetic_paper_title_headers_and_columns(paper_pdf):
    parsed = PyMuPDFParser().parse(paper_pdf)

    assert parsed.page_count == 4
    assert parsed.title == TITLE  # not the "Preprint" label, not the arXiv stamp
    full = "\n".join(p.text for p in parsed.pages)
    assert "Under review at Example Conference" not in full  # running header removed
    page2 = parsed.pages[1].text
    assert page2.index("Page 2 left column") < page2.index("Page 2 right column")  # columns not interleaved


def test_synthetic_paper_abstract(paper_pdf):
    result = IngestionPipeline.from_settings(SETTINGS).run(paper_pdf, tenant_id=uuid.uuid4())
    assert result.metadata.abstract.startswith("Large language models store factual knowledge")
    assert "Introduction" not in result.metadata.abstract


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample PDF not present")
def test_sample_pdf_end_to_end():
    result = IngestionPipeline.from_settings(SETTINGS).run(SAMPLE_PDF, tenant_id=uuid.uuid4())
    m = result.metadata
    assert m.title.startswith("A look at advanced learners")
    assert m.abstract.startswith("The paper discusses the results")
    assert m.page_count == 11 and m.chunk_count == len(result.chunks) > 0
    assert not any("EUROCALL Review, Volume" in c.text for c in result.chunks)


def test_non_pdf_raises_parser_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 not really")
    with pytest.raises(ParserError):
        PyMuPDFParser().parse(bad)
