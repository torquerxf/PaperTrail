"""A new parser or chunker plugs into the pipeline without changing it."""

import uuid
from pathlib import Path

import pytest

from papertrail.ingestion.chunkers import BaseChunker, chunker_registry
from papertrail.ingestion.models import ParsedDocument, ParsedPage, RawChunk
from papertrail.ingestion.parsers import BaseParser, parser_registry
from papertrail.ingestion.pipeline import IngestionPipeline


class FakeParser(BaseParser):
    name = "fake"

    def parse(self, path: Path) -> ParsedDocument:
        return ParsedDocument(parser=self.name, pages=[ParsedPage(page_number=1, text="hello world")], title="Fake Title Here")


class WholePageChunker(BaseChunker):
    name = "whole_page"

    def chunk(self, document: ParsedDocument) -> list[RawChunk]:
        return [RawChunk(chunk_index=i, text=p.text, page_start=p.page_number, page_end=p.page_number)
                for i, p in enumerate(document.pages)]


def test_custom_parser_and_chunker_run_through_pipeline(tmp_path):
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    doc_id, tenant = uuid.uuid4(), uuid.uuid4()

    result = IngestionPipeline(FakeParser(), WholePageChunker()).run(pdf, tenant_id=tenant, document_id=doc_id)

    assert result.metadata.parser == "fake"
    assert result.metadata.chunker == "whole_page"
    assert result.metadata.title == "Fake Title Here"
    assert result.chunks[0].text == "hello world"
    assert result.chunks[0].document_id == doc_id and result.chunks[0].tenant_id == tenant


def test_builtins_are_registered():
    assert "pymupdf" in parser_registry.available()
    assert "fixed_size" in chunker_registry.available()


def test_unknown_name_lists_available_options():
    with pytest.raises(ValueError, match="pymupdf"):
        parser_registry.create("does-not-exist")
